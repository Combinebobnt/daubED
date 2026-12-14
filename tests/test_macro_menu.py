"""The Macros menu, the manager dialog, and running a macro from the window."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtGui import QFont, QFontMetrics

from daubed import macro_store
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import CancelAfter
from daubed.io import png_doc
from daubed.ops.macro import (
    Macro,
    MacroOutcome,
    MacroStep,
    describe_steps,
    outcome_text,
    summarise_run,
)
from daubed.ui import command_registry
from daubed.ui.macro_dialog import MacroDialog, _StepDelegate
from daubed.ui.main_window import (
    MACRO_SCOPE_ALL,
    MACRO_SCOPE_GROUP,
    NO_MACROS_TIP,
    STOP_RECORDING_FIRST,
)
from tests.ops_fixtures import indexed_doc


def _rgba(shade: int = 40) -> Document:
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(6, dtype=np.uint8) * 30 + shade
    pixels[:, :, 1] = shade
    pixels[:, :, 2] = 200
    pixels[:, :, 3] = 255
    return Document(size=Size(6, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _png(tmp_path, stem: str, shade: int = 40):
    path = tmp_path / f"{stem}.png"
    png_doc.save(_rgba(shade), path)
    return path


def _pixels(document) -> bytes:
    return b"".join(layer.pixels.tobytes() for layer in document.layers)


def _save(macro_dir, name, title, *steps) -> Macro:
    macro = Macro(
        name=name,
        title=title,
        steps=tuple(MacroStep(op, dict(values)) for op, values in steps),
    )
    macro_store.save(macro, macro_dir)
    return macro


def _macro_menu(window):
    for action in window.menuBar().actions():
        if action.text() == "&Macros":
            return action.menu()
    raise AssertionError("no Macros menu")


def _labels(window):
    return [a.text() for a in _macro_menu(window).actions() if not a.isSeparator()]


def _open(window, tmp_path, *stems):
    paths = [_png(tmp_path, stem, shade=20 * i) for i, stem in enumerate(stems)]
    for path in paths:
        window.load_path(path)
    return paths


def _entry(window, stem):
    for entry in window._docset:
        if entry.path is not None and entry.path.stem == stem:
            return entry
    raise AssertionError(stem)


# The registry.


def test_both_macro_commands_are_registered_and_ship_unbound():
    by_id = command_registry.by_id()
    assert by_id["macro-record"] == command_registry.Command("macro-record", "Record Macro", "")
    assert by_id["macro-manage"] == command_registry.Command("macro-manage", "Macros...", "")
    assert by_id["macro-transfer"] == command_registry.Command(
        "macro-transfer", "Transfer Steps from History...", ""
    )
    assert command_registry.section_of("macro-record") == "Macros"
    assert command_registry.section_of("macro-transfer") == "Macros"


# The menu.


def test_with_no_macros_the_menu_offers_recording_and_a_placeholder(window):
    assert _labels(window) == [
        "&Record Macro",
        "&Transfer Steps from History...",
        "&Macros...",
        "No macros recorded",
        "&Scripts",
    ]
    # The Scripts submenu stays last, behind a separator of its own.
    actions = _macro_menu(window).actions()
    assert actions[-1].menu() is window._scripts_menu and actions[-2].isSeparator()
    placeholder = actions[-3]
    assert placeholder.isEnabled() is False
    assert placeholder.statusTip() == NO_MACROS_TIP


def test_every_saved_macro_is_a_row_under_its_title(window, macro_dir):
    _save(macro_dir, "b-pass", "Salt & pepper", ("invert", {}))
    _save(macro_dir, "a-pass", "Recolour pass", ("invert", {}))
    window.reload_macros()
    # File-name order, and an ampersand in a title is literal, not a mnemonic.
    assert _labels(window) == [
        "&Record Macro",
        "&Transfer Steps from History...",
        "&Macros...",
        "Recolour pass",
        "Salt && pepper",
        "&Scripts",
    ]


def test_the_menu_rereads_the_directory_when_it_opens(window, macro_dir):
    _save(macro_dir, "late", "Saved elsewhere", ("invert", {}))
    assert "Saved elsewhere" not in _labels(window)
    _macro_menu(window).aboutToShow.emit()
    assert "Saved elsewhere" in _labels(window)


def test_record_macro_is_disabled_with_a_reason_until_something_is_open(window, tmp_path):
    record = window._actions["macro-record"]
    assert record.isCheckable()
    assert record.isEnabled() is False
    assert record.statusTip() == "Open an image to record a macro."
    _open(window, tmp_path, "a")
    assert record.isEnabled() is True


def test_record_macro_toggles_recording_and_a_save_shows_up_at_once(
    window, tmp_path, macro_title_prompt
):
    _open(window, tmp_path, "a")
    record = window._actions["macro-record"]
    record.trigger()
    assert window.macro_recorder.is_recording and record.isChecked()
    window._apply_operation("invert", {})
    macro_title_prompt.answer = "Flip it"
    record.trigger()
    assert not window.macro_recorder.is_recording and not record.isChecked()
    assert "Flip it" in _labels(window)


def test_a_cancelled_title_prompt_unticks_record_and_adds_nothing(window, tmp_path):
    _open(window, tmp_path, "a")
    record = window._actions["macro-record"]
    record.trigger()
    window._apply_operation("invert", {})
    record.trigger()
    assert not record.isChecked()
    assert window.macros == []


def test_recording_stays_stoppable_after_the_last_image_closes(window, tmp_path):
    _open(window, tmp_path, "a")
    window.start_macro_recording()
    window.close_file()
    assert window.document is None
    assert window._actions["macro-record"].isEnabled() is True


def test_a_row_is_disabled_while_recording_and_enabled_after(window, tmp_path, macro_dir):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    window.reload_macros()
    _open(window, tmp_path, "a")
    row = window._macro_row_actions["flip"]
    assert row.isEnabled() is True
    window.start_macro_recording()
    assert row.isEnabled() is False
    assert row.statusTip() == STOP_RECORDING_FIRST
    window.stop_macro_recording()
    # Stopping rereads the directory, which rebuilds the rows.
    assert window._macro_row_actions["flip"].isEnabled() is True


def test_running_while_recording_is_refused_even_past_the_menu(window, tmp_path, macro_dir):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    window.reload_macros()
    _open(window, tmp_path, "a")
    before = _pixels(window.document)
    window.start_macro_recording()
    assert window.run_macro("flip") is None
    assert _pixels(window.document) == before
    assert window.status_message == STOP_RECORDING_FIRST
    assert window.macro_recorder.steps == ()


def test_a_row_greys_with_the_refusal_check_gives(window, sample_indexed_png, tmp_path, macro_dir):
    _save(macro_dir, "soften", "Soften", ("blur", {}))
    window.reload_macros()
    window.load_path(sample_indexed_png)
    row = window._macro_row_actions["soften"]
    assert row.isEnabled() is False
    assert row.statusTip().startswith("Step 1 (Blur)")
    _open(window, tmp_path, "truecolour")
    assert row.isEnabled() is True


def test_a_selection_change_resweeps_the_rows(window, sample_indexed_png, macro_dir):
    """Invert refuses a selection on an indexed image, so Select All must
    grey the row without anything reopening the menu."""
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    window.reload_macros()
    window.load_path(sample_indexed_png)
    row = window._macro_row_actions["flip"]
    assert row.isEnabled() is True
    window.select_all()
    assert row.isEnabled() is False
    window.deselect()
    assert row.isEnabled() is True


def test_a_row_runs_its_macro_on_the_active_image(window, tmp_path, macro_dir):
    _save(macro_dir, "flip", "Flip", ("invert", {}), ("invert", {}), ("invert", {}))
    window.reload_macros()
    _open(window, tmp_path, "a", "b")
    other_before = _pixels(_entry(window, "a").document)
    before = _pixels(window.document)
    items = len(window.document.history.undo_items())

    window._macro_row_actions["flip"].trigger()

    assert _pixels(window.document) != before
    # One undo entry per macro, not one per step.
    assert len(window.document.history.undo_items()) == items + 1
    assert _pixels(_entry(window, "a").document) == other_before
    assert window.status_message == 'Macro "Flip": 3 steps applied'
    assert window._actions["edit-undo"].text() == '&Undo Macro "Flip"'
    window.undo()
    assert _pixels(window.document) == before


def test_a_three_step_run_adds_exactly_one_history_panel_row(window, tmp_path, macro_dir):
    """The panel reads the stack after the fold: one `Macro "..."` row, not
    one per step, and not a stale list from before the run."""
    _save(
        macro_dir,
        "three",
        "Three",
        ("invert", {}),
        ("brightness_contrast", {"brightness": 30, "contrast": 0}),
        ("black_and_white", {}),
    )
    window.reload_macros()
    _open(window, tmp_path, "a")
    panel = window.history_panel

    def rows():
        return [panel.list.item(row).text() for row in range(panel.list.count())]

    before = rows()

    window._macro_row_actions["three"].trigger()

    assert rows() == before + ['Macro "Three"']
    assert panel.position == len(before)


def test_a_run_reaches_the_canvas_and_one_undo_steps_back_the_whole_macro(
    window, qapp, tmp_path, macro_dir
):
    """Three steps fold into one item, which claims no damage, so the undo
    also pins that the full-recomposite fallback shows the restored pixels."""
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    from daubed.ops import OPERATIONS
    from tests.display_oracle import assert_display_matches
    from tests.test_canvas_widget import render_to_image

    steps = (
        ("invert", {}),
        ("brightness_contrast", {"brightness": 30, "contrast": 0}),
        ("black_and_white", {}),
    )
    _save(macro_dir, "three", "Three", *steps)
    window.reload_macros()
    (path,) = _open(window, tmp_path, "a")
    by_hand = png_doc.load(path)
    states = [_pixels(by_hand)]
    for name, values in steps:
        assert OPERATIONS[name]().apply(by_hand, values)
        states.append(_pixels(by_hand))
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    render_to_image(window.canvas)

    window._macro_row_actions["three"].trigger()
    qapp.processEvents()
    render_to_image(window.canvas)

    document = window.document
    assert _pixels(document) == states[-1]
    assert_display_matches(window.canvas._item._compositor._buffer.array, document)
    window._actions["edit-undo"].trigger()
    qapp.processEvents()
    render_to_image(window.canvas)
    assert _pixels(document) == states[0]
    assert document.history.undo_items() == ()
    assert_display_matches(window.canvas._item._compositor._buffer.array, document)


@pytest.fixture
def sample_indexed_png(tmp_path):
    path = tmp_path / "indexed.png"
    png_doc.save(indexed_doc(), path)
    return path


# Running on several images.


def test_all_open_images_runs_on_each_and_leaves_the_active_one_active(window, tmp_path, macro_dir):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    window.reload_macros()
    _open(window, tmp_path, "a", "b", "c")
    window.activate_document(1)
    active = window._docset.active
    before = {e.uid: _pixels(e.document) for e in window._docset}

    results = window.run_macro("flip", MACRO_SCOPE_ALL)

    assert [outcome for _, outcome in results] == [MacroOutcome(1, 0)] * 3
    assert all(_pixels(e.document) != before[e.uid] for e in window._docset)
    assert window._docset.active is active
    assert window.status_message == 'Macro "Flip" ran on 3 images: 3 changed'


def test_a_run_on_every_image_leaves_one_undo_entry_on_each(window, tmp_path, macro_dir):
    _save(macro_dir, "twice", "Twice", ("invert", {}), ("brightness_contrast", {"brightness": 30}))
    window.reload_macros()
    _open(window, tmp_path, "a", "b", "c")
    counts = {e.uid: len(e.document.history.undo_items()) for e in window._docset}

    window.run_macro("twice", MACRO_SCOPE_ALL)

    for entry in window._docset:
        items = entry.document.history.undo_items()
        assert len(items) == counts[entry.uid] + 1
        assert items[-1].description == 'Macro "Twice"'


def test_undoing_one_image_after_a_run_on_all_restores_only_that_image(
    window, tmp_path, macro_dir
):
    _save(macro_dir, "twice", "Twice", ("invert", {}), ("brightness_contrast", {"brightness": 30}))
    window.reload_macros()
    _open(window, tmp_path, "a", "b", "c")
    before = {e.uid: _pixels(e.document) for e in window._docset}

    window.run_macro("twice", MACRO_SCOPE_ALL)
    after = {e.uid: _pixels(e.document) for e in window._docset}
    window.activate_document(1)
    undone = window._docset.active
    window.undo()

    assert _pixels(undone.document) == before[undone.uid]
    for entry in window._docset:
        if entry is not undone:
            assert after[entry.uid] != before[entry.uid]
            assert _pixels(entry.document) == after[entry.uid], entry.path.stem


def test_all_open_images_leaves_every_strip_thumbnail_on_the_changed_image(
    window, tmp_path, macro_dir
):
    """A thumbnail is cached under the fingerprint it was drawn from, so a
    cell still keyed on the old one is still showing the old picture."""
    from daubed.render.compositor import document_fingerprint

    _save(macro_dir, "flip", "Flip", ("invert", {}))
    window.reload_macros()
    _open(window, tmp_path, "a", "b", "c")
    window.activate_document(1)
    strip = window.document_strip
    strip.render_pending()
    box = strip._content.thumbnail_box
    before = {e.uid: document_fingerprint(e.document) for e in window._docset}
    for entry in window._docset:
        assert strip._content._cache[entry.uid][0] == (before[entry.uid], box)

    window.run_macro("flip", MACRO_SCOPE_ALL)
    strip.render_pending()

    for entry in window._docset:
        fingerprint = document_fingerprint(entry.document)
        assert fingerprint != before[entry.uid]
        assert strip._content._cache[entry.uid][0] == (fingerprint, box), entry.path.stem


def test_a_group_runs_on_its_open_members_only_and_says_so(window, tmp_path, macro_dir):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    window.reload_macros()
    a, b, outsider = _open(window, tmp_path, "a", "b", "outsider")
    closed = _png(tmp_path, "closed")
    window.document_groups.add("Imps", paths=[a, b, closed])
    before = {e.uid: _pixels(e.document) for e in window._docset}

    results = window.run_macro("flip", MACRO_SCOPE_GROUP, "Imps")

    assert sorted(entry.path.stem for entry, _ in results) == ["a", "b"]
    untouched = _entry(window, "outsider")
    assert _pixels(untouched.document) == before[untouched.uid]
    for stem in ("a", "b"):
        entry = _entry(window, stem)
        assert _pixels(entry.document) != before[entry.uid]
    assert window.status_message == (
        'Macro "Flip" ran on 2 of 3 group members, 1 not open: 2 changed'
    )


def test_each_image_rolls_back_on_its_own(window, tmp_path, sample_indexed_png, macro_dir):
    """Blur refuses the indexed image; the truecolour one still runs."""
    _save(macro_dir, "soften", "Soften", ("invert", {}), ("blur", {}))
    window.reload_macros()
    window.load_path(sample_indexed_png)
    indexed = window._docset.active
    indexed_before = _pixels(indexed.document)
    indexed_items = indexed.document.history.undo_items()
    _open(window, tmp_path, "t")

    results = window.run_macro("soften", MACRO_SCOPE_ALL)

    outcomes = {entry.uid: outcome for entry, outcome in results}
    assert outcomes[indexed.uid].refused_at == 1
    assert _pixels(indexed.document) == indexed_before
    assert indexed.document.history.undo_items() == indexed_items
    assert outcomes[_entry(window, "t").uid].applied == 2
    assert window.status_message.endswith("1 changed, 1 refused")


def test_a_long_running_step_runs_through_the_progress_dialog(
    window, tmp_path, macro_dir, progress_dialog
):
    from tests.test_macro import _damaged_rgba

    _save(macro_dir, "heal", "Heal", ("invert", {}), ("smart_fill", {"patch_size": 3}))
    window.reload_macros()
    window._document = _damaged_rgba()
    window._update_document_actions()

    window.run_macro("heal")

    assert progress_dialog.opened == [(window, "Macro: Heal")]
    assert window.status_message == 'Macro "Heal": 2 steps applied'


def test_a_cancel_says_where_it_stopped_and_keeps_the_steps_before(
    window, tmp_path, macro_dir, progress_dialog
):
    from tests.test_macro import _damaged_rgba

    _save(macro_dir, "heal", "Heal", ("invert", {}), ("smart_fill", {"patch_size": 3}))
    window.reload_macros()
    window._document = _damaged_rgba()
    progress_dialog.progress = CancelAfter(1)

    [(_entry_, outcome)] = window.run_macro("heal")

    assert outcome.cancelled
    assert len(window.document.history.undo_items()) == 1
    assert window.status_message == 'Macro "Heal": cancelled at step 2, 1 step before it kept'


def test_a_macro_with_no_long_running_step_opens_no_progress_dialog(
    window, tmp_path, macro_dir, progress_dialog
):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    window.reload_macros()
    _open(window, tmp_path, "a")
    window.run_macro("flip")
    assert progress_dialog.opened == []


# The words.


def test_the_outcome_wording():
    assert outcome_text(MacroOutcome(2, 1)) == "2 steps applied (1 changed nothing)"
    assert outcome_text(MacroOutcome(0, 2)) == "ran, but changed nothing"
    assert outcome_text(MacroOutcome(0, 0, 1, "Step 2 (Blur): no")) == (
        "refused, nothing changed. Step 2 (Blur): no"
    )
    assert outcome_text(MacroOutcome(0, 0, 0, "x", cancelled=True)) == "cancelled at step 1"


def test_a_cancelled_run_counts_the_steps_that_changed_nothing():
    assert outcome_text(MacroOutcome(2, 1, 3, "x", cancelled=True)) == (
        "cancelled at step 4, 2 steps before it kept (1 changed nothing)"
    )
    assert outcome_text(MacroOutcome(0, 2, 2, "x", cancelled=True)) == (
        "cancelled at step 3 (2 changed nothing)"
    )


def test_a_group_with_nothing_open_says_so():
    short, lines = summarise_run("Flip", [], members=2, not_open=2)
    assert short == 'Macro "Flip" ran on nothing: 0 of 2 group members, 2 not open'
    assert lines == []


def test_a_heading_replaces_the_macro_title_in_every_summary_shape():
    heading = 'Transfer from "a.png"'
    done = MacroOutcome(1, 0)
    assert summarise_run("x", [], members=1, not_open=1, heading=heading)[0] == (
        'Transfer from "a.png" ran on nothing: 0 of 1 group members, 1 not open'
    )
    assert summarise_run("x", [("b.png", done)], heading=heading)[0] == (
        'Transfer from "a.png": 1 step applied'
    )
    assert summarise_run("x", [("b.png", done), ("c.png", done)], heading=heading)[0] == (
        'Transfer from "a.png" ran on 2 images: 2 changed'
    )


def test_the_steps_read_as_resolved_values_with_defaults_marked():
    macro = Macro(
        name="m",
        title="M",
        steps=(
            MacroStep("hue_saturation", {"hue": 37, "hew": 5}),
            MacroStep("frobnicate", {}),
        ),
    )
    first, second = describe_steps(macro)
    assert first.startswith("Step 1 (Hue / Saturation): ")
    assert "37" in first and "(default)" in first
    assert second == "Step 2 (frobnicate): not an operation this program has"


# The manager.


def _dialog(window, qapp):
    dialog = window.show_macro_manager()
    assert isinstance(dialog, MacroDialog)
    return dialog


@pytest.fixture
def manager(window, qapp):
    dialogs = []

    def build():
        dialog = _dialog(window, qapp)
        dialogs.append(dialog)
        return dialog

    yield build
    for dialog in dialogs:
        dialog.close()
    qapp.processEvents()


def test_the_manager_lists_macros_and_the_selected_ones_steps(window, macro_dir, manager):
    _save(macro_dir, "a", "First", ("invert", {}))
    _save(macro_dir, "b", "Second", ("hue_saturation", {"hue": 37}), ("invert", {}))
    dialog = manager()
    assert [dialog.macro_list.item(i).text() for i in range(dialog.macro_list.count())] == [
        "First",
        "Second",
    ]
    dialog.macro_list.setCurrentRow(1)
    steps = [dialog.step_list.item(i).text() for i in range(dialog.step_list.count())]
    assert len(steps) == 2 and steps[0].startswith("Step 1 (Hue / Saturation)")
    assert dialog.isModal()


def test_a_step_line_taller_than_the_pane_scrolls_into_view_at_the_default_size(
    window, macro_dir, manager, qapp
):
    """A recorded Hue / Saturation step carries all 101 values, which wraps
    taller than the Steps pane at the dialog's own 640x400. Every pixel row
    of it must be reachable by scrolling, and none of it may sit off to the
    side: scrolling a whole item at a time jumped straight past its tail."""
    from daubed.ops.hue_saturation import HueSaturationOperation

    values = {option.name: option.default for option in HueSaturationOperation().options_schema()}
    assert len(values) == 101
    _save(macro_dir, "hue", "Hue", ("hue_saturation", values), ("invert", {}))
    dialog = manager()
    qapp.processEvents()
    assert (dialog.width(), dialog.height()) == (640, 400)
    steps = dialog.step_list
    viewport = steps.viewport().rect()
    item = steps.item(0)
    height = steps.visualItemRect(item).height()
    assert height > viewport.height()

    bar = steps.verticalScrollBar()
    seen: set[int] = set()
    for value in range(bar.minimum(), bar.maximum() + 1):
        bar.setValue(value)
        rect = steps.visualItemRect(item)
        shown = rect.intersected(viewport)
        if not shown.isEmpty():
            seen.update(range(shown.top() - rect.top(), shown.bottom() - rect.top() + 1))
    assert seen == set(range(height))
    assert steps.horizontalScrollBar().maximum() == 0
    assert steps.visualItemRect(item).width() <= viewport.width()


# Control: reverted by list spacing 3 in place of the delegate; this goes red, a line short.
def test_every_step_is_as_tall_as_its_wrapped_text_at_every_width(
    window, macro_dir, manager, qapp
):
    """Swept over dialog widths rather than pinned at one, because which
    widths come up short depends on the font: under xcb at the desktop's font
    the default 640x400 does.

    The text is measured the way the style lays it out, as summed
    `QTextLayout` line heights. `QFontMetrics.boundingRect` advances a pixel
    less per line, so against a step dozens of lines tall it overstated the
    room by more than the one line a short cell loses, and passed with the
    list spacing put back. The shorter steps make that loss show at more
    widths."""
    from PyQt5.QtGui import QTextLayout, QTextOption
    from PyQt5.QtWidgets import QStyle

    from daubed.ops.hue_saturation import HueSaturationOperation
    from daubed.ui.theme import apply_theme

    # One theme: themes differ only in colour, and every height read here is the same in all.
    apply_theme(qapp, "light")
    values = {option.name: option.default for option in HueSaturationOperation().options_schema()}
    _save(macro_dir, "a", "Short", ("invert", {}))
    _save(
        macro_dir,
        "b",
        "Mixed",
        ("hue_saturation", values),
        *((op, {}) for op in ("brightness_contrast", "colorize", "bevel", "levels", "glow")),
        *((op, {}) for op in ("drop_shadow", "channel_mixer", "crystallize", "displace")),
    )
    dialog = manager()
    steps = dialog.step_list
    # The desktop's font: the short widths move with the font, and offscreen's own misses them.
    steps.setFont(QFont("Sans Serif", 9))
    margin = steps.style().pixelMetric(QStyle.PM_FocusFrameHMargin, None, steps) + 1
    wrap = QTextOption()
    wrap.setWrapMode(QTextOption.WordWrap)

    def text_height(text, width):
        layout = QTextLayout(text, steps.font())
        layout.setTextOption(wrap)
        layout.beginLayout()
        height = 0.0
        while (line := layout.createLine()).isValid():
            line.setLineWidth(width)
            height += line.height()
        layout.endLayout()
        return height

    # The delegate paints into the cell less its gap; any other paints the whole cell.
    delegate = steps.itemDelegate()
    gap = delegate.GAP if isinstance(delegate, _StepDelegate) else 0
    short = []
    for width in range(520, 900, 2):
        dialog.resize(width, 400)
        dialog.macro_list.setCurrentRow(0)
        qapp.processEvents()
        dialog.macro_list.setCurrentRow(1)
        qapp.processEvents()
        for row in range(steps.count()):
            rect = steps.visualItemRect(steps.item(row))
            need = text_height(steps.item(row).text(), rect.width() - 2 * margin)
            if need > rect.height() - gap:
                short.append(f"width {width} step {row + 1}: {rect.height()} < {need}")
    assert not short, short[:4]


# Control: reverted by setting _StepDelegate.GAP to 0; this goes red on the band assertion.
def test_wrapped_steps_stay_visibly_apart(window, macro_dir, manager, qapp):
    """The blank band where one wrapped step meets the next is wider than any
    band between lines inside a step, so a step's end is visible on screen.

    List spacing in place of the delegate's gap separates steps just as well,
    so this passes with that change; the elided last line it brought is the
    height test's to catch."""
    from PyQt5.QtGui import QImage

    from daubed.ops.hue_saturation import HueSaturationOperation
    from daubed.ui.theme import apply_theme

    # One theme: the inked rows are identical in all of them, only the colours differ.
    apply_theme(qapp, "light")
    values = {option.name: option.default for option in HueSaturationOperation().options_schema()}
    _save(macro_dir, "b", "Twice", ("hue_saturation", values), ("hue_saturation", values))
    dialog = manager()
    steps = dialog.step_list
    steps.setFont(QFont("Sans Serif", 9))
    dialog.resize(900, 760)
    qapp.processEvents()
    # A step's wrapped height follows the machine's font, so make room for all
    # of step 1 and the first lines of step 2, with list spacing too.
    room = steps.visualItemRect(steps.item(1)).top() + 4 * steps.fontMetrics().lineSpacing()
    dialog.resize(900, dialog.height() + max(0, room - steps.viewport().height()))
    qapp.processEvents()
    boundary = steps.visualItemRect(steps.item(1)).top()
    assert 0 < boundary < steps.viewport().height()
    image = steps.viewport().grab().toImage().convertToFormat(QImage.Format_RGB32)
    rows = np.frombuffer(image.constBits().asstring(image.sizeInBytes()), np.uint32)
    pixels = rows.reshape(image.height(), image.bytesPerLine() // 4)[:, : image.width()]
    values_seen, counts = np.unique(pixels, return_counts=True)
    inked = (pixels != values_seen[counts.argmax()]).any(axis=1)
    ink_rows = np.flatnonzero(inked)
    # Blank bands bounded by ink on both sides, as (first blank row, length).
    bands = [(int(a) + 1, int(b - a) - 1) for a, b in zip(ink_rows, ink_rows[1:]) if b - a > 1]
    at_boundary = [band for band in bands if band[0] <= boundary <= band[0] + band[1]]
    inside = [length for start, length in bands if (start, length) not in at_boundary]
    assert len(at_boundary) == 1 and len(inside) >= 4, bands
    assert at_boundary[0][1] >= max(inside) + 3, (at_boundary, max(inside))


def test_the_manager_lists_files_that_did_not_load(window, macro_dir, manager):
    macro_dir.mkdir(parents=True)
    (macro_dir / "broken.json").write_text("{not json")
    dialog = manager()
    assert dialog.failures.isVisibleTo(dialog)
    assert "broken.json:" in dialog.failures.text()


def test_rename_keeps_the_file_and_the_menu_follows(
    window, macro_dir, manager, macro_rename_prompt
):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    dialog = manager()
    macro_rename_prompt.answer = "Flop"
    dialog.rename_button.click()
    assert macro_rename_prompt.asked == [("Flip",)]
    assert [(m.name, m.title) for m in window.macros] == [("flip", "Flop")]
    assert "Flop" in _labels(window) and "Flip" not in _labels(window)
    assert dialog.macro_list.item(0).text() == "Flop"


def test_a_cancelled_rename_changes_nothing(window, macro_dir, manager):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    manager().rename_button.click()
    assert [m.title for m in window.macros] == ["Flip"]


# Control: reverted by dropping rename_macro's title check; this goes red.
def test_a_rename_to_another_macros_title_is_refused_and_keeps_the_old_one(
    window, macro_dir, manager, macro_rename_prompt, macro_title_taken_box
):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    _save(macro_dir, "mirror", "Mirror", ("invert", {}))
    dialog = manager()
    assert dialog._selected_macro().name == "flip"
    macro_rename_prompt.answer = " MIRROR "
    dialog.rename_button.click()
    assert macro_title_taken_box.asked == [("MIRROR",)]
    titles = [(m.name, m.title) for m in window.macros]
    assert titles == [("flip", "Flip"), ("mirror", "Mirror")]
    assert "not renamed" in window.status_message


def test_a_rename_may_change_only_the_case_of_its_own_title(
    window, macro_dir, manager, macro_rename_prompt, macro_title_taken_box
):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    macro_rename_prompt.answer = "FLIP"
    manager().rename_button.click()
    assert macro_title_taken_box.asked == []
    assert [(m.name, m.title) for m in window.macros] == [("flip", "FLIP")]


def test_delete_asks_first_and_the_menu_follows(window, macro_dir, manager, macro_delete_prompt):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    dialog = manager()
    dialog.delete_button.click()
    assert macro_delete_prompt.asked == [("Flip",)]
    assert (macro_dir / "flip.json").exists()
    macro_delete_prompt.answer = True
    dialog.delete_button.click()
    assert not (macro_dir / "flip.json").exists()
    assert _labels(window)[-2:] == ["No macros recorded", "&Scripts"]
    assert dialog.macro_list.count() == 0
    assert dialog.delete_button.isEnabled() is False


def test_the_manager_offers_every_target_including_each_group(window, tmp_path, manager):
    a, = _open(window, tmp_path, "a")
    window.document_groups.add("Imps", paths=[a])
    dialog = manager()
    combo = dialog.target_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Active image",
        "All open images",
        'Group "Imps"',
    ]


def test_run_is_refused_with_a_reason_while_recording(window, tmp_path, macro_dir, manager):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    _open(window, tmp_path, "a")
    assert manager().run_button.isEnabled() is True
    window.start_macro_recording()
    dialog = manager()
    assert dialog.run_button.isEnabled() is False
    assert dialog.run_button.toolTip() == STOP_RECORDING_FIRST


def test_run_needs_an_image_for_the_active_target_only(window, macro_dir, manager):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    dialog = manager()
    assert dialog.run_button.isEnabled() is False
    assert dialog.run_button.toolTip() == "Open an image to run a macro."
    dialog.target_combo.setCurrentIndex(1)
    assert dialog.run_button.isEnabled() is True


def test_run_on_all_from_the_manager_shows_a_line_per_image(window, tmp_path, macro_dir, manager):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    _open(window, tmp_path, "a", "b")
    dialog = manager()
    dialog.target_combo.setCurrentIndex(1)
    dialog.run_button.click()
    assert dialog.summary.text().splitlines() == [
        'Macro "Flip" ran on 2 images: 2 changed',
        "a.png: 1 step applied",
        "b.png: 1 step applied",
    ]


def test_run_on_the_active_image_shows_just_the_headline(window, tmp_path, macro_dir, manager):
    _save(macro_dir, "flip", "Flip", ("invert", {}))
    _open(window, tmp_path, "a")
    dialog = manager()
    dialog.run_button.click()
    assert dialog.summary.text() == 'Macro "Flip": 1 step applied'


def test_the_run_summary_shows_a_markup_title_as_typed(window, tmp_path, macro_dir, manager):
    """A render fact: `<b>x</b>` taken as markup lays out as one bold "x",
    far narrower than the literal text. Measured unwrapped, since a wrapped
    label's width hint is capped whatever its format."""
    _save(macro_dir, "bold", "<b>x</b>", ("invert", {}))
    _open(window, tmp_path, "a")
    dialog = manager()
    dialog.run_button.click()
    label = dialog.summary
    assert label.text() == 'Macro "<b>x</b>": 1 step applied'
    label.setWordWrap(False)
    literal = QFontMetrics(label.font()).horizontalAdvance(label.text())
    assert label.sizeHint().width() >= literal
