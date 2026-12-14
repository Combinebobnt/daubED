"""The Recolour Wizard's dialog and its window wiring: the list, the preview
it keeps on the canvas, and the one undo entry OK leaves."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_ops import HueRangeBounds
from daubed.core.recolour_regions import KIND_COLOUR, KIND_INDICES, KIND_REST, Quick, Region
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.recolour_chain import TITLE, ChainRunner, as_recipe
from daubed.ui import prompts
from daubed.ui.operation_dialog import OperationDialog
from daubed.ui.recolour_wizard_dialog import RecolourWizardDialog
from tests.ops_fixtures import indexed_doc

WIZARD = "adjustments-recolour-wizard"


def _rgba(seed: int = 0) -> Document:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(6, 8, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    return Document(size=Size(8, 6), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _open(window, tmp_path, document, stem="a"):
    path = tmp_path / f"{stem}.png"
    png_doc.save(document, path)
    assert window.load_path(path)
    return window._docset.active


def _state(document):
    palette = None if document.palette is None else document.palette.entries.tobytes()
    return [layer.pixels.tobytes() for layer in document.layers], palette


def _drive(monkeypatch, script, answer=QDialog.Accepted):
    """Run `script(dialog)` inside the wizard's `exec_`, then answer."""
    seen = []

    def exec_(self):
        seen.append(self)
        script(self)
        return answer

    monkeypatch.setattr(RecolourWizardDialog, "exec_", exec_)
    return seen


@pytest.fixture
def accept_step(monkeypatch):
    """Every generated step dialog accepts `values`, a dict the test fills."""
    values: dict = {}
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(OperationDialog, "values", lambda self: dict(values))
    return values


def _chain(dialog):
    dialog.add_step("brightness_contrast")
    dialog.add_step("invert")
    dialog.add_step("posterize")


def test_ok_leaves_one_undo_entry_equal_to_the_chain(window, tmp_path, monkeypatch, accept_step):
    entry = _open(window, tmp_path, _rgba())
    document = entry.document
    accept_step.update(brightness=30, contrast=10)
    before = _state(document)
    items_before = len(document.history.undo_items())
    _drive(monkeypatch, _chain)
    assert window.open_recolour_wizard()

    items = document.history.undo_items()
    assert len(items) == items_before + 1
    assert items[-1].description == TITLE
    window.undo()
    assert _state(document) == before


def test_the_committed_pixels_equal_the_list_preview(window, tmp_path, monkeypatch, accept_step):
    entry = _open(window, tmp_path, _rgba())
    accept_step.update(brightness=-20, contrast=35)
    previews = []
    _drive(monkeypatch, lambda d: (_chain(d), previews.append(d.runner.final())))
    window.open_recolour_wizard()
    np.testing.assert_array_equal(
        entry.document.active_layer.pixels, previews[0].active_layer.pixels
    )


def test_cancel_changes_nothing_and_clears_the_preview(window, tmp_path, monkeypatch, accept_step):
    entry = _open(window, tmp_path, _rgba())
    before = _state(entry.document)
    items = entry.document.history.undo_items()
    shown = []
    _drive(
        monkeypatch, lambda d: (_chain(d), shown.append(window.canvas.preview)), QDialog.Rejected
    )
    assert not window.open_recolour_wizard()
    assert shown[0] is not None
    assert window.canvas.preview is None
    assert _state(entry.document) == before
    assert entry.document.history.undo_items() == items


def test_the_preview_is_cleared_on_accept_and_when_exec_raises(
    window, tmp_path, monkeypatch, accept_step
):
    _open(window, tmp_path, _rgba())
    _drive(monkeypatch, _chain)
    window.open_recolour_wizard()
    assert window.canvas.preview is None

    def boom(dialog):
        _chain(dialog)
        raise RuntimeError("boom")

    _drive(monkeypatch, boom)
    with pytest.raises(RuntimeError):
        window.open_recolour_wizard()
    assert window.canvas.preview is None


def test_each_list_change_shows_a_new_preview(window, tmp_path, monkeypatch, accept_step):
    document = _open(window, tmp_path, _rgba()).document

    def script(dialog):
        renders = []

        def note():
            # The preview must be the chain as it now stands, not a stale run.
            spec = window.canvas.preview
            assert spec is not None
            fresh = ChainRunner(document)
            fresh.run(dialog.enabled_steps())
            shown = np.array(spec.render(document.rect))
            np.testing.assert_array_equal(shown, fresh.final().active_layer.pixels)
            renders.append(shown.tobytes())

        dialog.add_step("brightness_contrast")
        note()
        dialog.add_step("invert")
        note()
        accept_step.update(brightness=50)
        dialog.edit_row(0)
        note()
        dialog.set_enabled(1, False)
        note()
        dialog.set_enabled(1, True)
        dialog.step_list.setCurrentRow(1)
        dialog.move_selected(-1)
        note()
        dialog.remove_selected()
        note()
        assert all(renders[i] != renders[i - 1] for i in range(1, len(renders)))

    _drive(monkeypatch, script, QDialog.Rejected)
    window.open_recolour_wizard()


def test_a_step_dialog_sees_the_state_before_it(window, tmp_path, monkeypatch, accept_step):
    _open(window, tmp_path, _rgba())
    seen = []
    original = OperationDialog.__init__

    def init(self, operation, document, *args, **kwargs):
        seen.append(document.active_layer.pixels.copy())
        original(self, operation, document, *args, **kwargs)

    monkeypatch.setattr(OperationDialog, "__init__", init)

    def script(dialog):
        dialog.add_step("invert")
        dialog.add_step("brightness_contrast")
        seen.append(dialog.runner.chain(0).state_before(1).active_layer.pixels.copy())

    _drive(monkeypatch, script, QDialog.Rejected)
    window.open_recolour_wizard()
    np.testing.assert_array_equal(seen[0], seen[1])


def test_editing_a_step_leaves_the_menu_rows_values_alone(
    window, tmp_path, monkeypatch, accept_step
):
    _open(window, tmp_path, _rgba())
    remembered = window._operation("brightness_contrast").options
    accept_step.update(brightness=77)
    _drive(monkeypatch, _chain)
    window.open_recolour_wizard()
    assert window._operation("brightness_contrast").options == remembered


def test_the_chain_is_remembered_for_the_next_opening(window, tmp_path, monkeypatch, accept_step):
    _open(window, tmp_path, _rgba())
    _drive(monkeypatch, _chain)
    window.open_recolour_wizard()
    seen = _drive(monkeypatch, lambda d: None, QDialog.Rejected)
    window.open_recolour_wizard()
    assert [step.operation for step, _on in seen[0].rows()] == [
        "brightness_contrast", "invert", "posterize",
    ]


def test_recording_notes_one_step_per_ticked_row(window, tmp_path, monkeypatch, accept_step):
    _open(window, tmp_path, _rgba())
    window.start_macro_recording()

    def script(dialog):
        _chain(dialog)
        dialog.set_enabled(1, False)

    _drive(monkeypatch, script)
    window.open_recolour_wizard()
    steps = window.macro_recorder.stop()
    assert [step.operation for step in steps] == ["brightness_contrast", "posterize"]


def test_save_as_macro_then_running_it_gives_the_same_pixels(
    window, tmp_path, monkeypatch, accept_step
):
    entry = _open(window, tmp_path, _rgba())
    copy_doc = _rgba()
    accept_step.update(brightness=25)
    saved = []
    monkeypatch.setattr(prompts, "ask_macro_title", lambda *args, **kwargs: "Wizard chain")

    def script(dialog):
        _chain(dialog)
        saved.append(dialog.save_as_macro())

    _drive(monkeypatch, script)
    window.open_recolour_wizard()
    assert saved[0] is not None
    macro = next(m for m in window.macros if m.title == "Wizard chain")
    assert replay(macro, copy_doc).completed
    np.testing.assert_array_equal(copy_doc.active_layer.pixels, entry.document.active_layer.pixels)


def test_save_as_macro_asks_before_reusing_another_macros_title(
    window, tmp_path, macro_dir, monkeypatch, accept_step, macro_replace_prompt
):
    from daubed import macro_store

    macro_store.save(Macro("wizard-chain", "Wizard chain", (MacroStep("sepia"),)), macro_dir)
    window.reload_macros()
    _open(window, tmp_path, _rgba())
    accept_step.update(brightness=25)
    saved = []
    monkeypatch.setattr(prompts, "ask_macro_title", lambda *args, **kwargs: "WIZARD CHAIN")

    def script(dialog):
        _chain(dialog)
        saved.append(dialog.save_as_macro())

    _drive(monkeypatch, script)
    window.open_recolour_wizard()
    assert macro_replace_prompt.asked == [("Wizard chain",)]
    assert saved == [None]
    assert [(m.name, m.title) for m in window.macros] == [("wizard-chain", "Wizard chain")]


def test_load_macro_refuses_one_holding_a_blur_and_names_it(window, tmp_path, monkeypatch):
    _open(window, tmp_path, _rgba())
    good = Macro(name="good", title="Good", steps=(MacroStep("invert", {}),))
    bad = Macro(name="bad", title="Bad", steps=(MacroStep("invert", {}), MacroStep("blur", {})))
    results = []

    def script(dialog):
        results.append(dialog.load_macro(bad))
        results.append(dialog.status.text())
        results.append(dialog.load_macro(good))
        results.append([step.operation for step in dialog.enabled_steps()])

    _drive(monkeypatch, script, QDialog.Rejected)
    window.open_recolour_wizard()
    assert results[0] is False
    assert results[1].startswith("Step 2: Blur")
    assert results[2] is True
    assert results[3] == ["invert"]


def test_a_row_names_only_the_values_it_changes(window, tmp_path, monkeypatch, accept_step):
    _open(window, tmp_path, _rgba())
    accept_step.update(brightness=30)
    texts = []

    def script(dialog):
        dialog.add_step("brightness_contrast")
        item = dialog.step_list.item(0)
        texts.append((item.text(), item.toolTip()))

    _drive(monkeypatch, script, QDialog.Rejected)
    window.open_recolour_wizard()
    text, tip = texts[0]
    title, _, values = text.partition(": ")
    assert title == "Brightness / Contrast"
    assert values == "Brightness 30"
    assert "Contrast" in tip


def test_a_refusal_is_numbered_by_its_row_and_greys_edit_below_it(
    window, tmp_path, monkeypatch, accept_step
):
    entry = _open(window, tmp_path, _rgba())
    seen = []

    def script(dialog):
        entry.document.layers[0].locked = True
        dialog.add_step("invert")
        dialog.add_step("invert")
        dialog.add_step("brightness_contrast")
        dialog.set_enabled(0, False)
        dialog.step_list.setCurrentRow(2)
        seen.append((dialog.status.text(), dialog.edit_button.isEnabled()))
        entry.document.layers[0].locked = False
        dialog.set_enabled(1, True)
        dialog.step_list.setCurrentRow(2)
        seen.append((dialog.status.text(), dialog.edit_button.isEnabled()))

    _drive(monkeypatch, script, QDialog.Rejected)
    window.open_recolour_wizard()
    (refused, edit_refused), (ran, edit_ran) = seen
    # Row 1 is unticked, so the refusing chain step 1 is the list's row 2.
    assert refused.startswith("Step 2 (")
    assert edit_refused is False
    assert ran == "" and edit_ran is True


def test_ticking_a_row_by_its_checkbox_reruns_the_chain(window, tmp_path, monkeypatch, accept_step):
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    _open(window, tmp_path, _rgba())
    seen = []

    def script(dialog):
        dialog.add_step("invert")
        dialog.add_step("posterize")
        dialog.show()
        try:
            dialog.step_list.item(0).setCheckState(Qt.Unchecked)
            seen.append(dialog.enabled_steps())
            QApplication.processEvents()
            seen.append(dialog.runner.chain(0).chain)
            seen.append(dialog.step_list.item(0).checkState())
        finally:
            dialog.hide()

    _drive(monkeypatch, script, QDialog.Rejected)
    window.open_recolour_wizard()
    steps, chain, state = seen
    assert [step.operation for step in steps] == ["posterize"]
    assert chain == steps
    assert state == Qt.Unchecked


def test_ok_is_greyed_with_nothing_ticked(window, tmp_path, monkeypatch):
    _open(window, tmp_path, _rgba())
    states = []

    def script(dialog):
        ok = dialog.buttons.button(dialog.buttons.Ok)
        states.append(ok.isEnabled())
        dialog.add_step("invert")
        states.append(ok.isEnabled())
        dialog.set_enabled(0, False)
        states.append(ok.isEnabled())

    _drive(monkeypatch, script, QDialog.Rejected)
    window.open_recolour_wizard()
    assert states == [False, True, False]


def _wizard_enabled(window) -> bool:
    window._update_operation_actions()
    return window._actions[WIZARD].isEnabled()


def test_the_menu_row_greys_where_every_adjustment_refuses(window, tmp_path):
    assert not _wizard_enabled(window)
    entry = _open(window, tmp_path, indexed_doc(), "indexed")
    assert _wizard_enabled(window)
    entry.document.active_layer.locked = True
    assert _wizard_enabled(window), "a palette edit ignores a layer lock"
    entry.document.active_layer.locked = False
    entry.document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert _wizard_enabled(window), "Threshold can edit just the selected indices"
    assert window._operation_actions["threshold"].isEnabled()
    assert not window._operation_actions["invert"].isEnabled()
    entry.document.active_layer.locked = True
    assert not _wizard_enabled(window)

    rgba = _open(window, tmp_path, _rgba(), "rgba")
    assert _wizard_enabled(window)
    rgba.document.active_layer.locked = True
    assert not _wizard_enabled(window)


@pytest.mark.parametrize("indexed", [False, True], ids=["truecolour", "indexed"])
def test_threshold_add_and_edit_use_the_wizard_checkpoint(window, tmp_path, monkeypatch, indexed):
    from daubed.ui.threshold_dialog import ThresholdDialog

    palette = Palette(np.array([[30, 30, 30, 255], [150, 150, 150, 255]], dtype=np.uint8))
    pixels = np.array([[0, 1]], dtype=np.uint8)
    input_doc = Document(
        size=Size(2, 1), kind=PixelKind.INDEX8 if indexed else PixelKind.RGBA8,
        palette=palette if indexed else None,
        layers=[Layer(pixels=pixels if indexed else palette.entries[pixels], name="Layer")],
    )
    document = _open(window, tmp_path, input_doc).document
    before = _state(document)
    nested = []
    expected_add = [[0, 1]] if indexed else [[[255] * 4, [0, 0, 0, 255]]]
    expected_edit = [[1, 1]] if indexed else [[[0, 0, 0, 255]] * 2]

    def configure(dialog):
        assert dialog._document is not document
        if indexed:
            assert dialog._document.palette.entries[:, 0].tolist() == [225, 105]
        else:
            assert dialog._document.active_layer.pixels[0, :, 0].tolist() == [225, 105]
        dialog._apply_preset({"cutoff": 240 if nested else 128})
        preview = window.canvas.preview
        assert preview is not None
        np.testing.assert_array_equal(
            preview.render(document.rect), expected_edit if nested else expected_add
        )
        assert _state(document) == before and not document.history.undo_items()
        nested.append(dialog.values()["cutoff"])
        dialog.accept()
        return dialog.result()

    def wizard(dialog):
        dialog.add_step("invert")
        dialog.add_step("threshold")
        dialog.edit_row(1)
        assert _state(document) == before and not document.history.undo_items()

    monkeypatch.setattr(ThresholdDialog, "exec_", configure)
    _drive(monkeypatch, wizard)
    assert window.open_recolour_wizard()
    assert nested == [128, 240]
    assert window.canvas.preview is None
    np.testing.assert_array_equal(document.active_layer.pixels, expected_edit)
    assert [entry.description for entry in document.history.undo_items()] == [TITLE]
    window.undo()
    assert _state(document) == before


def test_several_selected_images_each_get_the_chain(
    window, tmp_path, monkeypatch, accept_step, selection_run_prompt
):
    a = _open(window, tmp_path, _rgba(1), "a")
    b = _open(window, tmp_path, _rgba(2), "b")
    window.activate_document(window._docset.index_of(a))
    window._on_strip_select_requested([a.uid, b.uid], "range")
    selection_run_prompt.answer = "all"
    before = {id(e): _state(e.document) for e in (a, b)}
    _drive(monkeypatch, lambda d: d.add_step("invert"))
    assert window.open_recolour_wizard()
    for entry in (a, b):
        assert _state(entry.document) != before[id(entry)]
        assert entry.document.history.undo_items()[-1].description == TITLE


def test_regions_remember_their_own_steps_even_when_moved_or_unticked(window, tmp_path):
    doc = _open(window, tmp_path, _rgba()).document
    d = RecolourWizardDialog(window, doc)
    d.add_step("invert")
    d.set_enabled(0, False)
    d.add_region(KIND_COLOUR)
    d.add_step("sepia", edit=False)
    d.load_macro(Macro("a", "A", (MacroStep("invert"),)))
    d.move_region(-1)
    assert [s.operation for s in d.recipe().regions[0].steps] == ["sepia", "invert"]
    assert d.recipe().regions[1].steps == ()
    assert not d.recipe_row.macro_action.isEnabled()
    reopened = RecolourWizardDialog(window, doc, d.draft())
    reopened.region_list.setCurrentRow(1)
    assert reopened.rows() == [(MacroStep("invert"), False)]
    reopened.remove_region()
    assert len(reopened.recipe().regions) == 1
    reopened.add_region(KIND_REST)
    assert not next(a for a in reopened.region_menu.actions() if a.data() == KIND_REST).isEnabled()
    reopened.reject()
    d.reject()


def test_region_preview_and_outline_do_not_change_selection_or_history(
    window, tmp_path, monkeypatch,
):
    doc = _open(window, tmp_path, indexed_doc()).document
    seen = []
    actual = window.canvas.set_selection_preview

    def capture(selection):
        seen.append(selection)
        actual(selection)

    monkeypatch.setattr(window.canvas, "set_selection_preview", capture)
    d = RecolourWizardDialog(window, doc)
    before = _state(doc)
    history = doc.history.undo_items()
    region = Region(KIND_INDICES, first_index=2, last_index=4, quick=Quick(brightness=45))
    d.load_recipe(replace(as_recipe(()), regions=(region,)))
    d.show_box.setChecked(True)
    pixels = doc.active_layer.pixels
    mask = (pixels >= 2) & (pixels <= 4) & (doc.palette.entries[pixels, 3] != 0)
    np.testing.assert_array_equal(seen[-1].filled_coverage_window(doc.rect), mask * 255)
    shown = window.canvas.preview.palette.entries.copy()
    assert np.any(shown[2:5] != doc.palette.entries[2:5])
    d.region_list.item(0).setCheckState(Qt.Unchecked)
    d._refresh()
    assert seen[-1] is None and window.canvas.preview is None
    d.region_list.item(0).setCheckState(Qt.Checked)
    d._refresh()
    assert seen[-1] is not None
    d.reject()
    assert seen[-1] is None and window.canvas.preview is None
    assert _state(doc) == before and doc.selection is None
    assert doc.history.undo_items() == history


def test_nested_indexed_preview_blends_from_before_the_first_region_step(
    window, tmp_path, monkeypatch,
):
    from daubed.core.preview import preview_for
    from daubed.ops import OPERATIONS

    doc = _open(window, tmp_path, indexed_doc()).document
    region = Region(KIND_INDICES, first_index=2, last_index=4, quick=Quick(brightness=45),
                    steps=(MacroStep("brightness_contrast", {"contrast": 25}),))
    d = RecolourWizardDialog(window, doc, replace(as_recipe(()), regions=(region,)))
    expected = d.runner.final().palette.entries.copy()
    before = doc.palette.entries.copy()
    assert np.any(expected != before)

    def factory(operation, base, parent, preview):
        class Child(QDialog):
            def exec_(self):
                op = OPERATIONS["brightness_contrast"]()
                preview(preview_for(op, {**op.options, "contrast": 25}, base))
                np.testing.assert_array_equal(window.canvas.preview.palette.entries, expected)
                return QDialog.Rejected
        return Child()

    monkeypatch.setattr(window, "operation_dialog", factory)
    assert not d.edit_row(0)
    d.reject()


def test_index_outline_uses_shown_indices_and_treats_missing_entries_as_transparent(window):
    palette = Palette(np.array([[0, 0, 0, 0], [40, 80, 120, 255]], dtype=np.uint8))
    doc = Document(Size(3, 1), PixelKind.INDEX8, palette=palette, layers=[
        Layer(pixels=np.array([[1, 0, 0]], dtype=np.uint8), name="Lower"),
        Layer(pixels=np.array([[0, 1, 2]], dtype=np.uint8), name="Upper"),
    ])
    doc.active_index = 1
    window._adopt_document(doc, None)
    region = Region(KIND_INDICES, first_index=1, last_index=1)
    d = RecolourWizardDialog(window, doc, replace(as_recipe(()), regions=(region,)))
    from unittest.mock import patch

    with patch.object(window.canvas, 'set_selection_preview') as show:
        d.show_box.setChecked(True)
        np.testing.assert_array_equal(show.call_args.args[0].filled_coverage_window(doc.rect),
                                      [[255, 255, 0]])
        window.canvas.set_frame_view_enabled(True)
        d._show_region()
        np.testing.assert_array_equal(show.call_args.args[0].filled_coverage_window(doc.rect),
                                      [[0, 255, 0]])
    d.reject()


def test_empty_region_can_collect_parameterized_steps_without_preview(window, accept_step):
    doc = _rgba()
    doc.active_layer.pixels[:] = [0, 0, 255, 255]
    d = RecolourWizardDialog(window, doc)
    d.add_region(KIND_COLOUR)
    assert d.runner.results[1].skipped
    accept_step.update(contrast=45)
    assert d.add_step("brightness_contrast") and d.edit_button.isEnabled()
    assert d.recipe().regions[1].steps[0].values["contrast"] == 45
    np.testing.assert_array_equal(d.runner.final().active_layer.pixels, doc.active_layer.pixels)
    d.reject()


def test_index_writing_step_never_previews_remapped_indices_in_region(window, monkeypatch):
    from daubed.ui.threshold_dialog import ThresholdDialog

    doc = indexed_doc()
    d = RecolourWizardDialog(window, doc)
    d.add_region(KIND_INDICES)

    def edit(child):
        child._apply_preset({"cutoff": 128})
        np.testing.assert_array_equal(
            window.canvas.preview.render(doc.rect), doc.active_layer.pixels
        )
        return QDialog.Accepted

    monkeypatch.setattr(ThresholdDialog, "exec_", edit)
    assert d.add_step("threshold")
    assert d.runner.refusal and not d.buttons.button(d.buttons.Ok).isEnabled()
    d.reject()


def test_recording_allows_a_region_recipe_ok(window, tmp_path):
    doc = _open(window, tmp_path, _rgba()).document
    window.start_macro_recording()
    d = RecolourWizardDialog(window, doc, as_recipe((MacroStep("invert"),)))
    ok = d.buttons.button(d.buttons.Ok)
    assert ok.isEnabled()
    d.add_region(KIND_REST)
    assert ok.isEnabled() and not ok.toolTip()
    d.reject()


# Aiming Quick adjust
# ----------------------------------------------------------------------


def _soft_reds() -> Document:
    """Reds either side of 0 deg, two of them in a Colour range's falloff, and
    an unreached blue: opaque truecolour."""
    import colorsys

    hues = [(0, 0.45), (5, 0.55), (17, 0.4), (343, 0.6), (230, 0.5)]
    colours = [
        [round(v * 255) for v in colorsys.hls_to_rgb(h / 360.0, light, 0.7)] for h, light in hues
    ]
    pixels = np.full((1, len(colours), 4), 255, dtype=np.uint8)
    pixels[0, :, :3] = colours
    return Document(
        Size(len(colours), 1), PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


#: Reds round 0 deg with a falloff of 15: hues 17 and 343 are reached about half.
_REDS = Region(KIND_COLOUR, hue=HueRangeBounds(350, 10, 15, 15))


def _aim_window(window, doc, *regions, selected=0):
    """The wizard on `regions` and its Aim window, built as Aim at a Target
    builds it but not run modally."""
    d = RecolourWizardDialog(window, doc)
    d.load_recipe(replace(as_recipe(()), regions=tuple(regions)))
    d.select_region(selected)
    panel = d.region_panel
    panel.aim_dialog = panel.make_aim_dialog()
    return d, panel.aim_dialog.aim_row


def test_aim_sets_quick_adjust_as_one_edit_and_its_after_line_outlives_the_timer(window):
    from PyQt5.QtTest import QTest

    doc = _soft_reds()
    d, row = _aim_window(window, doc, _REDS)
    assert d.region_panel.aim_button is not None
    edits = []
    d.region_panel.regionChanged.connect(edits.append)
    row.ticks["lightness"].setChecked(True)
    row.spins["lightness"].setValue(25)
    # The window has no sliders of its own; the guide names the wizard's.
    from daubed.ui.recolour_region_panel import AIM_WINDOW_GUIDE

    assert AIM_WINDOW_GUIDE in row.figures.text()
    row.aim_button.click()
    assert len(edits) == 1
    quick = d.recipe().regions[0].quick
    assert quick.lightness < 0 and quick.brightness == 0 and quick.contrast == 0
    assert d.region_panel.fields["lightness"].value() == quick.lightness
    # The wizard reran at once, so its 80 ms rerun cannot clear the result.
    QTest.qWait(200)
    assert "After Aim" in row.figures.text()
    d.region_panel.aim_dialog = None
    d.reject()


@pytest.mark.parametrize("case", ["off", "empty", "earlier refused", "own refusal",
                                  "indexed selection"])
def test_the_aim_window_says_why_it_has_nothing_to_aim(window, case):
    from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
    from daubed.ops.recolour_chain import NEEDS_INDEXED
    from daubed.ui.recolour_wizard_dialog import AIM_EMPTY, AIM_NOT_RUN, AIM_OFF

    doc, regions, selected = _soft_reds(), (_REDS,), 0
    if case == "off":
        regions, expected = (replace(_REDS, enabled=False),), AIM_OFF
    elif case == "empty":
        regions = (Region(KIND_COLOUR, hue=HueRangeBounds(100, 140, 5, 5)),)
        expected = AIM_EMPTY
    elif case == "earlier refused":
        regions, selected, expected = (Region(KIND_INDICES), _REDS), 1, AIM_NOT_RUN
    elif case == "own refusal":
        regions, expected = (Region(KIND_INDICES), _REDS), NEEDS_INDEXED
    else:
        doc = indexed_doc()
        doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
        expected = SELECTION_ON_INDEXED_REASON
    d, row = _aim_window(window, doc, *regions, selected=selected)
    assert row.figures.text() == expected
    assert not row.aim_button.isEnabled() and not row.use_current_button.isEnabled()
    d.region_panel.aim_dialog = None
    d.reject()


def test_the_aim_window_says_the_regions_own_steps_are_not_aimed_through(window):
    from daubed.ui.recolour_wizard_dialog import AIM_STEPS_NOTE

    d, row = _aim_window(window, _soft_reds(), _REDS)
    assert AIM_STEPS_NOTE not in row.notes.text()
    d.region_panel.aim_dialog = None
    d.add_step("invert", edit=False)
    d.region_panel.aim_dialog = d.region_panel.make_aim_dialog()
    assert AIM_STEPS_NOTE in d.region_panel.aim_dialog.aim_row.notes.text()
    d.region_panel.aim_dialog = None
    d.reject()


def test_re_aiming_after_an_upper_region_changes_measures_afresh(window):
    from daubed.core import target_solve as ts
    from tests.test_quick_aim import _assert_lands, _landed

    doc = _soft_reds()
    upper = replace(_REDS, quick=Quick(hue=-30))
    lower = Region(KIND_COLOUR, hue=HueRangeBounds(330, 30, 20, 20))
    d, row = _aim_window(window, doc, upper, lower, selected=1)
    target = ts.Target(lightness=30.0)

    def aim():
        row = d.region_panel.aim_dialog.aim_row
        row.ticks["lightness"].setChecked(True)
        row.spins["lightness"].setValue(30)
        row.aim_button.click()
        _assert_lands(_landed(doc, d.recipe(), 1), target)

    aim()
    d.region_panel.aim_dialog = None
    d.select_region(0)
    d.region_panel._quick_edit("lightness", 40)
    d._refresh()
    d.select_region(1)
    d.region_panel.aim_dialog = d.region_panel.make_aim_dialog()
    aim()
    d.region_panel.aim_dialog = None
    d.reject()


def _two_reds_and_a_blue():
    colours = [(110, 20, 20), (90, 10, 15), (200, 60, 60), (190, 50, 45), (40, 60, 200)]
    pixels = np.full((1, len(colours), 4), 255, dtype=np.uint8)
    pixels[0, :, :3] = colours
    return Document(
        Size(len(colours), 1), PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def test_a_pick_fits_and_names_the_region_until_the_user_renames_it(window, monkeypatch):
    from PyQt5.QtWidgets import QInputDialog

    from daubed.core import colour_words, target_solve
    from daubed.ui.recolour_wizard_dialog import WizardDraft

    doc = _two_reds_and_a_blue()
    d = RecolourWizardDialog(window, doc)
    d.add_region(KIND_COLOUR)
    panel = d.region_panel

    def pick(rgb):
        panel._picked((*rgb, 255))
        return d._current.criterion

    region = pick((110, 20, 20))
    fit = colour_words.fitted((110, 20, 20), target_solve.gather(doc)).region
    assert (region.hue, region.saturation, region.lightness) == (
        fit.hue, fit.saturation, fit.lightness)
    assert region.name == "Dark reds"
    assert d.region_list.item(1).text().startswith("Dark reds")
    assert panel.hue_bar.label == "Dark reds"
    assert d._colour_samples() is d._colour_samples()
    assert pick((200, 60, 60)).name == "Reds"
    names = iter([("Hat", True), ("", True)])
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: next(names))
    d.rename_region()
    assert pick((110, 20, 20)).name == "Hat"
    # Renamed to nothing: the next pick names it again.
    d.rename_region()
    assert pick((110, 20, 20)).name == "Dark reds"

    # The draft keeps which names the wizard gave.
    draft = d.draft()
    assert [e.auto_named for e in draft.extras] == [False, True]
    reopened = RecolourWizardDialog(window, doc, draft)
    reopened.select_region(1)
    reopened.region_panel._picked((40, 60, 200, 255))
    assert reopened._current.criterion.name == "Blues"
    # A draft from before the extras reads every name as the user's own.
    older = RecolourWizardDialog(
        window, doc, WizardDraft(draft.recipe, draft.checked, draft.selected))
    older.select_region(1)
    older.region_panel._picked((40, 60, 200, 255))
    assert older._current.criterion.name == "Dark reds"
    for dialog in (d, reopened, older):
        dialog.reject()
