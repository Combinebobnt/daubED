"""The menu transactions, including the layer-local source binding."""

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.ops.provenance import extract
from daubed.ui.alpha_from_layer_dialog import AlphaFromLayerDialog
from daubed.ui.operation_dialog import OperationDialog
from daubed.ui.recolour_wizard_dialog import RecolourWizardDialog
from tests.test_layer_multi_select_menu import ctrl_select

MIXER = "adjustments-channel_mixer"
LUMA = "adjustments-luma_alpha"
C2A = "adjustments-colour_to_alpha"
DONOR = "layer-alpha-from-layer"
WIZARD = "adjustments-recolour-wizard"


def _adopt(window):
    shape = (16, 20, 4)
    first = Layer(pixels=np.full(shape, (255, 255, 255, 161), dtype=np.uint8), name="Mask")
    second = Layer(pixels=np.full(shape, (255, 0, 0, 255), dtype=np.uint8), name="Mask")
    target = Layer(pixels=np.full(shape, (128, 128, 128, 64), dtype=np.uint8), name="Ink")
    for donor in (first, second):
        donor.visible = False
        donor.locked = True
        donor.opacity = 0.15
    first.pixels[0, 0] = (255, 255, 255, 0)
    target.pixels[0, 1] = (10, 40, 90, 0)
    doc = Document(size=Size(20, 16), kind=PixelKind.RGBA8, layers=[first, second, target])
    doc.active_index = 2
    window._adopt_document(doc, None, append=True)
    return doc, target, first, second


def _unexpected(*_args, **_kwargs):
    pytest.fail("a pending canvas edit must not open an operation dialog")


@pytest.mark.parametrize("key", [MIXER, LUMA, C2A, DONOR, WIZARD])
def test_pending_move_refuses_actions_and_direct_invocations(window, monkeypatch, key):
    doc, target, *_ = _adopt(window)
    action = window._actions[key]
    doc.selection = Selection.from_rect(Rect(3, 3, 2, 2))
    window._after_selection_change()
    window.select_tool("bounds")
    assert window.canvas.tool.name == "bounds" and action.isEnabled()
    window.select_tool("move")
    before = target.pixels.copy()
    old_history = doc.history.undo_items()
    context = window.canvas.tool_context()
    tool = window.canvas.tool
    tool.on_press(context, 3, 3)
    tool.on_move(context, 6, 3)
    tool.on_release(context, 6, 3)
    window.canvas.stroke_finished.emit()
    assert window.canvas.tool_has_uncommitted_change
    assert not window.canvas.stroke_in_progress
    assert not np.array_equal(target.pixels, before)
    assert not action.isEnabled() and "Finish or cancel" in action.statusTip()
    with monkeypatch.context() as patch:
        patch.setattr(window, "operation_dialog", _unexpected)
        patch.setattr(AlphaFromLayerDialog, "exec_", _unexpected)
        patch.setattr(RecolourWizardDialog, "exec_", _unexpected)
        if key == DONOR:
            window.alpha_from_layer()
        elif key == WIZARD:
            assert not window.open_recolour_wizard()
        else:
            window.run_operation(key.removeprefix("adjustments-"))
    assert "Finish or cancel" in window.status_message
    assert window.canvas.cancel_on_escape()
    np.testing.assert_array_equal(target.pixels, before)
    assert doc.history.undo_items() == old_history and action.isEnabled()


@pytest.mark.parametrize(("which", "mode", "expected"), [(0, "alpha", 161), (1, "luma", 76)])
def test_duplicate_donors_bind_by_uid_and_transfer_only_alpha(
    window, monkeypatch, which, mode, expected
):
    doc, target, *donors = _adopt(window)
    donor = donors[which]
    revisions = [layer.revision for layer in donors]
    before = target.pixels.copy()
    donor_bytes = [layer.pixels.copy() for layer in donors]

    def accept(dialog):
        ok = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
        assert not ok.isEnabled()
        assert [dialog.source.itemText(i) for i in (1, 2)] == ["2 of 3: Mask", "3 of 3: Mask"]
        dialog.source.setCurrentIndex(dialog.source.findData(donor.uid))
        dialog.mode.setCurrentIndex(dialog.mode.findData(mode))
        assert ok.isEnabled()
        spec = window.canvas.preview
        assert spec.pointwise and spec.layer_uid == target.uid
        assert spec.render(Rect(1, 0, 1, 1))[0, 0].tolist() == [10, 40, 90, expected]
        dialog.preview_box.setChecked(False)
        assert window.canvas.preview is None
        dialog.preview_box.setChecked(True)
        assert window.canvas.preview is not None
        # Move the donors after binding, without changing the active target.
        doc.layers[0], doc.layers[1] = doc.layers[1], doc.layers[0]
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(AlphaFromLayerDialog, "exec_", accept)
    window.alpha_from_layer()
    assert window.canvas.preview is None
    np.testing.assert_array_equal(target.pixels[..., :3], before[..., :3])
    assert target.pixels[0, 1, 3] == expected
    assert target.pixels[0, 0, 3] == (0 if which == 0 else 76)
    assert [layer.revision for layer in donors] == revisions
    for layer, original in zip(donors, donor_bytes):
        np.testing.assert_array_equal(layer.pixels, original)
    assert [item.description for item in doc.history.undo_items()] == ["Alpha from Layer"]
    assert [item.provenance for item in extract(doc.history)] == [None]
    assert window._last_effect is None
    after = target.pixels.copy()
    window.undo()
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    donor.pixels[..., 3] = 0
    window.redo()
    np.testing.assert_array_equal(doc.active_layer.pixels, after)


@pytest.mark.parametrize("ending", ["cancel", "source", "target", "locked", "pending", "noop"])
def test_layer_dialog_never_commits_a_cancelled_or_stale_choice(window, monkeypatch, ending):
    doc, target, first, second = _adopt(window)
    before = target.pixels.copy()

    def exec_(dialog):
        dialog.source.setCurrentIndex(dialog.source.findData(first.uid))
        assert window.canvas.preview is not None
        if ending == "cancel":
            dialog.reject()
            return dialog.result()
        if ending == "source":
            doc.layers[:] = [second, target]
            doc.active_index = 1
            dialog.accept()
            assert dialog.result() != QDialog.Accepted and window.canvas.preview is None
        elif ending == "target":
            doc.active_index = 1
        elif ending == "locked":
            target.locked = True
        elif ending == "pending":
            monkeypatch.setattr(type(window.canvas), "tool_has_uncommitted_change", True)
        else:
            first.pixels[..., 3] = target.pixels[..., 3]
        return QDialog.Accepted  # Prove the window rechecks, even on a stale Accept.

    monkeypatch.setattr(AlphaFromLayerDialog, "exec_", exec_)
    window.alpha_from_layer()
    assert window.canvas.preview is None and not doc.history.undo_items()
    np.testing.assert_array_equal(target.pixels, before)


def test_alpha_actions_have_independent_reach(window, monkeypatch):
    doc, target, *_ = _adopt(window)
    layer_action, luma_action = (window._actions[key] for key in (DONOR, LUMA))
    assert layer_action.isEnabled() and luma_action.isEnabled()
    window.start_macro_recording()
    assert not layer_action.isEnabled() and luma_action.isEnabled()
    monkeypatch.setattr(AlphaFromLayerDialog, "exec_", _unexpected)
    window.alpha_from_layer()
    assert not window.macro_recorder.steps and not doc.history.undo_items()
    window.macro_recorder.stop()
    window._update_macro_actions()
    assert layer_action.isEnabled()
    target.visible = False
    window._update_document_actions()
    assert not layer_action.isEnabled() and not luma_action.isEnabled()
    assert "hidden" in layer_action.statusTip()


@pytest.mark.parametrize("key", [LUMA, DONOR])
@pytest.mark.parametrize("checkpoint", [(1, 2, ""), (2, 2, "Preparing edit")],
                         ids=["tile", "before_write"])
def test_cancelled_alpha_apply_keeps_both_layers_and_history(window, monkeypatch, key, checkpoint):
    from contextlib import nullcontext

    from daubed.core.progress import Cancelled
    from daubed.ui import progress

    doc, target, source, _ = _adopt(window)
    before = target.pixels.copy()
    original_source = source.pixels.copy()
    revisions = (target.revision, source.revision)
    reports = []

    class CancelAtStage:
        def report(self, done, total, note=""):
            reports.append((done, total, note))
            if reports[-1] == checkpoint:
                raise Cancelled

    monkeypatch.setattr(progress, "open_progress", lambda *a: nullcontext(CancelAtStage()))

    def accept(dialog):
        dialog.source.setCurrentIndex(dialog.source.findData(source.uid))
        return QDialog.Accepted

    if key == DONOR:
        monkeypatch.setattr(AlphaFromLayerDialog, "exec_", accept)
        window.alpha_from_layer()
    else:
        window.start_macro_recording()
        monkeypatch.setattr(OperationDialog, "exec_", lambda _dialog: QDialog.Accepted)
        window.run_operation("luma_alpha")
        assert not window.macro_recorder.steps
    assert reports and reports[-1] == checkpoint
    assert window.canvas.preview is None and not window._operation_running
    assert (target.revision, source.revision) == revisions
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(target.pixels, before)
    np.testing.assert_array_equal(source.pixels, original_source)


@pytest.mark.parametrize("key", [MIXER, LUMA])
def test_channel_adjustments_group_selected_layers_and_cancel_atomically(window, monkeypatch, key):
    from contextlib import nullcontext

    from daubed.core.progress import Cancelled
    from daubed.ui import progress

    doc, target, first, second = _adopt(window)
    first.visible = True
    first.locked = False
    ctrl_select(window, 0)
    assert window.layers_panel.selected_indices() == [0, 2]
    before = [layer.pixels.copy() for layer in doc.layers]
    # Both edits must be non-no-ops on this fixture even if replay starts on
    # the white source. The hidden, unselected middle layer must not run.
    values = ({"mode": "invert"} if key == MIXER else {"mode": "alpha_to_grey"})
    name = key.removeprefix("adjustments-")
    entered_second = False

    class CancelAtSecondLayer:
        def report(self, done, total, note=""):
            nonlocal entered_second
            if (done, total, note) == (1, 2, "Layer 2 of 2"):
                assert not np.array_equal(first.pixels, before[0])
                np.testing.assert_array_equal(target.pixels, before[2])
                entered_second = True
                raise Cancelled

    with monkeypatch.context() as patch:
        patch.setattr(progress, "open_progress", lambda *a: nullcontext(CancelAtSecondLayer()))
        assert not window._apply_operation_over_layers(name, values, [0, 2])
    assert entered_second
    assert not doc.history.undo_items()
    for layer, pixels in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert window._apply_operation_over_layers(name, values, [0, 2])
    assert len(doc.history.undo_items()) == 1
    assert not np.array_equal(first.pixels, before[0])
    assert not np.array_equal(target.pixels, before[2])
    np.testing.assert_array_equal(second.pixels, before[1])
    window.undo()
    for layer, pixels in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, pixels)


def test_luma_and_mixer_record_replay_and_transfer_as_operations(window, monkeypatch):
    from daubed.ops.macro import Macro, replay
    from daubed.ui.channel_mixer_dialog import ChannelMixerDialog

    doc, target, *_ = _adopt(window)
    target.pixels[0, 0] = (90, 40, 10, 255)

    def accept_mixer(dialog):
        dialog._apply_preset({"mode": "swap"})
        return QDialog.Accepted

    def accept_luma(dialog):
        dialog._apply_preset({"mode": "alpha_to_grey"})
        return QDialog.Accepted

    monkeypatch.setattr(ChannelMixerDialog, "exec_", accept_mixer)
    monkeypatch.setattr(OperationDialog, "exec_", accept_luma)
    window.start_macro_recording()
    window._actions[MIXER].trigger()
    assert target.pixels[0, 0].tolist() == [10, 40, 90, 255]
    window._actions[LUMA].trigger()
    assert target.pixels[0, 1].tolist() == [0, 0, 0, 255]
    steps = window.macro_recorder.steps
    assert [step.operation for step in steps] == ["channel_mixer", "luma_alpha"]
    assert [item.provenance.step for item in extract(doc.history)] == list(steps)
    macro = Macro("channels", "Channels", tuple(steps))
    wanted = target.pixels.copy()
    window.undo()
    window.undo()
    assert replay(macro, doc).applied == 2
    np.testing.assert_array_equal(doc.active_layer.pixels, wanted)
