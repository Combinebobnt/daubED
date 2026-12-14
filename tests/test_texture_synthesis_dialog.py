"""Synthesise Texture's dialog and its Effects row.

The quilt is pinned by `tests/test_texture_synthesis.py` and the document
side by `tests/test_texture_synthesis_op.py`. This file is about the
dialog's own state (refusals, the estimate, the preview it builds and hands
back) and the window: the row's enabled state, and OK opening a new image
while the sampled one is left alone.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.core.progress import Cancelled
from daubed.core.selection import Selection
from daubed.ops import texture_synthesis as op
from daubed.ops.texture_synthesis import (
    NO_PATCH_REASON,
    SAMPLE_TOO_LARGE_REASON,
    TILE_NONE,
    Settings,
)
from daubed.ui import command_registry, preview_worker
from daubed.ui.main_window import (
    FINISH_CANVAS_EDIT,
    SYNTHESISE_TEXTURE_NEEDS_IMAGE,
    SYNTHESISE_TEXTURE_NOT_RECORDED,
    SYNTHESISE_TEXTURE_TIP,
)
from daubed.ui.texture_synthesis_dialog import (
    PREVIEW_BOX,
    PREVIEW_OFF_NOTE,
    PREVIEW_SECONDS_LIMIT,
    TextureSynthesisDialog,
    describe_seconds,
    preview_image,
)

ACTION = "effects-synthesise-texture"


def _rgba(h=32, w=32, seed=1):
    pixels = np.random.default_rng(seed).integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="Sample")]
    )


class _Recording:
    """A synchronous executor that also counts what it was asked to build."""

    def __init__(self):
        self.inner = preview_worker.SynchronousPreviewExecutor()
        self.submitted = 0
        self.joined = 0

    def submit(self, build, token, on_done):
        self.submitted += 1
        self.inner.submit(build, token, on_done)

    def cancel_and_join(self):
        self.joined += 1

    @property
    def busy(self):
        return False


def _dialog(doc=None, **settings):
    executor = _Recording()
    dialog = TextureSynthesisDialog(doc or _rgba(), None, settings=Settings(**settings),
                                    executor=executor)
    return dialog, executor


def test_a_quick_preview_is_built_shown_and_handed_back(qapp):
    dialog, executor = _dialog(width=24, height=24, patch_size=8)
    assert dialog.preview_box.isChecked() and dialog._ok.isEnabled()
    assert executor.submitted == 1
    result = dialog.finished_result()
    assert result is not None and result.size == Size(24, 24)
    # Shown two by two: a 48 square tile pair enlarged by a whole factor.
    assert dialog.picture.pixmap().width() == 48 * (PREVIEW_BOX // 48)
    dialog.show_tiled.setChecked(False)
    assert dialog.picture.pixmap().width() == 24 * (PREVIEW_BOX // 24)
    assert executor.submitted == 1
    dialog.accept()
    assert executor.joined == 1
    dialog.deleteLater()


def test_a_settings_change_rebuilds_and_the_old_result_is_not_handed_back(qapp):
    dialog, executor = _dialog(width=24, height=24, patch_size=8)
    first = dialog.finished_result()
    dialog.fields["seed"].setValue(2)
    assert executor.submitted == 2
    second = dialog.finished_result()
    assert second is not None and second is not first and dialog._finished[0].seed == 2
    dialog.preview_box.setChecked(False)
    dialog.fields["seed"].setValue(3)
    assert executor.submitted == 2 and dialog.finished_result() is None
    assert dialog.picture.pixmap() is None or dialog.picture.pixmap().isNull()
    dialog.reject()
    assert executor.joined == 1
    dialog.deleteLater()


class _Deferred:
    """Holds each build until the test runs and delivers it, so a build can
    finish late, out of order, or before its queued delivery is processed."""

    def __init__(self):
        self.jobs = []
        self.joined = 0

    def submit(self, build, token, on_done):
        self.jobs.append((build, token, on_done))

    def run(self, i):
        build, token, _on_done = self.jobs[i]
        return preview_worker._run(build, token)

    def deliver(self, i, outcome):
        self.jobs[i][2](*outcome)

    def cancel_and_join(self):
        self.joined += 1

    @property
    def busy(self):
        return False


def _deferred_dialog(doc=None):
    executor = _Deferred()
    dialog = TextureSynthesisDialog(doc or _rgba(), None,
                                    settings=Settings(width=24, height=24, patch_size=8),
                                    executor=executor)
    return dialog, executor


def _shown(dialog):
    return dialog.picture.pixmap().toImage()


def test_returning_to_finished_settings_drops_the_build_for_others(qapp):
    dialog, executor = _deferred_dialog()
    executor.deliver(0, executor.run(0))
    first = dialog.finished_result()
    assert first is not None
    dialog.fields["seed"].setValue(2)
    dialog.fields["seed"].setValue(1)
    assert len(executor.jobs) == 2 and executor.jobs[1][1].cancelled
    # Seed 2's build lands late: it must not replace seed 1's under seed 1's settings.
    executor.deliver(1, executor.run(1))
    assert dialog.finished_result() is first
    assert _shown(dialog) == preview_image(first.layers[0].pixels, None, True).toImage()
    dialog.reject()
    dialog.deleteLater()


def test_ok_keeps_a_finished_build_whose_delivery_is_still_queued(qapp):
    dialog, executor = _deferred_dialog()
    outcome = executor.run(0)
    assert outcome[0] is not None and dialog.finished_result() is None
    dialog.accept()
    assert dialog.finished_result() is outcome[0]
    executor.deliver(0, outcome)
    assert dialog.finished_result() is outcome[0]
    dialog.deleteLater()

    # One built for settings since left is not the result.
    dialog, executor = _deferred_dialog()
    executor.run(0)
    dialog.fields["seed"].setValue(2)
    dialog.accept()
    assert dialog.finished_result() is None
    dialog.deleteLater()


def test_an_indexed_sample_previews_through_its_palette(qapp):
    palette = Palette(np.array([
        [10, 40, 90, 255], [200, 190, 60, 255], [90, 52, 11, 255], [90, 52, 11, 255],
        [240, 240, 230, 255], [200, 10, 10, 0], [3, 4, 5, 255], [120, 128, 7, 255],
    ], dtype=np.uint8), trns_length=6)
    pixels = np.array([2, 3, 4, 6], dtype=np.uint8)[
        np.random.default_rng(1).integers(0, 4, (24, 24))
    ]
    pixels[:, :2] = 5  # transparent, not 0: outside the sample
    doc = Document(size=Size(24, 24), kind=PixelKind.INDEX8, palette=palette,
                   layers=[Layer(pixels=pixels, name="Sample")])
    dialog, _executor = _dialog(doc, width=24, height=24, patch_size=8)
    result = dialog.finished_result()
    assert result is not None and result.kind == PixelKind.INDEX8
    assert np.array_equal(result.palette.entries, palette.entries)
    assert set(np.unique(result.layers[0].pixels)) <= {2, 3, 4, 6}
    image = _shown(dialog)
    assert not image.isNull()
    assert all(image.pixelColor(x, y).alpha() == 255
               for x in range(0, image.width(), 7) for y in range(0, image.height(), 7))
    dialog.reject()
    dialog.deleteLater()


def test_a_slow_run_starts_with_preview_off_and_says_why(qapp, monkeypatch):
    monkeypatch.setattr(op, "estimate", lambda sample, settings: (1, PREVIEW_SECONDS_LIMIT + 1))
    monkeypatch.setattr("daubed.ui.texture_synthesis_dialog.estimate", op.estimate)
    dialog, executor = _dialog()
    assert not dialog.preview_box.isChecked() and executor.submitted == 0
    assert PREVIEW_OFF_NOTE in dialog.estimate.text()
    assert dialog._ok.isEnabled()
    dialog.preview_box.setChecked(True)
    assert executor.submitted == 1 and PREVIEW_OFF_NOTE not in dialog.estimate.text()
    dialog.reject()
    dialog.deleteLater()


def test_refusals_grey_ok_and_stop_the_preview(qapp):
    dialog, executor = _dialog(width=16, height=64, patch_size=16)
    assert not dialog._ok.isEnabled()
    assert dialog.refusal.text().startswith("Width 16") and executor.submitted == 0
    dialog.fields["tile"].setCurrentIndex(3)  # None
    assert dialog.settings().tile == TILE_NONE
    assert dialog._ok.isEnabled() and not dialog.refusal.isVisible()
    assert not dialog.show_tiled.isEnabled()
    dialog.reject()
    dialog.deleteLater()

    doc = _rgba()
    doc.selection = Selection.from_rect(Rect(0, 0, 10, 32))
    dialog, executor = _dialog(doc)
    assert dialog.refusal.text() == NO_PATCH_REASON and not dialog._ok.isEnabled()
    dialog.fields["patch_size"].setValue(8)
    assert dialog._ok.isEnabled()
    dialog.reject()
    dialog.deleteLater()


def test_the_estimate_line_words_its_durations():
    assert describe_seconds(0.2) == "Under a second."
    assert describe_seconds(12.4) == "About 12 seconds."
    assert describe_seconds(300) == "About 5 minutes."


def test_a_large_result_is_shrunk_into_the_box(qapp):
    pixmap = preview_image(np.zeros((300, 600, 4), np.uint8), None, True)
    assert (pixmap.width(), pixmap.height()) == (PREVIEW_BOX, PREVIEW_BOX // 2)


# ----------------------------------------------------------------------
# The window
# ----------------------------------------------------------------------


def _adopt(window, doc):
    window._adopt_document(doc, None, append=True)
    return doc


def test_the_command_ships_unbound_in_the_effects_section():
    assert command_registry.by_id()[ACTION].label == "Synthesise Texture..."
    assert command_registry.default_for(ACTION) == ("", "")
    assert command_registry.section_of(ACTION) == "Effects"


def test_the_row_greys_with_a_reason_for_each_gate(window, monkeypatch):
    action = window._actions[ACTION]
    monkeypatch.setattr(TextureSynthesisDialog, "exec_", lambda d: pytest.fail("opened"))
    window._update_operation_actions()
    assert not action.isEnabled() and action.statusTip() == SYNTHESISE_TEXTURE_NEEDS_IMAGE
    window.synthesise_texture()

    doc = _adopt(window, _rgba())
    window._update_operation_actions()
    assert action.isEnabled() and action.statusTip() == SYNTHESISE_TEXTURE_TIP

    with monkeypatch.context() as patch:
        # A derived image commits a live tool first; only a held stroke refuses.
        patch.setattr(type(window.canvas), "stroke_in_progress", True)
        window._update_operation_actions()
        assert not action.isEnabled() and action.statusTip() == FINISH_CANVAS_EDIT
    window._update_operation_actions()
    assert action.isEnabled()

    window.start_macro_recording()
    assert not action.isEnabled() and action.statusTip() == SYNTHESISE_TEXTURE_NOT_RECORDED
    window.synthesise_texture()
    assert not window.macro_recorder.steps
    window.macro_recorder.stop()
    window._update_macro_actions()
    assert action.isEnabled()

    # Read only: a locked or hidden layer is a fine sample.
    doc.active_layer.locked = True
    doc.active_layer.visible = False
    window._update_document_actions()
    assert action.isEnabled()

    group = LayerGroup(next_uid(), "Bricks")
    doc.active_layer.group_uid = group.uid
    doc.layer_groups = (group,)
    doc.active_group = group.uid
    window._update_document_actions()
    assert not action.isEnabled() and "layer group" in action.statusTip()


def test_a_sample_over_the_cap_is_refused_before_the_dialog(window, monkeypatch):
    monkeypatch.setattr(TextureSynthesisDialog, "exec_", lambda d: pytest.fail("opened"))
    _adopt(window, _rgba(257, 20))
    window.synthesise_texture()
    assert window.status_message == SAMPLE_TOO_LARGE_REASON


def test_ok_opens_the_previewed_texture_as_a_new_image_and_leaves_the_sample_alone(
    window, monkeypatch
):
    monkeypatch.setattr(preview_worker, "default_executor", _Recording)
    doc = _adopt(window, _rgba())
    before = doc.active_layer.pixels.copy()
    count = len(window._docset)
    seen = {}

    def exec_(dialog):
        dialog.fields["width"].setValue(40)
        dialog.fields["height"].setValue(40)
        seen["preview"] = dialog.finished_result()
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(TextureSynthesisDialog, "exec_", exec_)
    monkeypatch.setattr(op, "synthesise_document", lambda *a, **k: pytest.fail("quilted twice"))
    window.synthesise_texture()
    assert window.status_message == "New 40x40 texture from the sample."
    assert len(window._docset) == count + 1
    assert window._document is seen["preview"]
    assert window._document.size == Size(40, 40)
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert not doc.history.undo_items()

    def reopened(dialog):
        seen["settings"] = dialog.settings()
        return QDialog.Rejected

    window.activate_document(next(i for i, e in enumerate(window._docset) if e.document is doc))
    monkeypatch.setattr(TextureSynthesisDialog, "exec_", reopened)
    window.synthesise_texture()
    assert seen["settings"] == Settings(width=40, height=40)
    assert len(window._docset) == count + 1


def test_the_window_keeps_one_preview_worker_across_openings(window, monkeypatch):
    made, used = [], []
    monkeypatch.setattr(
        preview_worker, "default_executor", lambda: made.append(_Recording()) or made[-1]
    )
    monkeypatch.setattr(TextureSynthesisDialog, "exec_",
                        lambda dialog: used.append(dialog._executor) or QDialog.Rejected)
    _adopt(window, _rgba())
    window.synthesise_texture()
    window.synthesise_texture()
    assert len(made) == 1 and used == [made[0], made[0]]


def test_ok_without_a_preview_runs_with_progress_and_a_cancel_opens_nothing(window, monkeypatch):
    doc = _adopt(window, _rgba())
    count = len(window._docset)

    def exec_(dialog):
        # The opening preview stays valid with Preview off, so a setting moves too.
        dialog.preview_box.setChecked(False)
        dialog.fields["seed"].setValue(dialog.settings().seed + 1)
        assert dialog.finished_result() is None
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(TextureSynthesisDialog, "exec_", exec_)
    real = op.synthesise_document

    def cancelled(*args, **kwargs):
        raise Cancelled

    monkeypatch.setattr(op, "synthesise_document", cancelled)
    window.synthesise_texture()
    assert len(window._docset) == count and window._document is doc

    monkeypatch.setattr(op, "synthesise_document", real)
    window.synthesise_texture()
    assert len(window._docset) == count + 1
    assert window._document.size == Size(128, 128)
