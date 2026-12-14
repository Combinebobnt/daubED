"""The JPEG, AVIF and WebP save prompts reopen on the last quality saved in
that format this session, one memory per format; Restore Defaults puts back
the codec's own default."""

from __future__ import annotations

import pytest
from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from daubed.io import avif_doc, jpeg_doc, webp_doc
from daubed.ui import dialog_memory
from daubed.ui.jpeg_save_dialog import JpegSaveDialog
from daubed.ui.webp_save_dialog import WebpSaveDialog


def _drive(monkeypatch, cls, act=None, result=QDialog.Accepted) -> list:
    seen = []

    def fake_exec(self):
        seen.append(self)
        if act is not None:
            act(self)
        return result

    monkeypatch.setattr(cls, "exec_", fake_exec)
    return seen


def _quality(value):
    def act(dialog):
        dialog.quality_field.setValue(value)
    return act


def _restore(dialog):
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()


def test_jpeg_reopens_at_the_last_quality_saved(window, tmp_path, monkeypatch):
    window.new_file()
    _drive(monkeypatch, JpegSaveDialog, _quality(70))
    assert window._write_to(tmp_path / "a.jpg")

    seen = _drive(monkeypatch, JpegSaveDialog, result=QDialog.Rejected)
    window._write_to(tmp_path / "b.jpg")
    assert seen[0].quality() == 70


def test_avif_keeps_its_own_default_after_a_jpeg_save(window, monkeypatch, tmp_path):
    window.new_file()
    _drive(monkeypatch, JpegSaveDialog, _quality(70))
    assert window._write_to(tmp_path / "a.jpg")

    dialog = window._lossy_quality_dialog(avif_doc, "message")
    assert dialog.quality() == avif_doc.DEFAULT_QUALITY
    assert window._lossy_quality_dialog(jpeg_doc, "message").quality() == 70


def test_a_cancelled_jpeg_prompt_records_nothing(window, tmp_path, monkeypatch):
    window.new_file()
    _drive(monkeypatch, JpegSaveDialog, _quality(70), result=QDialog.Rejected)
    window._write_to(tmp_path / "a.jpg")
    assert window._dialog_memory.recall(dialog_memory.SAVE_JPEG) is None


def test_jpeg_restore_defaults_puts_back_the_codec_default(qapp):
    dialog = JpegSaveDialog("message", 70, codec_default=jpeg_doc.DEFAULT_QUALITY)
    assert dialog.quality() == 70
    _restore(dialog)
    assert dialog.quality() == jpeg_doc.DEFAULT_QUALITY


def _two_layers(window):
    window.new_file()
    window.add_layer()
    assert len(window.document.layers) == 2


def test_webp_reopens_lossy_at_the_last_quality(window, tmp_path, monkeypatch):
    _two_layers(window)

    def lossy_40(dialog):
        dialog.lossy_check.setChecked(True)
        dialog.quality_field.setValue(40)

    _drive(monkeypatch, WebpSaveDialog, lossy_40)
    assert window._write_to(tmp_path / "a.webp")

    seen = _drive(monkeypatch, WebpSaveDialog, result=QDialog.Rejected)
    window._write_to(tmp_path / "b.webp")
    assert not seen[0].lossless()
    assert seen[0].quality() == 40


def test_webp_restore_defaults_is_lossless_at_the_codec_quality(qapp):
    dialog = WebpSaveDialog(
        lambda _animate: "message", 40, lossy_default=True,
        codec_default=webp_doc.DEFAULT_QUALITY,
    )
    assert not dialog.lossless()
    _restore(dialog)
    assert dialog.lossless()
    assert dialog.quality() == webp_doc.DEFAULT_QUALITY


@pytest.mark.parametrize("lossless", [True, False])
def test_the_batch_path_shares_the_webp_memory(window, monkeypatch, lossless):
    window._dialog_memory.record(
        dialog_memory.SAVE_WEBP, dialog_memory.SaveQualityAnswer(33, lossless)
    )
    quality, options = window._webp_opening()
    assert quality == 33
    assert options["lossy_default"] is (not lossless)
