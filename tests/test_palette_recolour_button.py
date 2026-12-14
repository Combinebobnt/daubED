"""The Palette dock's Recolour... button holds the window's Recolour Entries action."""

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document, PixelKind
from daubed.core.geometry import Size
from daubed.core.layer import Layer
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.ui.theme import apply_theme


@pytest.fixture
def sample_png(tmp_path):
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]],
        dtype=np.uint8,
    )
    document = Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.arange(48, dtype=np.uint8).reshape(6, 8) % 4, name="Base")
        ],
        palette=Palette(entries=entries, trns_length=4),
    )
    path = tmp_path / "sample.png"
    png_doc.save(document, path)
    return path


def test_recolour_button_shares_the_action_and_short_label(window, sample_png):
    button = window.palette_panel.recolour_button
    action = window._actions["palette-recolour-many"]
    assert button.defaultAction() is action
    assert button.text() == "Recolour..."
    assert button.toolButtonStyle() == Qt.ToolButtonTextOnly
    assert "mark" in button.toolTip().lower()
    assert not button.isEnabled()

    window.load_path(sample_png)
    assert button.isEnabled() and action.isEnabled()
    assert button.text() == "Recolour..."
    action.setEnabled(False)
    assert not button.isEnabled()
    action.setEnabled(True)
    assert button.isEnabled()

    window.convert_to_truecolour()
    assert not button.isEnabled() and not action.isEnabled()


def test_recolour_button_opens_the_dialog_on_the_marked_run(
    window, sample_png, monkeypatch
):
    calls = []

    class Recorder:
        def __init__(self, palette, marked, *args, **kwargs):
            calls.append(tuple(marked))

        def exec_(self):
            return QDialog.Rejected

    monkeypatch.setattr("daubed.ui.main_window.RecolourEntriesDialog", Recorder)
    window.load_path(sample_png)
    strip = window.palette_panel.strip
    strip.set_selected(1)
    strip._extend_marked_run(3)
    marked = strip.marked_indices
    assert len(marked) == 3
    before = tuple(window.document.history.undo_items())
    window.palette_panel.recolour_button.click()
    assert calls == [tuple(marked)]
    assert tuple(window.document.history.undo_items()) == before


def test_recolour_button_has_its_own_row_and_fits(window, sample_png, qapp):
    apply_theme(qapp)
    window.load_path(sample_png)
    window.show()
    qapp.processEvents()
    panel = window.palette_panel
    button = panel.recolour_button
    assert button.isVisible()
    assert button.geometry().width() >= button.sizeHint().width()
    assert button.geometry().top() > panel.load_button.geometry().bottom()
    assert button.geometry().right() < panel.width()
    assert window.minimumSizeHint().width() <= window.width()
    assert window.minimumSizeHint().height() <= window.height()
