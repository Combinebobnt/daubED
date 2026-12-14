"""The dock exposes the existing palette action without a second save path."""

import numpy as np
import pytest
from PyQt5.QtCore import Qt

from daubed.core.document import Document, PixelKind
from daubed.core.geometry import Size
from daubed.core.layer import Layer
from daubed.core.palette import Palette
from daubed.io import png_doc


@pytest.fixture
def sample_png(tmp_path):
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    document = Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.arange(48, dtype=np.uint8).reshape(6, 8) % 3, name="Base")
        ],
        palette=Palette(entries=entries, trns_length=3),
    )
    path = tmp_path / "sample.png"
    png_doc.save(document, path)
    return path


def test_load_button_shares_the_palette_action_and_short_label(window, sample_png):
    button = window.palette_panel.load_button
    action = window._actions["palette-load"]
    assert button.defaultAction() is action
    assert button.text() == "Load..."
    assert button.toolButtonStyle() == Qt.ToolButtonTextOnly
    assert not button.isEnabled()

    window.load_path(sample_png)
    assert button.isEnabled() and action.isEnabled()
    assert button.text() == "Load..."
    action.setEnabled(False)
    assert not button.isEnabled()
    action.setEnabled(True)
    assert button.isEnabled()

    window.convert_to_truecolour()
    assert not button.isEnabled() and not action.isEnabled()
    assert window.colour_dock.stack.currentWidget() is window.colours_panel


def test_load_button_opens_the_existing_palette_file_chooser(
    window, sample_png, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        "daubed.ui.main_window.QFileDialog.getOpenFileName",
        lambda *args, **kwargs: (calls.append((args, kwargs)) or ("", "")),
    )
    window.load_path(sample_png)
    before = tuple(window.document.history.undo_items())
    window.palette_panel.load_button.click()
    assert len(calls) == 1
    assert "palette" in calls[0][0][1].lower()
    assert tuple(window.document.history.undo_items()) == before


def test_load_button_fits_the_palette_row(window, sample_png, qapp):
    window.load_path(sample_png)
    window.show()
    qapp.processEvents()
    panel = window.palette_panel
    buttons = (panel.swap_button, panel.sort_button, panel.load_button)
    assert all(button.isVisible() for button in buttons)
    for left, right in zip(buttons, buttons[1:]):
        assert left.geometry().right() < right.geometry().left()
    assert panel.load_button.geometry().right() < panel.width()
    assert window.minimumSizeHint().width() <= window.width()
    assert window.minimumSizeHint().height() <= window.height()
