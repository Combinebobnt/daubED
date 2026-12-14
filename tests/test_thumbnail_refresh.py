"""Operation-completion thumbnails, observed before a document switch."""

import numpy as np
import pytest
from PyQt5.QtTest import QTest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette


@pytest.mark.parametrize("indexed", [False, True], ids=["rgba", "indexed"])
@pytest.mark.parametrize("thumbnail_kind", ["layer", "document"])
def test_operation_thumbnails_refresh_before_switch_and_track_history(
    window, indexed, thumbnail_kind
):
    original = (40, 80, 120, 255)
    inverted = (215, 175, 135, 255)
    if indexed:
        pixels = np.zeros((12, 16), np.uint8)
        palette = Palette(np.array([original, (0, 0, 0, 0)], np.uint8), trns_length=2)
    else:
        pixels = np.empty((12, 16, 4), np.uint8)
        pixels[:] = original
        palette = None
    document = Document(
        size=Size(16, 12),
        kind=PixelKind.INDEX8 if indexed else PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
    )
    window._adopt_document(document, None)
    window.show()
    entry = window._docset.active

    def assert_thumbnails(expected):
        # Run the actual deferred timers, not a forced render that masks a missed refresh.
        QTest.qWait(200)
        panel = window.layers_panel
        strip = window.document_strip._content
        assert not panel.has_pending_thumbnails
        assert not strip._render_timer.isActive()
        box = panel.thumbnail_box
        layer = panel.list.item(0).icon().pixmap(box, box).toImage()
        image = strip._cache[entry.uid][1]
        thumbnail = layer if thumbnail_kind == "layer" else image
        centre = thumbnail.pixelColor(thumbnail.width() // 2, thumbnail.height() // 2)
        assert centre.getRgb() == expected

    assert_thumbnails(original)
    assert window._apply_operation("invert", {})
    assert_thumbnails(inverted)
    window.undo()
    assert_thumbnails(original)
    window.redo()
    assert_thumbnails(inverted)

    window.new_file(Size(16, 12))
    assert window._docset.active is not entry
    window.activate_document(0)
    assert window.document is document
    assert_thumbnails(inverted)
