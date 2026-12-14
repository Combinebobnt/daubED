"""The Reference panel in the window: open, pick, remember, never edit."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QPoint, QSettings, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QFileDialog, QMessageBox

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.reference import ReferencePlacement
from daubed.io import png_doc
from daubed.ui.main_window import MainWindow
from daubed.ui.settings import WindowSettings
from tests.qt_teardown import dispose

#: Reference colours, left half and right half.
NEAR_BLUE = (25, 22, 190)
EXACT_GREEN = (20, 200, 20)


@pytest.fixture
def settings(tmp_path):
    return WindowSettings(QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat))


def _indexed_png(path):
    """Transparent index at 5, not 0, so a pick landing on it cannot pass by
    accident of a zeroed fixture."""
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0] = (200, 20, 20, 255)
    entries[1] = (20, 20, 200, 255)
    entries[2] = (*EXACT_GREEN, 255)
    entries[5] = (25, 22, 190, 0)
    pixels = np.full((8, 8), 5, dtype=np.uint8)
    pixels[:, 4:] = 0
    doc = Document(Size(8, 8), PixelKind.INDEX8, [Layer(pixels, "Sprite")],
                   palette=Palette(entries=entries, trns_length=6))
    png_doc.save(doc, path)
    return path


def _truecolour_png(path, size=8):
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    pixels[...] = (90, 90, 90, 255)
    doc = Document(Size(size, size), PixelKind.RGBA8, [Layer(pixels, "Paint")])
    png_doc.save(doc, path)
    return path


def _reference_png(path):
    """Left half near-blue, right half exactly palette entry 2's green, plus
    one transparent pixel at the top left."""
    pixels = np.zeros((10, 20, 4), dtype=np.uint8)
    pixels[:, :10] = (*NEAR_BLUE, 255)
    pixels[:, 10:] = (*EXACT_GREEN, 255)
    pixels[0, 0] = (1, 2, 3, 0)
    png_doc.save(Document(Size(20, 10), PixelKind.RGBA8, [Layer(pixels, "Ref")]), path)
    return path


@pytest.mark.parametrize("stored", [
    {"opacity": 101}, {"opacity": "50"}, {"placement": "sideways"}, {"size": 3},
    {"offset_x": 70000}, {"paths": [7, None, ""]}, {"shown": "/not/listed.png"},
    {"paths": "a string"},
])
def test_a_damaged_stored_value_reads_as_its_default(settings, stored):
    import json

    from daubed.ui.settings import KEY_REFERENCE, default_reference

    settings._settings.setValue(KEY_REFERENCE, json.dumps(stored))
    assert settings.reference == default_reference()


def test_a_listed_file_appears_once_and_only_if_it_exists(settings, tmp_path):
    import json

    from daubed.ui.settings import KEY_REFERENCE

    real = _reference_png(tmp_path / "real.png")
    settings._settings.setValue(KEY_REFERENCE, json.dumps(
        {"paths": [str(real), str(tmp_path / "gone.png"), str(real)], "shown": str(real)}))
    assert settings.reference["paths"] == [str(real)]
    assert settings.reference["shown"] == str(real)


@pytest.fixture
def win(qapp, settings, prompt):
    window = MainWindow(settings=settings)
    yield window
    dispose(qapp, window)


def _open_reference(window, monkeypatch, path):
    monkeypatch.setattr(
        QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([str(path)], ""))
    )
    window._actions["view-open-reference"].trigger()


def _click_reference(dock, x, y, button=Qt.LeftButton):
    view = dock.view
    view.resize(200, 100)
    point = view.widget_point(x + 0.5, y + 0.5)
    QTest.mouseClick(view, button, Qt.NoModifier, QPoint(int(point.x()), int(point.y())))


def test_open_adds_and_shows_the_file_without_touching_the_document(
    win, monkeypatch, tmp_path
):
    win.load_path(_indexed_png(tmp_path / "sprite.png"))
    ref = _reference_png(tmp_path / "ref.png")
    _open_reference(win, monkeypatch, ref)

    dock = win.reference_dock
    assert not dock.isHidden()
    assert dock.paths == [str(ref.resolve())]
    assert dock.shown_path == str(ref.resolve())
    assert dock.pixels.shape == (10, 20, 4)
    assert win.document.history.can_undo is False
    assert len(win.document.layers) == 1


def test_a_pick_on_an_indexed_document_lands_on_the_nearest_entry_and_says_so(
    win, monkeypatch, tmp_path
):
    win.load_path(_indexed_png(tmp_path / "sprite.png"))
    _open_reference(win, monkeypatch, _reference_png(tmp_path / "ref.png"))
    dock = win.reference_dock

    _click_reference(dock, 3, 5)
    assert win.palette_panel.strip.selected_index == 1
    assert win.status_message == "Picked index 1 from the reference (nearest to #1916be)."

    _click_reference(dock, 15, 5, Qt.RightButton)
    assert win.palette_panel.strip.secondary_index == 2
    assert win.status_message == "Picked index 2 from the reference."


def test_a_pick_on_a_truecolour_document_sets_the_colours_panel(
    win, monkeypatch, tmp_path
):
    win.load_path(_truecolour_png(tmp_path / "paint.png"))
    _open_reference(win, monkeypatch, _reference_png(tmp_path / "ref.png"))
    _click_reference(win.reference_dock, 3, 5)
    assert win.colours_panel.primary_color == (*NEAR_BLUE, 255)


def test_a_transparent_reference_pixel_picks_nothing(win, monkeypatch, tmp_path):
    win.load_path(_indexed_png(tmp_path / "sprite.png"))
    _open_reference(win, monkeypatch, _reference_png(tmp_path / "ref.png"))
    before = win.palette_panel.strip.selected_index
    _click_reference(win.reference_dock, 0, 0)
    assert win.palette_panel.strip.selected_index == before
    assert win.status_message == "Nothing picked: that reference pixel is transparent."


def test_the_list_and_canvas_settings_survive_a_new_window(
    qapp, settings, prompt, monkeypatch, tmp_path
):
    first_ref = _reference_png(tmp_path / "a.png")
    second_ref = _truecolour_png(tmp_path / "b.png", size=4)
    first = MainWindow(settings=settings)
    try:
        _open_reference(first, monkeypatch, first_ref)
        _open_reference(first, monkeypatch, second_ref)
        dock = first.reference_dock
        dock.placement_combo.setCurrentIndex(1)
        dock.opacity_slider.setValue(30)
        dock.offset_x.setValue(-3)
    finally:
        dispose(qapp, first)
    second = MainWindow(settings=settings)
    try:
        dock = second.reference_dock
        assert dock.paths == [str(first_ref.resolve()), str(second_ref.resolve())]
        assert dock.shown_path == str(second_ref.resolve())
        assert dock.pixels.shape == (4, 4, 4)
        assert dock.placement is ReferencePlacement.UNDER
        assert dock.opacity_slider.value() == 30
        assert dock.offset_x.value() == -3
        # The panel opens hidden here, so the canvas waits for it to show.
        assert second.canvas.reference is None
        second.show()
        qapp.processEvents()
        dock.toggleViewAction().trigger()
        assert second.canvas.reference is not None
        assert second.canvas.reference.opacity == pytest.approx(0.3)
    finally:
        dispose(qapp, second)


def test_a_missing_file_is_dropped_at_restore(qapp, settings, prompt, monkeypatch, tmp_path):
    kept = _reference_png(tmp_path / "kept.png")
    gone = _reference_png(tmp_path / "gone.png")
    first = MainWindow(settings=settings)
    try:
        _open_reference(first, monkeypatch, kept)
        _open_reference(first, monkeypatch, gone)
    finally:
        dispose(qapp, first)
    gone.unlink()
    second = MainWindow(settings=settings)
    try:
        assert second.reference_dock.paths == [str(kept.resolve())]
        assert second.reference_dock.shown_path is None
        # The combo names nothing rather than a file the view is not showing.
        assert second.reference_dock.combo.currentIndex() == -1
    finally:
        dispose(qapp, second)


def test_a_listed_file_that_fails_at_restore_is_dropped_with_no_box(
    qapp, settings, prompt, monkeypatch, tmp_path
):
    good = _reference_png(tmp_path / "good.png")
    bad = _reference_png(tmp_path / "bad.png")
    first = MainWindow(settings=settings)
    try:
        _open_reference(first, monkeypatch, good)
        _open_reference(first, monkeypatch, bad)
    finally:
        dispose(qapp, first)
    bad.write_bytes(b"no longer a png")
    boxes = []
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda *args: boxes.append(args)))
    second = MainWindow(settings=settings)
    try:
        assert boxes == []
        assert second.reference_dock.paths == [str(good.resolve())]
        assert second.reference_dock.shown_path is None
    finally:
        dispose(qapp, second)


def test_closing_the_panel_takes_the_reference_off_the_canvas_and_reopening_restores_it(
    qapp, win, monkeypatch, tmp_path
):
    win.show()
    qapp.processEvents()
    win.load_path(_indexed_png(tmp_path / "sprite.png"))
    _open_reference(win, monkeypatch, _reference_png(tmp_path / "ref.png"))
    dock = win.reference_dock
    dock.placement_combo.setCurrentIndex(1)
    assert win.canvas.reference is not None
    dock.toggleViewAction().trigger()
    assert win.canvas.reference is None
    assert dock.placement is ReferencePlacement.UNDER
    dock.toggleViewAction().trigger()
    assert win.canvas.reference.placement is ReferencePlacement.UNDER


def test_the_canvas_holds_the_buffer_its_image_reads(win, monkeypatch, tmp_path):
    """A QImage over a memoryview keeps no reference: if the canvas did not
    hold the array, loading the next reference would free what it paints."""
    _open_reference(win, monkeypatch, _reference_png(tmp_path / "a.png"))
    win.reference_dock.placement_combo.setCurrentIndex(1)
    shown = win.canvas.reference
    assert isinstance(shown.buffer, np.ndarray)
    assert int(shown.image.constBits()) == shown.buffer.ctypes.data
    _open_reference(win, monkeypatch, _truecolour_png(tmp_path / "b.png", size=4))
    assert shown.buffer.shape == (10, 20, 4)


def test_a_failed_combo_choice_keeps_the_shown_reference(win, monkeypatch, tmp_path):
    a = _reference_png(tmp_path / "a.png")
    b = _truecolour_png(tmp_path / "b.png", size=4)
    _open_reference(win, monkeypatch, a)
    _open_reference(win, monkeypatch, b)
    a.write_bytes(b"broken now")
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *args: None))
    dock = win.reference_dock
    dock._on_combo_activated(0)
    assert dock.paths == [str(b.resolve())]
    assert dock.shown_path == str(b.resolve())
    assert dock.combo.currentText() == "b.png"


def test_dropping_an_image_on_the_panel_adds_it(win, tmp_path):
    from PyQt5.QtCore import QMimeData, QPointF, QUrl
    from PyQt5.QtGui import QDropEvent

    ref = _reference_png(tmp_path / "dropped.png")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(ref))])
    event = QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    win.reference_dock.dropEvent(event)
    assert win.reference_dock.shown_path == str(ref.resolve())


def test_a_file_that_fails_to_load_is_reported_and_not_added(win, monkeypatch, tmp_path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not a png at all")
    shown = []
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda _parent, title, text: shown.append(title)))
    _open_reference(win, monkeypatch, bad)
    assert shown == ["Could not open file"]
    assert win.reference_dock.paths == []


def test_remove_drops_the_shown_entry_and_shows_the_next(win, monkeypatch, tmp_path):
    a = _reference_png(tmp_path / "a.png")
    b = _truecolour_png(tmp_path / "b.png", size=4)
    _open_reference(win, monkeypatch, a)
    _open_reference(win, monkeypatch, b)
    win.reference_dock.remove_shown()
    assert win.reference_dock.paths == [str(a.resolve())]
    assert win.reference_dock.shown_path == str(a.resolve())


def test_the_canvas_setting_reaches_the_canvas_and_off_clears_it(win, monkeypatch, tmp_path):
    win.load_path(_indexed_png(tmp_path / "sprite.png"))
    _open_reference(win, monkeypatch, _reference_png(tmp_path / "ref.png"))
    dock = win.reference_dock
    assert win.canvas.reference is None
    dock.placement_combo.setCurrentIndex(2)
    assert win.canvas.reference.placement is ReferencePlacement.OVER
    dock.placement_combo.setCurrentIndex(0)
    assert win.canvas.reference is None


def test_saving_with_the_reference_showing_writes_the_same_bytes_and_stays_unmodified(
    win, monkeypatch, tmp_path
):
    source = _indexed_png(tmp_path / "sprite.png")
    win.load_path(source)
    plain = tmp_path / "plain.png"
    assert win._write_to(plain)
    _open_reference(win, monkeypatch, _reference_png(tmp_path / "ref.png"))
    win.reference_dock.placement_combo.setCurrentIndex(1)
    _click_reference(win.reference_dock, 15, 5)
    assert win.document.history.is_clean and not win.document.history.can_undo
    # Through the window's own save path, with the reference on the canvas.
    with_ref = tmp_path / "with_ref.png"
    assert win._write_to(with_ref)
    assert with_ref.read_bytes() == plain.read_bytes()
