"""Edit ▸ Paste from History, through the window.

The holder's own rules (order, eviction, dedupe, read-only entries) are
`test_clipboard.py`'s. This file checks the window wires them through: the
key, the menu, pasting an entry, Clear, and how the history meets the system
clipboard. The fixture's transparent index is 5, not 0, and index 6 repeats
index 1's colour, so a paste that went through colour anywhere would show.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtGui import QColor, QImage
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMessageBox

from daubed.core.clipboard import PixelBlock
from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ui import main_window

SIZE = Size(8, 6)
A = Rect(0, 0, 3, 2)
B = Rect(3, 0, 3, 2)
C = Rect(1, 3, 3, 2)


def _palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(8, dtype=np.uint8) * 30
    entries[:, 3] = 255
    entries[5] = (0, 0, 0, 0)
    entries[6] = entries[1]
    return Palette(entries=entries, trns_length=8)


def _document(palette: Palette | None = None) -> Document:
    pixels = (np.arange(48).reshape(6, 8) % 7).astype(np.uint8)
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Base")],
        palette=palette if palette is not None else _palette(),
    )


@pytest.fixture(autouse=True)
def _clean_system_clipboard(qapp):
    qapp.clipboard().clear()
    yield
    qapp.clipboard().clear()


@pytest.fixture(autouse=True)
def _no_message_box(monkeypatch):
    """An unanswered box aborts the offscreen process; a test that expects
    the truecolour offer patches `question` itself."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("an unexpected message box was shown")

    for name in ("question", "warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(refuse))


@pytest.fixture
def sprite_png(tmp_path):
    path = tmp_path / "SPRITE.png"
    png_doc.save(_document(), path)
    return path


def _select(window, rect: Rect) -> None:
    commands.set_selection(window.document, Selection.from_rect(rect), description="Select")
    window._after_selection_change()


def _copy(window, rect: Rect) -> np.ndarray:
    _select(window, rect)
    assert window.copy() is True
    return window.document.active_layer.pixels[rect.slices()].copy()


def _serials(window) -> list[int]:
    return [entry.serial for entry in window._clipboard.entries]


def _copy_three(window):
    """Copy A, B and C, so the history reads C, B, A."""
    a = _copy(window, A)
    b = _copy(window, B)
    c = _copy(window, C)
    serial_a, serial_b, serial_c = _serials(window)[::-1]
    return (a, b, c), (serial_a, serial_b, serial_c)


def _rows(window):
    menu = window._clipboard_history_menu
    menu.aboutToShow.emit()
    return [action for action in menu.actions() if not action.isSeparator()][:-1]


def _foreign_image() -> QImage:
    image = QImage(4, 4, QImage.Format_RGB32)
    image.fill(QColor(30, 0, 0))  # entry 1's colour, so it pastes without an offer
    return image


def _system_clipboard_rgba(qapp) -> np.ndarray:
    image = qapp.clipboard().image().convertToFormat(QImage.Format_RGBA8888)
    return np.array(
        [
            [image.pixelColor(x, y).getRgb() for x in range(image.width())]
            for y in range(image.height())
        ],
        dtype=np.uint8,
    ).reshape(image.height(), image.width(), 4)


def _open_a_document_no_colour_survives_into(window) -> None:
    entries = _palette().entries.copy()
    entries[:, 1] = 7  # no colour of the source palette survives
    entries[5] = (0, 0, 0, 0)
    window._adopt_document(_document(Palette(entries=entries, trns_length=8)), None, append=True)


def test_ctrl_shift_v_pops_the_history_menu(window, sprite_png, monkeypatch):
    """Through Qt's own shortcut dispatch, the way a user reaches it."""
    window.load_path(sprite_png)
    _copy(window, A)
    popped = []
    monkeypatch.setattr(
        window._clipboard_history_menu, "popup", lambda point, *a: popped.append(point)
    )
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_V, Qt.ControlModifier | Qt.ShiftModifier)

    assert len(popped) == 1
    canvas = window.canvas
    assert canvas.rect().contains(canvas.mapFromGlobal(popped[0]))


def test_the_key_is_the_registry_row_and_the_menu_row_shows_it(window):
    row = window._actions["edit-paste-from-history"]
    assert row is window._clipboard_history_menu.menuAction()
    assert row.shortcut().toString() == "Ctrl+Shift+V"
    assert row.text() == "Paste from &History..."


def test_pasting_an_entry_floats_its_exact_indices_and_promotes_it(window, sprite_png):
    window.load_path(sprite_png)
    (a, _b, _c), (serial_a, serial_b, serial_c) = _copy_three(window)
    original = window.document.active_layer.pixels.copy()
    depth = len(window.document.history.undo_items())

    assert window.paste_history_entry(serial_a) is True

    block = window.canvas.floating_block
    assert block is not None
    assert block.kind is PixelKind.INDEX8
    np.testing.assert_array_equal(block.pixels, a)
    assert _serials(window) == [serial_a, serial_c, serial_b]

    window.canvas.commit_tool()
    assert len(window.document.history.undo_items()) == depth + 1
    window.undo()
    np.testing.assert_array_equal(window.document.active_layer.pixels, original)
    assert _serials(window) == [serial_a, serial_c, serial_b], (
        "taking back the paste must not reorder the history"
    )


def test_after_pasting_an_entry_plain_paste_pastes_it_too(window, sprite_png, qapp):
    """Another program copied after C, so the token is gone. Pasting entry A
    offers it again, which is what makes A the copy Ctrl+V reads and what
    other programs see.

    Revert: drop the `_offer_to_system_clipboard` call from
    `paste_history_entry`. The foreign image stays on the system clipboard
    without our token, so plain Paste takes the 4 x 4 image instead of A.
    """
    window.load_path(sprite_png)
    (a, _b, _c), (serial_a, _serial_b, _serial_c) = _copy_three(window)
    qapp.clipboard().setImage(_foreign_image())

    assert window.paste_history_entry(serial_a) is True
    window.canvas.cancel_stroke()

    assert window.paste() is True
    block = window.canvas.floating_block
    assert block is not None
    assert block.size == Size(3, 2), "plain Paste took the other program's image"
    np.testing.assert_array_equal(block.pixels, a)
    assert main_window.system_clipboard_token() == window._clipboard_token
    np.testing.assert_array_equal(
        _system_clipboard_rgba(qapp),
        _palette().lut_straight[a],
        err_msg="the system clipboard carries some other entry than the one pasted",
    )


def test_an_entry_pastes_exactly_into_another_document_with_the_same_palette(
    window, sprite_png
):
    window.load_path(sprite_png)
    (a, _b, _c), (serial_a, _sb, _sc) = _copy_three(window)
    window._adopt_document(_document(), None, append=True)

    assert window.paste_history_entry(serial_a) is True

    np.testing.assert_array_equal(window.canvas.floating_block.pixels, a)


def test_an_indexed_entry_converts_for_a_truecolour_document(window, sprite_png):
    window.load_path(sprite_png)
    (a, _b, _c), (serial_a, _sb, _sc) = _copy_three(window)
    truecolour = Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8), name="Base")],
    )
    window._adopt_document(truecolour, None, append=True)

    assert window.paste_history_entry(serial_a) is True

    block = window.canvas.floating_block
    assert block.kind is PixelKind.RGBA8
    np.testing.assert_array_equal(block.pixels, _palette().lut_straight[a])


@pytest.mark.parametrize("history", [False, True], ids=["native", "history"])
@pytest.mark.parametrize("truecolour", [False, True], ids=["indexed", "adapted"])
@pytest.mark.parametrize("selected", [False, True], ids=["no-selection", "selected"])
@pytest.mark.parametrize(
    ("origin", "overlaps"),
    [
        (Point(0, 0), True),
        (Point(3, 2), True),
        (Point(-1, -1), True),
        (Point(7, 5), True),
        (Point(-3, 1), False),
        (Point(2, -2), False),
        (Point(8, 1), False),
        (Point(1, 6), False),
        (Point(90, 80), False),
    ],
)
def test_native_paste_origin_uses_intersection_not_clamping(
    window, history, truecolour, selected, origin, overlaps
):
    """Revert: always choose the selection's origin in `_paste_block`."""
    window._adopt_document(_document(), None)
    if truecolour:
        window.new_file(SIZE)
    document = window.document
    fallback = Rect(4, 3, 2, 2)
    if selected:
        _select(window, fallback)
    selection = document.selection
    depth = len(document.history.undo_items())
    pixels = np.array([[1, 6, 5], [2, 3, 4]], dtype=np.uint8)
    entry = window._clipboard.put(
        PixelBlock(pixels=pixels, kind=PixelKind.INDEX8, palette=_palette(), origin=origin)
    )

    assert (window.paste_history_entry(entry.serial) if history else window.paste())

    block = window.canvas.floating_block
    expected = origin if overlaps else fallback.top_left if selected else Point(0, 0)
    assert block.origin == expected
    assert window._clipboard.block.origin == origin
    assert document.selection is selection
    assert len(document.history.undo_items()) == depth
    expected_pixels = _palette().lut_straight[pixels] if truecolour else pixels
    np.testing.assert_array_equal(block.pixels, expected_pixels)


@pytest.mark.parametrize("selected", [False, True])
def test_external_paste_origin_is_not_a_native_zero_origin(window, qapp, selected):
    """Revert: treat an external image's fabricated (0, 0) as copied coordinates."""
    window._adopt_document(_document(), None)
    _copy(window, C)  # A stale native entry must not change the external rule.
    window.deselect()
    if selected:
        _select(window, B)
    qapp.clipboard().setImage(_foreign_image())

    assert window.paste()

    assert window.canvas.floating_block.origin == (B.top_left if selected else Point(0, 0))
    assert window.canvas.floating_block.size == Size(4, 4)


@pytest.mark.parametrize("history", [False, True], ids=["native", "history"])
def test_a_copied_nonzero_origin_survives_deselect_and_paste(window, sprite_png, history):
    """Revert: discard the copied origin in the window's shared paste path."""
    window.load_path(sprite_png)
    copied = _copy(window, C)
    serial = window._clipboard.entries[0].serial
    window.deselect()
    before = window.document.active_layer.pixels.copy()
    depth = len(window.document.history.undo_items())

    assert (window.paste_history_entry(serial) if history else window.paste())

    assert window.canvas.floating_block.origin == C.top_left
    np.testing.assert_array_equal(window.canvas.floating_block.pixels, copied)
    window.canvas.cancel_stroke()
    assert window.document.selection is None
    assert len(window.document.history.undo_items()) == depth
    np.testing.assert_array_equal(window.document.active_layer.pixels, before)


def test_a_hard_edged_truecolour_copy_still_reaches_the_system_clipboard(window, qapp):
    """The held block's pixels are a read-only view, and a hard-edged
    truecolour block hands them to `block_to_image` unconverted."""
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[...] = (10, 20, 30, 255)
    pixels[0, 1] = (200, 100, 50, 128)
    truecolour = Document(
        size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="Base")]
    )
    window._adopt_document(truecolour, None, append=True)

    _copy(window, A)

    assert not window._clipboard.block.pixels.flags.writeable
    image = qapp.clipboard().image().convertToFormat(QImage.Format_RGBA8888)
    assert (image.width(), image.height()) == (3, 2)
    colour = image.pixelColor(1, 0)
    assert (colour.red(), colour.green(), colour.blue(), colour.alpha()) == (200, 100, 50, 128)
    assert main_window.system_clipboard_token() == window._clipboard_token


def test_declining_the_offer_pastes_nothing_and_only_promotes(
    window, sprite_png, monkeypatch
):
    window.load_path(sprite_png)
    (_a, _b, _c), (serial_a, serial_b, serial_c) = _copy_three(window)
    _open_a_document_no_colour_survives_into(window)
    asked = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: asked.append(a) or QMessageBox.No),
    )

    assert window.paste_history_entry(serial_a) is False

    assert len(asked) == 1
    assert window.canvas.floating_block is None
    assert window.document.palette is not None
    assert _serials(window) == [serial_a, serial_c, serial_b]


def test_a_declined_paste_from_history_leaves_another_programs_copy_alone(
    window, sprite_png, qapp, monkeypatch
):
    """Revert: offer the entry before `_paste_block` in `paste_history_entry`.
    Our copy of A replaces the other program's image although nothing pasted."""
    window.load_path(sprite_png)
    (_a, _b, _c), (serial_a, _serial_b, _serial_c) = _copy_three(window)
    _open_a_document_no_colour_survives_into(window)
    qapp.clipboard().setImage(_foreign_image())
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No)
    )

    assert window.paste_history_entry(serial_a) is False

    assert main_window.system_clipboard_token() is None
    image = qapp.clipboard().image()
    assert (image.width(), image.height()) == (4, 4)
    assert _serials(window)[0] == serial_a


def test_clear_empties_the_history_greys_it_and_clears_our_system_copy(
    window, sprite_png, qapp
):
    window.load_path(sprite_png)
    _copy_three(window)
    assert main_window.system_clipboard_has_image()

    window._actions["edit-clear-clipboard-history"].trigger()

    assert window._clipboard.is_empty
    assert window._actions["edit-paste-from-history"].isEnabled() is False
    assert window._actions["edit-clear-clipboard-history"].isEnabled() is False
    assert not main_window.system_clipboard_has_image(), (
        "Paste after Clear must not read our own RGBA copy back"
    )
    assert window._clipboard_token is None


def test_clear_leaves_another_programs_image_alone(window, sprite_png, qapp):
    window.load_path(sprite_png)
    _copy_three(window)
    qapp.clipboard().setImage(_foreign_image())

    window.clear_clipboard_history()

    assert window._clipboard.is_empty
    assert main_window.system_clipboard_has_image()


def test_clear_clears_our_copy_even_when_its_token_did_not_read_back(
    window, sprite_png, monkeypatch
):
    """A platform that drops the token MIME type. Revert: clear only on a
    matching token in `clear_clipboard_history`. Our RGBA copy stays, and a
    plain Paste would read it back through colour matching."""
    monkeypatch.setattr(main_window, "system_clipboard_token", lambda: None)
    window.load_path(sprite_png)
    _copy_three(window)
    assert window._clipboard_token is None
    assert main_window.system_clipboard_has_image()

    window.clear_clipboard_history()

    assert window._clipboard.is_empty
    assert not main_window.system_clipboard_has_image()


def test_clear_without_a_token_leaves_another_programs_image_alone(
    window, sprite_png, qapp, monkeypatch
):
    monkeypatch.setattr(main_window, "system_clipboard_token", lambda: None)
    window.load_path(sprite_png)
    _copy_three(window)
    qapp.clipboard().setImage(_foreign_image())

    window.clear_clipboard_history()

    assert window._clipboard.is_empty
    image = qapp.clipboard().image()
    assert (image.width(), image.height()) == (4, 4)


def test_another_programs_image_never_joins_the_history(window, sprite_png, qapp):
    window.load_path(sprite_png)
    _copy(window, A)
    before = _serials(window)
    qapp.clipboard().setImage(_foreign_image())

    assert window.paste() is True

    assert _serials(window) == before


def test_the_submenu_is_greyed_with_no_history(window, sprite_png):
    window.load_path(sprite_png)

    assert window._actions["edit-paste-from-history"].isEnabled() is False
    assert window._actions["edit-clear-clipboard-history"].isEnabled() is False
    assert _rows(window) == []


def test_rows_are_greyed_with_no_document_but_clear_still_works(window, sprite_png):
    window.load_path(sprite_png)
    _copy(window, A)
    window.close_file()
    assert window.document is None

    rows = _rows(window)

    assert len(rows) == 1
    assert rows[0].isEnabled() is False
    assert window._actions["edit-paste-from-history"].isEnabled() is True
    assert window._actions["edit-clear-clipboard-history"].isEnabled() is True


def test_cutting_content_already_held_erases_where_the_cut_is(window, sprite_png):
    """Copy A, repaint A's spot, then Cut an identical tile at D. The history
    keeps A's entry, but the erase belongs at D.

    Revert: keep the held block's origin in `Clipboard.put` and erase with the
    holder's newest block in `cut`. The repaint at A is erased and D stays."""
    window.load_path(sprite_png)
    tile = _copy(window, A)
    d = Rect(3, 4, 3, 2)
    layer = window.document.active_layer
    np.testing.assert_array_equal(layer.pixels[d.slices()], tile)  # the fixture repeats A here
    layer.pixels[A.slices()] = 7
    layer.touch()
    before = layer.pixels.copy()
    _select(window, d)

    assert window.cut() is True

    expected = before.copy()
    expected[d.slices()] = 5  # the transparent index
    np.testing.assert_array_equal(layer.pixels, expected)
    assert len(window._clipboard.entries) == 1
    assert window._clipboard.block.origin == d.top_left


def test_rows_read_newest_first_with_mnemonic_verb_size_kind_and_source(
    window, sprite_png
):
    window.load_path(sprite_png)
    _copy(window, A)
    _select(window, B)
    assert window.cut() is True

    rows = _rows(window)

    assert [row.text() for row in rows] == [
        "&1  Cut  3 x 2, indexed, SPRITE.png",
        "&2  Copy  3 x 2, indexed, SPRITE.png",
    ]
    assert window._clipboard.entries[0].verb == "Cut"
    assert window._clipboard.entries[0].source == "SPRITE.png"
    assert rows[0].statusTip() == (
        "Paste this cut (3 x 2, indexed, SPRITE.png) and make it the current copy."
    )


def test_the_newest_row_is_ticked_only_while_plain_paste_would_read_it(
    window, sprite_png, qapp
):
    window.load_path(sprite_png)
    _copy(window, A)
    _copy(window, B)

    assert [row.isChecked() for row in _rows(window)] == [True, False]

    qapp.clipboard().setImage(_foreign_image())
    assert [row.isChecked() for row in _rows(window)] == [False, False]


def test_choosing_a_row_pastes_its_entry(window, sprite_png):
    window.load_path(sprite_png)
    (a, _b, _c), (serial_a, _sb, _sc) = _copy_three(window)

    _rows(window)[2].trigger()

    np.testing.assert_array_equal(window.canvas.floating_block.pixels, a)
    assert _serials(window)[0] == serial_a


def test_a_huge_copys_thumbnail_is_small_and_never_converts_full_size(qapp):
    """A 4000 x 4000 indexed copy: 16 MB of indices, 64 MB as RGBA.

    Revert: map the indices through the palette before striding in
    `thumbnail_rgba`. The peak jumps to the full-size RGBA array.
    """
    import tracemalloc

    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point

    pixels = np.zeros((4000, 4000), dtype=np.uint8)
    pixels[:, 2000:] = 1
    block = PixelBlock(pixels=pixels, kind=PixelKind.INDEX8, origin=Point(0, 0), palette=_palette())

    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        rgba = main_window.thumbnail_rgba(block)
        icon = main_window.clip_thumbnail(block)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert max(rgba.shape[:2]) <= 48
    assert peak < 1024 * 1024, f"peak {peak} bytes: something converted full size"
    size = icon.availableSizes()[0]
    assert max(size.width(), size.height()) <= 48


def test_a_thumbnail_maps_indices_through_the_palette_and_honours_the_mask(qapp):
    from daubed.core.clipboard import PixelBlock
    from daubed.core.geometry import Point

    pixels = np.array([[1, 6], [5, 2]], dtype=np.uint8)
    mask = np.array([[True, False], [True, True]])
    block = PixelBlock(
        pixels=pixels, kind=PixelKind.INDEX8, origin=Point(0, 0), palette=_palette(), mask=mask
    )

    rgba = main_window.thumbnail_rgba(block)

    expected = _palette().lut_straight[pixels].copy()
    expected[0, 1] = 0
    np.testing.assert_array_equal(rgba, expected)


def test_rows_wear_a_thumbnail_cached_per_entry_and_pruned_on_clear(window, sprite_png):
    window.load_path(sprite_png)
    _copy(window, A)
    first = _rows(window)[0].icon()
    assert not first.isNull()

    _copy(window, B)
    rows = _rows(window)
    assert rows[1].icon().cacheKey() == first.cacheKey(), "rebuilt instead of cached"
    assert len(window._clip_thumbnails) == 2

    window.clear_clipboard_history()
    _rows(window)
    assert window._clip_thumbnails == {}


def test_a_source_name_with_an_ampersand_is_not_a_second_mnemonic(window, tmp_path):
    path = tmp_path / "R&D.png"
    png_doc.save(_document(), path)
    window.load_path(path)
    _copy(window, A)

    assert _rows(window)[0].text() == "&1  Copy  3 x 2, indexed, R&&D.png"


def test_the_popup_lands_at_the_canvas_centre_when_the_pointer_is_elsewhere(
    window, sprite_png, monkeypatch
):
    window.load_path(sprite_png)
    _copy(window, A)
    popped = []
    monkeypatch.setattr(
        window._clipboard_history_menu, "popup", lambda point, *a: popped.append(point)
    )
    monkeypatch.setattr(main_window.QCursor, "pos", staticmethod(lambda: QPoint(-5000, -5000)))

    window._pop_clipboard_history()

    canvas = window.canvas
    assert popped == [canvas.mapToGlobal(canvas.rect().center())]
