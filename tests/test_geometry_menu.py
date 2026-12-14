"""`MainWindow`'s Image menu geometry commands: Crop to Selection, Resize
Image, Canvas Size, the two flips and the three rotates.

A separate file from `test_main_window.py` rather than another section in
it, the same reasoning `test_operations_menu.py` gives for its own split:
that file is already very large, and this keeps the geometry wiring
reviewable on its own.

Dialog-driven commands are exercised the way `test_operations_menu.py`
exercises `OperationDialog`: `GeometryDialog.exec_`/`result_size`/
`anchor_value` are monkeypatched rather than driven through a real modal
event loop, which a headless run cannot do anyway.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog

from daubed.core import clipboard, geom_ops
from daubed.core.document import Document
from daubed.core.geom_ops import Anchor
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.resolution import Resolution, ResolutionUnit
from daubed.core.selection import Selection
from daubed.ui.geometry_dialog import GeometryDialog


def _indexed_document(
    *, size: Size = Size(8, 6), transparent_index: int | None = 0, fill: int = 1
) -> Document:
    """An indexed document with `size` pixels, all holding `fill`.

    `transparent_index=None` builds a palette with no transparent entry at
    all, which is control 8's refusal fixture. A non-zero, non-`None` value
    is control 8's own recorded trap: every *other* fixture in this file
    puts the transparent index at 0, which is exactly where `np.zeros` would
    accidentally pad correctly even if the fill value were never read.
    """
    n = 6
    entries = np.zeros((n, 4), dtype=np.uint8)
    entries[:, :3] = (np.arange(n) * 40).reshape(-1, 1)
    entries[:, 3] = 255
    if transparent_index is not None:
        entries[transparent_index, 3] = 0
    pixels = np.full((size.h, size.w), fill, dtype=np.uint8)
    return Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=Palette(entries=entries, trns_length=n),
    )


def _open(window, document: Document) -> None:
    window._document = document
    window._update_document_actions()


def _accept_with(monkeypatch, size: Size, anchor: Anchor = Anchor.CENTER) -> None:
    monkeypatch.setattr(GeometryDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(GeometryDialog, "result_size", lambda self: size)
    monkeypatch.setattr(GeometryDialog, "anchor_value", lambda self: anchor)


def test_document_setter_inserts_when_empty_then_writes_through_when_active(window):
    """`_open()` above depends on both halves of `MainWindow._document`'s
    setter: the first bare assignment, with nothing open yet, must start a
    fresh entry rather than raising, and a second assignment must replace
    that entry's document rather than opening a second one alongside it."""
    assert len(window._docset) == 0

    first = _indexed_document()
    window._document = first
    assert window.document is first
    assert len(window._docset) == 1

    second = _indexed_document()
    window._document = second
    assert window.document is second
    assert len(window._docset) == 1


# ----------------------------------------------------------------------
# Crop to Selection
# ----------------------------------------------------------------------


def test_crop_to_selection_reaches_cropped_and_apply_geometry(window):
    doc = _indexed_document()
    doc.selection = Selection.from_rect(Rect(1, 1, 3, 2))
    _open(window, doc)

    window.crop_to_selection()

    assert doc.size == Size(3, 2)
    assert doc.history.undo_description == "Crop to Selection"
    assert len(doc.history.undo_items()) == 1


def test_crop_to_selection_does_nothing_with_no_selection(window):
    doc = _indexed_document()
    _open(window, doc)
    window.crop_to_selection()
    assert doc.history.undo_items() == ()


def test_crop_to_selection_commits_the_tool_first(window):
    """A floating Move piece must land before the document changes shape
    under it. Spies on the real `commit_tool` rather than replacing it, so
    the rest of the command still runs against a genuinely committed tool."""
    doc = _indexed_document()
    doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))
    _open(window, doc)
    calls = []
    original = window.canvas.commit_tool

    def spy():
        calls.append("commit")
        original()

    window.canvas.commit_tool = spy
    window.crop_to_selection()
    assert calls == ["commit"]


def test_crop_to_the_full_rect_records_nothing(window):
    """Control 7 (no-op), driven through the menu action: `geom_ops.cropped`
    returns `None` for a rect already covering the whole document, and the
    handler must respect that rather than pushing an undo step for it."""
    doc = _indexed_document(size=Size(8, 6))
    doc.selection = Selection.from_rect(Rect(0, 0, 8, 6))
    _open(window, doc)

    window.crop_to_selection()

    assert doc.history.undo_items() == ()


# ----------------------------------------------------------------------
# Auto-Crop
# ----------------------------------------------------------------------


def _with_content(document: Document, rect: Rect, value: int = 1) -> Document:
    document.layers[0].pixels[rect.slices()] = value
    return document


def test_trim_to_content_cuts_to_the_opaque_box(window):
    doc = _with_content(
        _indexed_document(size=Size(8, 6), transparent_index=5, fill=5),
        Rect(2, 1, 3, 2),
    )
    _open(window, doc)

    window.trim_to_content()

    assert doc.size == Size(3, 2)
    assert doc.history.undo_description == "Auto-Crop"
    assert len(doc.history.undo_items()) == 1


def test_one_undo_after_trim_to_content_restores_canvas_pixels_and_offsets(window):
    """The trim keeps the sprite in place by moving its `grAb` origin with the
    crop, and one undo puts canvas, pixels and origin back together. Revert:
    drop the `offsets` line from `DocumentScalars.apply_to`."""
    from daubed.core.geometry import Point

    doc = _with_content(
        _indexed_document(size=Size(8, 6), transparent_index=5, fill=5),
        Rect(2, 1, 3, 2),
    )
    doc.offsets = Point(4, 7)
    pixels_before = np.array(doc.layers[0].pixels, copy=True)
    _open(window, doc)

    window.trim_to_content()
    assert doc.offsets == Point(2, 6)

    window.undo()

    assert doc.size == Size(8, 6)
    assert doc.offsets == Point(4, 7)
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels_before)
    assert doc.history.undo_items() == ()


def test_trim_to_content_records_nothing_when_the_content_is_already_tight(window):
    doc = _indexed_document(size=Size(8, 6), transparent_index=5, fill=1)
    _open(window, doc)

    window.trim_to_content()

    assert doc.history.undo_items() == ()
    assert doc.size == Size(8, 6)


def test_trim_to_content_refuses_an_entirely_transparent_image(window):
    """The refusal reaches the status bar rather than the enabled state:
    whether any pixel is opaque changes with every stroke, so gating on it
    would put a full-canvas scan on the stroke path."""
    doc = _indexed_document(size=Size(8, 6), transparent_index=5, fill=5)
    _open(window, doc)

    window.trim_to_content()

    assert doc.history.undo_items() == ()
    assert doc.size == Size(8, 6)
    assert window.status_message == geom_ops.NOTHING_TO_TRIM


def test_trim_to_content_commits_the_tool_first(window):
    """A floating Move piece is content, so trimming before it lands would
    measure the image without it and cut the piece off."""
    doc = _with_content(
        _indexed_document(size=Size(8, 6), transparent_index=5, fill=5),
        Rect(0, 0, 4, 4),
    )
    _open(window, doc)
    calls = []
    original = window.canvas.commit_tool

    def spy():
        calls.append("commit")
        original()

    window.canvas.commit_tool = spy
    window.trim_to_content()
    assert calls == ["commit"]


def test_trim_to_content_does_nothing_with_no_document(window):
    window.trim_to_content()
    assert window.document is None


def test_the_trim_action_is_enabled_by_a_document_alone(window):
    """Unlike Crop to Selection it needs no selection, and unlike Canvas
    Size its refusal is handler-time, so a document open is the whole
    predicate."""
    assert not window._actions["image-trim"].isEnabled()
    _open(window, _indexed_document(size=Size(8, 6), transparent_index=5, fill=1))
    assert window._actions["image-trim"].isEnabled()


# ----------------------------------------------------------------------
# Resize Image
# ----------------------------------------------------------------------


def test_resize_image_reaches_scaled_and_apply_geometry_with_invalidates(
    window, monkeypatch
):
    """The one handler that passes `invalidates=("resize",)`: a rescale
    changes pixel density, so a stale `pHYs` must not survive it."""
    from daubed.core.document import SourceInfo

    doc = _indexed_document(size=Size(8, 6))
    doc.source = SourceInfo(color_type=3, bit_depth=8, ancillary=(("pHYs", b"x"),))
    doc.resolution = Resolution(
        x=Fraction(2835), y=Fraction(2835), unit=ResolutionUnit.METRE
    )
    _accept_with(monkeypatch, Size(16, 12))
    _open(window, doc)

    window._resize_image_command()

    assert doc.size == Size(16, 12)
    assert doc.history.undo_description == "Resize Image"
    assert doc.source.ancillary == (), "invalidates=('resize',) must drop pHYs"
    # The typed view has to go with the chunk. Dropping only the chunk would
    # let the save path re-insert a pHYs claiming the pre-scale physical size,
    # which is the real user-visible bug rather than a bookkeeping one.
    assert doc.resolution is None

    doc.history.undo(doc)
    assert doc.resolution is not None, "undo must restore it alongside the chunk"
    assert doc.source.ancillary == (("pHYs", b"x"),)


def test_resize_image_cancelled_applies_nothing(window, monkeypatch):
    monkeypatch.setattr(GeometryDialog, "exec_", lambda self: QDialog.Rejected)
    doc = _indexed_document()
    _open(window, doc)
    window._resize_image_command()
    assert doc.history.undo_items() == ()


def test_resize_image_to_the_current_size_records_nothing(window, monkeypatch):
    """Control 7 (no-op), driven through the menu action / dialog rather than
    through `geom_ops.scaled` directly."""
    doc = _indexed_document(size=Size(8, 6))
    _accept_with(monkeypatch, doc.size)
    _open(window, doc)

    window._resize_image_command()

    assert doc.history.undo_items() == ()


def test_resize_image_commits_the_tool_first(window, monkeypatch):
    doc = _indexed_document()
    _accept_with(monkeypatch, Size(16, 12))
    _open(window, doc)
    calls = []
    original = window.canvas.commit_tool

    def spy():
        calls.append("commit")
        original()

    window.canvas.commit_tool = spy
    window._resize_image_command()
    assert calls == ["commit"]


# ----------------------------------------------------------------------
# Canvas Size
# ----------------------------------------------------------------------


def test_canvas_size_reaches_canvas_resized_and_apply_geometry(window, monkeypatch):
    doc = _indexed_document(size=Size(4, 4), transparent_index=0)
    _accept_with(monkeypatch, Size(8, 8), Anchor.TOP_LEFT)
    _open(window, doc)

    window._canvas_size_command()

    assert doc.size == Size(8, 8)
    assert doc.history.undo_description == "Canvas Size"


def test_canvas_size_never_passes_invalidates(window, monkeypatch):
    """Only Resize Image invalidates `pHYs`: a canvas resize changes extent,
    not density, so the physical-size claim stays true."""
    from daubed.core.document import SourceInfo

    doc = _indexed_document(size=Size(4, 4), transparent_index=0)
    doc.source = SourceInfo(color_type=3, bit_depth=8, ancillary=(("pHYs", b"x"),))
    doc.resolution = Resolution(
        x=Fraction(2835), y=Fraction(2835), unit=ResolutionUnit.METRE
    )
    _accept_with(monkeypatch, Size(8, 8), Anchor.TOP_LEFT)
    _open(window, doc)

    window._canvas_size_command()

    assert doc.source.ancillary == (("pHYs", b"x"),)
    assert doc.resolution is not None


def test_canvas_size_cancelled_applies_nothing(window, monkeypatch):
    monkeypatch.setattr(GeometryDialog, "exec_", lambda self: QDialog.Rejected)
    doc = _indexed_document()
    _open(window, doc)
    window._canvas_size_command()
    assert doc.history.undo_items() == ()


def test_canvas_size_at_the_current_size_records_nothing(window, monkeypatch):
    """Control 7 (no-op), driven through the menu action / dialog."""
    doc = _indexed_document(size=Size(8, 6))
    _accept_with(monkeypatch, doc.size)
    _open(window, doc)

    window._canvas_size_command()

    assert doc.history.undo_items() == ()


def test_canvas_size_expansion_refuses_through_clipboard_empty_values_message(
    window, monkeypatch
):
    """Control 8 (indexed padding), the refusal half: an indexed palette
    with no transparent index must refuse through `clipboard.empty_value`'s
    own message, not a second wording of it."""
    doc = _indexed_document(size=Size(4, 4), transparent_index=None)
    with pytest.raises(ValueError) as excinfo:
        clipboard.empty_value(doc)
    expected_message = str(excinfo.value)

    _accept_with(monkeypatch, Size(8, 8))
    _open(window, doc)

    window._canvas_size_command()

    assert doc.size == Size(4, 4), "the refusal must not have changed anything"
    assert doc.history.undo_items() == ()
    assert window.status_message == expected_message


def test_canvas_size_expansion_pads_with_the_non_zero_transparent_index(
    window, monkeypatch
):
    """Control 8 (indexed padding), the correctness half, and the suite's
    own recorded trap: every *other* fixture here puts the transparent
    index at 0, so an accidental `np.zeros` pad would pass silently. This
    fixture's transparent index is 5, so only reading the real fill value
    can pass this."""
    doc = _indexed_document(size=Size(4, 4), transparent_index=5, fill=2)
    _accept_with(monkeypatch, Size(8, 8), Anchor.TOP_LEFT)
    _open(window, doc)

    window._canvas_size_command()

    assert doc.size == Size(8, 8)
    padded = doc.layers[0].pixels
    # The original 4x4 content stays at the top-left under Anchor.TOP_LEFT;
    # everything past it is newly exposed canvas that had to be filled.
    assert np.all(padded[:4, :4] == 2)
    assert np.all(padded[4:, :] == 5)
    assert np.all(padded[:, 4:] == 5)


def test_canvas_size_commits_the_tool_first(window, monkeypatch):
    doc = _indexed_document(size=Size(4, 4), transparent_index=0)
    _accept_with(monkeypatch, Size(8, 8))
    _open(window, doc)
    calls = []
    original = window.canvas.commit_tool

    def spy():
        calls.append("commit")
        original()

    window.canvas.commit_tool = spy
    window._canvas_size_command()
    assert calls == ["commit"]


# ----------------------------------------------------------------------
# The Fill dropdown and the Resample filter
# ----------------------------------------------------------------------


def _rgba_document(
    *, size: Size = Size(4, 4), fill: tuple[int, int, int, int] = (10, 20, 30, 255)
) -> Document:
    pixels = np.empty((size.h, size.w, 4), dtype=np.uint8)
    pixels[:, :] = fill
    return Document(
        size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _accept_with_fill(monkeypatch, size: Size, anchor: Anchor, choice) -> None:
    _accept_with(monkeypatch, size, anchor)
    monkeypatch.setattr(GeometryDialog, "fill_choice", lambda self: choice)


def test_canvas_size_white_fill_pads_with_opaque_white(window, monkeypatch):
    from daubed.ui.geometry_dialog import FillChoice

    doc = _rgba_document(size=Size(4, 4))
    _accept_with_fill(monkeypatch, Size(8, 8), Anchor.TOP_LEFT, FillChoice.WHITE)
    _open(window, doc)

    window._canvas_size_command()

    padded = doc.layers[0].pixels
    assert np.all(padded[4:, :] == (255, 255, 255, 255))
    assert np.all(padded[:, 4:] == (255, 255, 255, 255))


def test_canvas_size_black_fill_pads_with_opaque_black(window, monkeypatch):
    from daubed.ui.geometry_dialog import FillChoice

    doc = _rgba_document(size=Size(4, 4))
    _accept_with_fill(monkeypatch, Size(8, 8), Anchor.TOP_LEFT, FillChoice.BLACK)
    _open(window, doc)

    window._canvas_size_command()

    padded = doc.layers[0].pixels
    assert np.all(padded[4:, :] == (0, 0, 0, 255))
    assert np.all(padded[:, 4:] == (0, 0, 0, 255))


def test_canvas_size_primary_fill_reads_the_colours_panel(window, monkeypatch):
    """The one choice that needs a value this dialog cannot resolve on its
    own - `_resolve_fill_choice` has to read the live Colours panel, not a
    value captured when the dialog was built."""
    from daubed.ui.geometry_dialog import FillChoice

    doc = _rgba_document(size=Size(4, 4))
    window.colours_panel.set_primary((1, 2, 3, 255))
    _accept_with_fill(monkeypatch, Size(8, 8), Anchor.TOP_LEFT, FillChoice.PRIMARY)
    _open(window, doc)

    window._canvas_size_command()

    padded = doc.layers[0].pixels
    assert np.all(padded[4:, :] == (1, 2, 3, 255))


def test_canvas_size_secondary_fill_reads_the_colours_panel(window, monkeypatch):
    from daubed.ui.geometry_dialog import FillChoice

    doc = _rgba_document(size=Size(4, 4))
    window.colours_panel.set_secondary((4, 5, 6, 255))
    _accept_with_fill(monkeypatch, Size(8, 8), Anchor.TOP_LEFT, FillChoice.SECONDARY)
    _open(window, doc)

    window._canvas_size_command()

    padded = doc.layers[0].pixels
    assert np.all(padded[4:, :] == (4, 5, 6, 255))


@pytest.mark.parametrize(
    "build_document, expected_kind",
    [(_indexed_document, PixelKind.INDEX8), (_rgba_document, PixelKind.RGBA8)],
    ids=["indexed", "truecolour"],
)
def test_canvas_size_passes_the_documents_kind_to_the_dialog(
    window, monkeypatch, build_document, expected_kind
):
    """**The mutation this guards against**: dropping `kind=document.kind`
    from `_canvas_size_command`'s dialog construction would make every fill
    choice pickable on an indexed document, with every fill test above still
    green, since each one monkeypatches `fill_choice` directly rather than
    going through the dialog's own kind-based enablement."""
    captured = {}
    original_init = GeometryDialog.__init__

    def spy_init(self, size, mode, parent=None, *, kind=None, **extra):
        captured["kind"] = kind
        original_init(self, size, mode, parent, kind=kind, **extra)

    monkeypatch.setattr(GeometryDialog, "__init__", spy_init)
    _accept_with(monkeypatch, Size(8, 8), Anchor.CENTER)
    _open(window, build_document(size=Size(4, 4)))

    window._canvas_size_command()

    assert captured["kind"] is expected_kind


@pytest.mark.parametrize(
    "build_document, expected_kind",
    [(_indexed_document, PixelKind.INDEX8), (_rgba_document, PixelKind.RGBA8)],
    ids=["indexed", "truecolour"],
)
def test_resize_image_passes_the_documents_kind_so_the_resample_row_shows(
    window, monkeypatch, build_document, expected_kind
):
    """Without `kind` the dialog hides its Resample row on either kind and
    `resample_filter()` still answers Nearest, so every resize test that
    patches the dialog's answers would stay green."""
    captured = {}
    original_init = GeometryDialog.__init__

    def spy_init(self, size, mode, parent=None, *, kind=None, **extra):
        captured["kind"] = kind
        captured["dialog"] = self
        original_init(self, size, mode, parent, kind=kind, **extra)

    monkeypatch.setattr(GeometryDialog, "__init__", spy_init)
    monkeypatch.setattr(GeometryDialog, "exec_", lambda self: QDialog.Rejected)
    _open(window, build_document(size=Size(4, 4)))

    window._resize_image_command()

    assert captured["kind"] is expected_kind
    assert captured["dialog"].resample_row.isHidden() is False


def test_canvas_size_transparent_fill_pads_truecolour_with_a_transparent_pixel(
    window, monkeypatch
):
    """The `FillChoice.TRANSPARENT` padded value on a truecolour document,
    through the dropdown: every other test of this fill choice only exercises
    the indexed refusal path, never a truecolour document that actually
    accepts it."""
    from daubed.ui.geometry_dialog import FillChoice

    doc = _rgba_document(size=Size(4, 4))
    _accept_with_fill(monkeypatch, Size(8, 8), Anchor.TOP_LEFT, FillChoice.TRANSPARENT)
    _open(window, doc)

    window._canvas_size_command()

    padded = doc.layers[0].pixels
    assert np.all(padded[4:, :] == (0, 0, 0, 0))
    assert np.all(padded[:, 4:] == (0, 0, 0, 0))


def test_canvas_size_transparent_fill_choice_still_uses_empty_value(window, monkeypatch):
    """The default choice must reach exactly the pre-existing path: an
    indexed document with no transparent index still refuses, precisely
    because `FillChoice.TRANSPARENT` resolves to `None`, not to some
    concrete colour that would silently bypass the refusal."""
    from daubed.ui.geometry_dialog import FillChoice

    doc = _indexed_document(size=Size(4, 4), transparent_index=None)
    _accept_with_fill(monkeypatch, Size(8, 8), Anchor.TOP_LEFT, FillChoice.TRANSPARENT)
    _open(window, doc)

    window._canvas_size_command()

    assert doc.size == Size(4, 4), "the refusal must still fire"
    assert doc.history.undo_items() == ()


def test_resize_image_bilinear_reaches_scaled_with_the_chosen_filter(window, monkeypatch):
    from daubed.core.transform import Resample

    doc = _rgba_document(size=Size(2, 1), fill=(0, 0, 0, 255))
    doc.layers[0].pixels[0, 1] = (255, 255, 255, 255)
    _accept_with(monkeypatch, Size(8, 1))
    monkeypatch.setattr(GeometryDialog, "resample_filter", lambda self: Resample.BILINEAR)
    _open(window, doc)

    window._resize_image_command()

    reds = doc.layers[0].pixels[0, :, 0]
    assert any(0 < int(value) < 255 for value in reds), reds.tolist()


def test_resize_image_bicubic_reaches_scaled_with_the_chosen_filter(window, monkeypatch):
    """The Bicubic half of the resize check: only Bilinear had a
    full menu-command-to-pixels test above, leaving Bicubic's own wiring
    through this exact command unexercised."""
    from daubed.core.transform import Resample

    doc = _rgba_document(size=Size(2, 1), fill=(0, 0, 0, 255))
    doc.layers[0].pixels[0, 1] = (255, 255, 255, 255)
    _accept_with(monkeypatch, Size(8, 1))
    monkeypatch.setattr(GeometryDialog, "resample_filter", lambda self: Resample.BICUBIC)
    _open(window, doc)

    window._resize_image_command()

    reds = doc.layers[0].pixels[0, :, 0]
    assert any(0 < int(value) < 255 for value in reds), reds.tolist()


# Control: `_resize_image_command` passing `Resample.NEAREST` instead of the
# dialog's choice left both cases a hard black/white step; red.
@pytest.mark.parametrize("mode", ["LANCZOS3", "SUPERSAMPLE"])
def test_resize_image_lanczos_and_supersampling_reach_scaled(window, monkeypatch, mode):
    """The two modes added after Bilinear and Bicubic, through the same
    command. Supersampling enlarging is bilinear, so both blend the seam."""
    from daubed.core.transform import Resample

    doc = _rgba_document(size=Size(2, 1), fill=(0, 0, 0, 255))
    doc.layers[0].pixels[0, 1] = (255, 255, 255, 255)
    _accept_with(monkeypatch, Size(8, 1))
    monkeypatch.setattr(
        GeometryDialog, "resample_filter", lambda self: getattr(Resample, mode)
    )
    _open(window, doc)

    window._resize_image_command()

    reds = doc.layers[0].pixels[0, :, 0]
    assert any(0 < int(value) < 255 for value in reds), reds.tolist()


def test_resize_image_defaults_to_nearest_on_an_indexed_document(window, monkeypatch):
    """The indexed case: the dialog's own default must still reach
    `geom_ops.scaled` as plain nearest-neighbour."""
    doc = _indexed_document(size=Size(8, 6))
    _accept_with(monkeypatch, Size(16, 12))
    _open(window, doc)

    window._resize_image_command()

    assert doc.size == Size(16, 12)


def test_an_indexed_resize_stays_indexed_nearest_neighbour_with_no_prompt(
    window, monkeypatch
):
    """An indexed resize lands nearest-neighbour by the dialog's own default,
    and nothing asks to convert to RGBA first. Reverts:
    have `GeometryDialog.resample_filter` answer Bilinear whatever the kind,
    or convert to truecolour ahead of `geom_ops.scaled`."""
    from PyQt5.QtWidgets import QMessageBox

    asked = []
    for name in ("question", "warning", "information", "critical"):
        monkeypatch.setattr(
            QMessageBox, name, staticmethod(lambda *args, _n=name: asked.append(_n))
        )
    doc = _indexed_document(size=Size(4, 3), transparent_index=5)
    doc.layers[0].pixels[:] = np.arange(12, dtype=np.uint8).reshape(3, 4) % 6
    pixels_before = np.array(doc.layers[0].pixels, copy=True)
    entries_before = np.array(doc.palette.entries, copy=True)
    _accept_with(monkeypatch, Size(8, 6))
    _open(window, doc)

    window._resize_image_command()

    assert asked == []
    assert doc.kind is PixelKind.INDEX8
    np.testing.assert_array_equal(doc.palette.entries, entries_before)
    expected = np.repeat(np.repeat(pixels_before, 2, axis=0), 2, axis=1)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def _sprite_document(kind: PixelKind) -> Document:
    """16x12, a diagonal band of 2 and a few 3s on transparent index 5 (not
    0); the truecolour twin goes through the same palette."""
    doc = _indexed_document(size=Size(16, 12), transparent_index=5)
    yy, xx = np.mgrid[:12, :16]
    pixels = np.where((xx - yy) % 6 < 2, 2, 5).astype(np.uint8)
    pixels[(xx + 2 * yy) % 9 == 0] = 3
    doc.layers[0].pixels[:] = pixels
    if kind is PixelKind.INDEX8:
        return doc
    return _rgba_document_from(doc.palette.entries[pixels])


def _rgba_document_from(pixels: np.ndarray) -> Document:
    h, w = pixels.shape[:2]
    return Document(
        size=Size(w, h),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.ascontiguousarray(pixels), name="L0")],
    )


# Control: restoring the transitional RotSprite refusal in `geom_ops.scaled`
# raised out of the command for both kinds; red.
@pytest.mark.parametrize("kind", [PixelKind.INDEX8, PixelKind.RGBA8], ids=["indexed", "truecolour"])
def test_resize_image_runs_rotsprite_on_either_kind(window, monkeypatch, kind):
    from daubed.core.transform import Resample

    doc = _sprite_document(kind)
    before = np.array(doc.layers[0].pixels, copy=True)
    nearest = geom_ops.scaled(doc, Size(24, 18)).layers[0].pixels
    _accept_with(monkeypatch, Size(24, 18))
    monkeypatch.setattr(GeometryDialog, "resample_filter", lambda self: Resample.ROTSPRITE)
    _open(window, doc)

    window._resize_image_command()

    assert doc.size == Size(24, 18) and doc.kind is kind
    assert doc.history.undo_description == "Resize Image"
    after = doc.layers[0].pixels
    assert not np.array_equal(after, nearest), "RotSprite ran, not Nearest"
    if kind is PixelKind.INDEX8:
        assert set(np.unique(after).tolist()) <= set(np.unique(before).tolist())
    else:
        assert {tuple(v) for v in after.reshape(-1, 4)} <= {
            tuple(v) for v in before.reshape(-1, 4)
        }


@pytest.mark.parametrize("kind", [PixelKind.INDEX8, PixelKind.RGBA8], ids=["indexed", "truecolour"])
def test_undo_after_a_rotsprite_resize_restores_size_and_pixels(window, monkeypatch, kind):
    """Guard: the `apply_geometry` path is unchanged."""
    from daubed.core.transform import Resample

    doc = _sprite_document(kind)
    before = np.array(doc.layers[0].pixels, copy=True)
    _accept_with(monkeypatch, Size(40, 30))
    monkeypatch.setattr(GeometryDialog, "resample_filter", lambda self: Resample.ROTSPRITE)
    _open(window, doc)
    window._resize_image_command()
    assert doc.size == Size(40, 30)

    doc.history.undo(doc)

    assert doc.size == Size(16, 12)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_the_tiling_ring_follows_resize_canvas_size_crop_and_their_undo(
    window, monkeypatch
):
    """The ring is three documents across at whatever size the document has
    now, after each geometry command and after undoing it. The extent outline
    widens the item by its fixed margin always, and a selection's outline by
    its own on top."""
    from PyQt5.QtCore import QRectF

    from daubed.ui.canvas_widget import EXTENT_OUTLINE_MARGIN as extent
    from daubed.ui.canvas_widget import SELECTION_OVERLAY_MARGIN as margin

    def ring(size: Size) -> QRectF:
        rect = QRectF(-size.w, -size.h, 3.0 * size.w, 3.0 * size.h)
        rect = rect.adjusted(-extent, -extent, extent, extent)
        if window.document.selection is not None:
            rect = rect.adjusted(-margin, -margin, margin, margin)
        return rect

    window.new_file(Size(8, 6))
    doc = window.document
    window._actions["view-tile-both"].trigger()
    item = window.canvas._item
    assert item.boundingRect() == ring(Size(8, 6))

    _accept_with(monkeypatch, Size(16, 12))
    window._resize_image_command()
    assert item.boundingRect() == ring(Size(16, 12))

    _accept_with(monkeypatch, Size(20, 14), Anchor.TOP_LEFT)
    window._canvas_size_command()
    assert item.boundingRect() == ring(Size(20, 14))

    doc.selection = Selection.from_rect(Rect(1, 1, 5, 3))
    window.crop_to_selection()
    assert item.boundingRect() == ring(Size(5, 3))
    assert window.canvas.scene().sceneRect().contains(QRectF(-5.0, -3.0, 15.0, 9.0))

    for size in (Size(20, 14), Size(16, 12), Size(8, 6)):
        window.undo()
        assert item.boundingRect() == ring(size)


# ----------------------------------------------------------------------
# Flip and rotate: no dialog, always applied
# ----------------------------------------------------------------------


def test_flip_horizontal_reaches_flipped_and_apply_geometry(window):
    doc = _indexed_document()
    _open(window, doc)
    window.flip_horizontal()
    assert doc.history.undo_description == "Flip Horizontal"
    assert len(doc.history.undo_items()) == 1


def test_flip_vertical_reaches_flipped_and_apply_geometry(window):
    doc = _indexed_document()
    _open(window, doc)
    window.flip_vertical()
    assert doc.history.undo_description == "Flip Vertical"
    assert len(doc.history.undo_items()) == 1


def test_rotate_clockwise_reaches_rotated_quarter_and_apply_geometry(window):
    doc = _indexed_document(size=Size(8, 6))
    _open(window, doc)
    window.rotate_clockwise()
    assert doc.size == Size(6, 8)
    assert doc.history.undo_description == "Rotate 90 Clockwise"


def test_rotate_anticlockwise_reaches_rotated_quarter_and_apply_geometry(window):
    doc = _indexed_document(size=Size(8, 6))
    _open(window, doc)
    window.rotate_anticlockwise()
    assert doc.size == Size(6, 8)
    assert doc.history.undo_description == "Rotate 90 Anticlockwise"


def test_rotate_180_reaches_rotated_half_and_apply_geometry(window):
    doc = _indexed_document(size=Size(8, 6))
    _open(window, doc)
    window.rotate_180()
    assert doc.size == Size(8, 6)
    assert doc.history.undo_description == "Rotate 180"


@pytest.mark.parametrize(
    "handler_name",
    ["flip_horizontal", "flip_vertical", "rotate_clockwise", "rotate_anticlockwise",
     "rotate_180"],
)
def test_flip_and_rotate_commit_the_tool_first(window, handler_name):
    doc = _indexed_document()
    _open(window, doc)
    calls = []
    original = window.canvas.commit_tool

    def spy():
        calls.append("commit")
        original()

    window.canvas.commit_tool = spy
    getattr(window, handler_name)()
    assert calls == ["commit"]


@pytest.mark.parametrize(
    "handler_name",
    [
        "crop_to_selection",
        "_resize_image_command",
        "_canvas_size_command",
        "flip_horizontal",
        "flip_vertical",
        "rotate_clockwise",
        "rotate_anticlockwise",
        "rotate_180",
    ],
)
def test_every_geometry_handler_does_nothing_with_no_document(window, handler_name):
    getattr(window, handler_name)()  # must not raise


# ----------------------------------------------------------------------
# Each menu action actually reaches its own command, not a neighbour's
# ----------------------------------------------------------------------
#
# Every test above calls the handler method directly, which cannot catch a
# transposed slot in `_build_image_menu` (`image-rotate-cw` wired to
# `self.rotate_anticlockwise`, say): the method itself is still correct, so
# every method-level assertion above would still pass. These drive the real
# `QAction.trigger()`, the seam an actual click or shortcut reaches, which is
# the only thing that can catch a swap between two commands of the same
# shape.


def test_the_crop_action_triggers_crop_to_selection(window):
    doc = _indexed_document()
    doc.selection = Selection.from_rect(Rect(1, 1, 3, 2))
    _open(window, doc)
    window._actions["image-crop"].trigger()
    assert doc.history.undo_description == "Crop to Selection"


def test_the_trim_action_triggers_trim_to_content(window):
    doc = _with_content(
        _indexed_document(size=Size(8, 6), transparent_index=5, fill=5),
        Rect(2, 1, 3, 2),
    )
    _open(window, doc)
    window._actions["image-trim"].trigger()
    assert doc.history.undo_description == "Auto-Crop"


def test_the_resize_action_triggers_resize_image(window, monkeypatch):
    doc = _indexed_document(size=Size(8, 6))
    _accept_with(monkeypatch, Size(16, 12))
    _open(window, doc)
    window._actions["image-resize"].trigger()
    assert doc.history.undo_description == "Resize Image"


def test_the_canvas_size_action_triggers_canvas_size_command(window, monkeypatch):
    doc = _indexed_document(size=Size(4, 4), transparent_index=0)
    _accept_with(monkeypatch, Size(8, 8), Anchor.TOP_LEFT)
    _open(window, doc)
    window._actions["image-canvas-size"].trigger()
    assert doc.history.undo_description == "Canvas Size"


@pytest.mark.parametrize(
    "command_id, expected_description",
    [
        ("image-flip-h", "Flip Horizontal"),
        ("image-flip-v", "Flip Vertical"),
        ("image-rotate-cw", "Rotate 90 Clockwise"),
        ("image-rotate-ccw", "Rotate 90 Anticlockwise"),
        ("image-rotate-180", "Rotate 180"),
    ],
)
def test_each_flip_and_rotate_action_triggers_its_own_command(
    window, command_id, expected_description
):
    doc = _indexed_document()
    _open(window, doc)
    window._actions[command_id].trigger()
    assert doc.history.undo_description == expected_description


# ----------------------------------------------------------------------
# Offset
# ----------------------------------------------------------------------


def _accept_offset(monkeypatch, dx: int, dy: int) -> None:
    from daubed.ui.offset_dialog import OffsetDialog

    monkeypatch.setattr(OffsetDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(OffsetDialog, "result_delta", lambda self: (dx, dy))


def test_offset_command_rolls_the_image_and_records_one_item(window, monkeypatch):
    doc = _indexed_document(size=Size(8, 6))
    before = np.array(doc.layers[0].pixels, copy=True)
    _accept_offset(monkeypatch, 3, 2)
    _open(window, doc)

    window._offset_image_command()

    assert np.array_equal(doc.layers[0].pixels, np.roll(before, (2, 3), axis=(0, 1)))
    assert doc.size == Size(8, 6)
    assert doc.history.undo_description == "Offset"


def test_offset_command_cancelled_changes_nothing(window, monkeypatch):
    from daubed.ui.offset_dialog import OffsetDialog

    doc = _indexed_document(size=Size(8, 6))
    before = np.array(doc.layers[0].pixels, copy=True)
    monkeypatch.setattr(OffsetDialog, "exec_", lambda self: QDialog.Rejected)
    _open(window, doc)

    window._offset_image_command()

    assert np.array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


def test_offset_command_by_a_whole_canvas_records_nothing(window, monkeypatch):
    doc = _indexed_document(size=Size(8, 6))
    _accept_offset(monkeypatch, 8, 0)
    _open(window, doc)

    window._offset_image_command()

    assert doc.history.undo_items() == ()


def test_the_offset_action_triggers_the_offset_command(window, monkeypatch):
    """Drives the real `QAction`, which is the only thing that can catch
    `image-offset` wired to a neighbouring handler: `Offset...` sits two rows
    from `Sprite Offsets...`, an unrelated sense of the word."""
    doc = _indexed_document(size=Size(8, 6))
    _accept_offset(monkeypatch, 3, 2)
    _open(window, doc)

    window._actions["image-offset"].trigger()

    assert doc.history.undo_description == "Offset"


def test_the_offset_dialog_half_button_fills_in_half_the_canvas(qapp):
    from daubed.ui.offset_dialog import OffsetDialog

    dialog = OffsetDialog(Size(128, 96))
    try:
        assert dialog.result_delta() == (0, 0)
        dialog._half.click()
        assert dialog.result_delta() == (64, 48)
    finally:
        dialog.deleteLater()


def test_the_half_button_says_whose_size_it_halves_over_several_images(qapp):
    from daubed.ui.offset_dialog import OffsetDialog

    one = OffsetDialog(Size(128, 96))
    several = OffsetDialog(Size(128, 96), several=True)
    try:
        assert "several images" not in one._half.toolTip()
        assert "several images" in several._half.toolTip()
    finally:
        one.deleteLater()
        several.deleteLater()


# ----------------------------------------------------------------------
# Resize Image: progress dialog and Cancel
# ----------------------------------------------------------------------


def _two_layer_document(mode, *, selection: Selection | None = None) -> Document:
    """Two 10x8 layers with sprite offsets. Indexed over `adversarial_palette`
    (transparent index 4, not 0) for the modes that only copy values;
    truecolour for the interpolating one."""
    from daubed.core.geometry import Point
    from daubed.core.transform import Resample
    from tests.ops_fixtures import adversarial_palette

    rng = np.random.default_rng(3)
    if mode is Resample.BILINEAR:
        kind, palette = PixelKind.RGBA8, None
        layers = [
            Layer(pixels=rng.integers(0, 256, (8, 10, 4), dtype=np.uint8), name=name)
            for name in ("L0", "L1")
        ]
    else:
        kind, palette = PixelKind.INDEX8, adversarial_palette()
        layers = [
            Layer(pixels=rng.integers(0, 8, (8, 10), dtype=np.uint8), name=name)
            for name in ("L0", "L1")
        ]
    return Document(
        size=Size(10, 8),
        kind=kind,
        layers=layers,
        palette=palette,
        offsets=Point(3, 5),
        selection=selection,
    )


def _resize_with(monkeypatch, window, doc, mode, size=Size(15, 12)):
    _accept_with(monkeypatch, size)
    monkeypatch.setattr(GeometryDialog, "resample_filter", lambda self: mode)
    _open(window, doc)


def _snapshot(doc):
    return (
        doc.size,
        [(layer.uid, np.array(layer.pixels, copy=True)) for layer in doc.layers],
        doc.selection,
        doc.offsets,
        len(doc.history.undo_items()),
    )


def _assert_unchanged(doc, before):
    size, layers, selection, offsets, history = before
    assert doc.size == size
    assert [layer.uid for layer in doc.layers] == [uid for uid, _ in layers]
    for layer, (_uid, pixels) in zip(doc.layers, layers, strict=True):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert doc.selection is selection
    assert doc.offsets == offsets
    assert len(doc.history.undo_items()) == history


_CANCELLED_MODES = ["NEAREST", "BILINEAR", "ROTSPRITE"]


# Control: removing `open_progress` (calling `scaled` with no progress)
# left `opened` empty; red.
def test_resize_image_reports_through_a_resize_image_progress_dialog(
    window, monkeypatch, progress_dialog
):
    from daubed.core.transform import Resample

    doc = _two_layer_document(Resample.NEAREST)
    _resize_with(monkeypatch, window, doc, Resample.NEAREST)

    window._resize_image_command()

    assert progress_dialog.opened == [(window, "Resize Image")]
    assert progress_dialog.progress.calls[-1][:2] == (2 * 12, 2 * 12)
    assert doc.size == Size(15, 12)
    assert doc.history.undo_description == "Resize Image"


# Control: a band loop that catches `Cancelled`, stops and returns its
# partial array let a half-resized image through; red for each mode's loop.
@pytest.mark.parametrize("mode_name", _CANCELLED_MODES)
def test_a_cancel_mid_resize_leaves_the_image_and_history_as_they_were(
    window, monkeypatch, progress_dialog, mode_name
):
    """Cancel lands on the second band of the first layer. No selection here:
    a later band that raised would hide a loop that swallowed the cancel.

    Called directly rather than through the action: an uncaught `Cancelled`
    escaping a Qt slot aborts the test process instead of failing this test.
    """
    from daubed.core import transform as transform_module
    from daubed.core.progress import CancelAfter
    from daubed.core.transform import Resample

    mode = getattr(Resample, mode_name)
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)
    progress_dialog.progress = CancelAfter(2)
    doc = _two_layer_document(mode)
    _resize_with(monkeypatch, window, doc, mode)
    before = _snapshot(doc)

    window._resize_image_command()

    assert progress_dialog.opened == [(window, "Resize Image")]
    calls = progress_dialog.progress.calls
    assert len(calls) == 2 and calls[-1][0] < 12
    _assert_unchanged(doc, before)


# Control: the nearest gather catching `Cancelled` and returning its partial
# mask let a half-resampled selection through; red for every mode.
@pytest.mark.parametrize("mode_name", _CANCELLED_MODES)
def test_a_cancel_while_the_selection_resamples_leaves_everything_as_it_was(
    window, monkeypatch, progress_dialog, mode_name
):
    """Both layers finish, then Cancel lands on the selection's second band."""
    from daubed.core import transform as transform_module
    from daubed.core.progress import CancelAfter
    from daubed.core.transform import Resample

    mode = getattr(Resample, mode_name)
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)
    layer_reports = 2 * 12
    progress_dialog.progress = CancelAfter(layer_reports + 2)
    doc = _two_layer_document(mode, selection=Selection.from_rect(Rect(2, 1, 5, 4)))
    _resize_with(monkeypatch, window, doc, mode)
    before = _snapshot(doc)

    window._resize_image_command()

    calls = progress_dialog.progress.calls
    assert len(calls) == layer_reports + 2
    assert layer_reports < calls[-1][0] < calls[-1][1] == 3 * 12
    _assert_unchanged(doc, before)


def test_a_resize_after_a_cancel_runs_normally(window, monkeypatch, progress_dialog):
    """The guard flag is released on the way out of a cancel."""
    from daubed.core.progress import CancelAfter, RecordingProgress
    from daubed.core.transform import Resample

    progress_dialog.progress = CancelAfter(1)
    doc = _two_layer_document(Resample.NEAREST)
    _resize_with(monkeypatch, window, doc, Resample.NEAREST)
    window._resize_image_command()
    assert doc.size == Size(10, 8)

    progress_dialog.progress = RecordingProgress()
    window._resize_image_command()

    assert doc.size == Size(15, 12)
    assert window._operation_running is False


# Control: removing the `_operation_running` guard opened the dialogs and
# resized; red.
def test_resize_image_does_nothing_while_an_operation_runs(
    window, monkeypatch, progress_dialog
):
    """The progress dialog pumps events, so a second resize could otherwise
    start underneath the first."""
    from daubed.core.transform import Resample

    asked = []
    doc = _two_layer_document(Resample.NEAREST)
    _resize_with(monkeypatch, window, doc, Resample.NEAREST)
    monkeypatch.setattr(
        GeometryDialog, "exec_", lambda self: asked.append(self) or QDialog.Accepted
    )
    before = _snapshot(doc)
    window._operation_running = True
    try:
        window._resize_image_command()
    finally:
        window._operation_running = False

    assert asked == []
    assert progress_dialog.opened == []
    _assert_unchanged(doc, before)


def test_resize_image_stops_playback_before_its_dialogs(window, monkeypatch):
    """Playback's timer would fire inside the modal dialog and the pumped
    progress dialog alike."""
    from daubed.core.transform import Resample

    order = []
    doc = _two_layer_document(Resample.NEAREST)
    _resize_with(monkeypatch, window, doc, Resample.NEAREST)
    monkeypatch.setattr(window, "stop_playback", lambda: order.append("stop"))
    monkeypatch.setattr(
        GeometryDialog, "exec_", lambda self: order.append("dialog") or QDialog.Accepted
    )

    window._resize_image_command()

    assert order[:2] == ["stop", "dialog"]


@pytest.mark.parametrize("active_kind", [PixelKind.RGBA8, PixelKind.INDEX8])
def test_a_mixed_selection_says_which_image_greys_the_resize_items(window, active_kind):
    """The window narrows a mixed run to indexed; a truecolour active image
    must not be told it is the indexed one."""
    from daubed.core.document_set import OpenDocument
    from daubed.ui.geometry_dialog import (
        RESAMPLE_INDEXED_UNAVAILABLE,
        RESAMPLE_SELECTION_INDEXED_UNAVAILABLE,
        Mode,
    )

    rgba, indexed = _rgba_document(), _indexed_document()
    active = rgba if active_kind is PixelKind.RGBA8 else indexed
    targets = [OpenDocument(document=rgba), OpenDocument(document=indexed)]
    dialog = window._selection_geometry_dialog(active, Mode.RESIZE, targets)
    try:
        box = dialog.resample_combo
        greyed = {
            box.itemData(i, Qt.ToolTipRole)
            for i in range(box.count())
            if not box.model().item(i).isEnabled()
        }
        assert greyed == {
            RESAMPLE_SELECTION_INDEXED_UNAVAILABLE
            if active_kind is PixelKind.RGBA8
            else RESAMPLE_INDEXED_UNAVAILABLE
        }
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("count", [1, 2])
def test_the_offset_command_tells_its_dialog_about_several_images(window, monkeypatch, count):
    from daubed.core.document_set import OpenDocument
    from daubed.ui.offset_dialog import OffsetDialog

    tips = []
    monkeypatch.setattr(
        OffsetDialog, "exec_", lambda self: tips.append(self._half.toolTip()) or QDialog.Rejected
    )
    doc = _indexed_document()
    _open(window, doc)
    targets = [OpenDocument(document=_indexed_document()) for _ in range(count)]
    monkeypatch.setattr(window, "_geometry_targets", lambda title, **kw: targets)
    window._offset_image_command()
    assert len(tips) == 1
    assert ("several images" in tips[0]) is (count > 1)
