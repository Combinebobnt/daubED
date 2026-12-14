"""Color Lookup applied to documents, headless, and its menu transaction."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core.cube_lut import CubeLut, prepare
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import TransformPreview, WindowPreview, previewed_palette
from daubed.core.progress import Cancelled
from daubed.core.selection import Selection
from daubed.io import formats
from daubed.ops.color_lookup import (
    DESCRIPTION,
    apply_color_lookup,
    color_lookup_preview,
    color_lookup_refusal,
)
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
from daubed.ui.color_lookup_dialog import ColorLookupDialog

ACTION = "adjustments-color-lookup"


def _permute_cube(n=3):
    """Output (g, b, r) for input (r, g, b): unequal channels expose an axis swap."""
    rows = []
    for b in range(n):
        for g in range(n):
            for r in range(n):
                rows.append((g / (n - 1), b / (n - 1), r / (n - 1)))
    return CubeLut(3, n, (0.0,) * 3, (1.0,) * 3, np.array(rows))


def _scalar(rgb):
    """The permutation cube's answer for one straight pixel, by hand."""
    r, g, b = rgb
    return (g, b, r)


def _indexed():
    """4-bit, transparent index 5 (not 0), partial alpha on 1, `trns_length`
    running over opaque entry 6, a duplicate RGB (2 and 3) and an unused 7."""
    entries = np.array([
        [10, 40, 90, 255], [20, 77, 12, 64], [90, 52, 11, 255], [90, 52, 11, 255],
        [71, 53, 31, 255], [200, 10, 10, 0], [3, 4, 5, 255], [250, 128, 7, 255],
    ], dtype=np.uint8)
    palette = Palette(entries, trns_length=7)
    layers = [
        Layer(pixels=np.array([[0, 2, 5], [3, 1, 5]], dtype=np.uint8), name="Back", locked=True),
        Layer(pixels=np.array([[4, 5, 6], [2, 3, 0]], dtype=np.uint8), name="Front", visible=False),
    ]
    return Document(size=Size(3, 2), kind=PixelKind.INDEX8, palette=palette, layers=layers,
                    active_index=1)


def _rgba(pixels, *others):
    pixels = np.array(pixels, dtype=np.uint8)
    h, w = pixels.shape[:2]
    return Document(size=Size(w, h), kind=PixelKind.RGBA8,
                    layers=[Layer(pixels=pixels.copy(), name="Target"), *others], active_index=0)


def _expected_rgba(pixels, transform):
    out = np.array(pixels, dtype=np.uint8, copy=True)
    out[..., :3] = transform(out[..., :3])
    return out


# Indexed.


def test_indexed_lookup_recolours_the_shared_palette_once_and_round_trips(tmp_path):
    doc = _indexed()
    before = doc.palette
    indices = [layer.pixels.copy() for layer in doc.layers]
    revisions = [layer.revision for layer in doc.layers]
    calls = []
    real = prepare(_permute_cube())

    def counted(rgb):
        calls.append(rgb.shape)
        return real(rgb)

    preview = color_lookup_preview(doc, counted)
    assert isinstance(preview, TransformPreview) and preview.selection is None
    shown = previewed_palette(doc.palette, preview.transform)
    assert doc.palette is before
    assert apply_color_lookup(doc, counted)
    assert calls == [(8, 3), (8, 3)]  # Palette length, not pixel count.
    expected = before.entries.copy()
    expected[:, :3] = real(before.entries[:, :3])
    np.testing.assert_array_equal(doc.palette.entries, expected)
    np.testing.assert_array_equal(shown.entries, expected)
    assert doc.palette.trns_length == 7 and len(doc.palette) == 8
    np.testing.assert_array_equal(doc.palette.entries[:, 3], before.entries[:, 3])
    for layer, original, revision in zip(doc.layers, indices, revisions):
        np.testing.assert_array_equal(layer.pixels, original)
        assert layer.revision == revision
    assert [item.description for item in doc.history.undo_items()] == [DESCRIPTION]
    after = doc.palette
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.palette.entries, before.entries)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.palette.entries, after.entries)

    png = tmp_path / "lut.png"
    formats.save_any(doc, png)
    back = formats.load_any(png)
    np.testing.assert_array_equal(back.palette.entries, after.entries)
    assert back.palette.trns_length == 7 and back.save_bit_depth == doc.save_bit_depth
    daub = tmp_path / "lut.daub"
    formats.save_any(doc, daub)
    native = formats.load_any(daub)
    np.testing.assert_array_equal(native.palette.entries, after.entries)
    for layer, original in zip(native.layers, indices):
        np.testing.assert_array_equal(layer.pixels, original)


def test_an_indexed_identity_is_a_no_op_and_records_nothing():
    doc = _indexed()
    assert not apply_color_lookup(doc, lambda rgb: rgb)
    assert not doc.history.undo_items()


def test_an_indexed_selection_is_refused_even_covering_everything():
    doc = _indexed()
    doc.selection = Selection.from_rect(doc.rect)
    before = doc.palette
    assert color_lookup_refusal(doc) == SELECTION_ON_INDEXED_REASON
    with pytest.raises(ValueError):
        apply_color_lookup(doc, prepare(_permute_cube()))
    assert doc.palette is before and not doc.history.undo_items()


def test_layer_lock_and_visibility_do_not_block_a_palette_edit():
    doc = _indexed()
    assert doc.layers[0].locked and not doc.layers[1].visible
    assert color_lookup_refusal(doc) == ""


# Truecolour.


def test_truecolour_keeps_alpha_and_leaves_other_layers_alone():
    other = Layer(pixels=np.full((2, 3, 4), (1, 2, 3, 4), dtype=np.uint8), name="Other")
    pixels = [[(10, 120, 250, 255), (255, 0, 77, 128), (3, 200, 64, 0)],
              [(0, 0, 0, 1), (255, 255, 255, 255), (12, 34, 56, 200)]]
    doc = _rgba(pixels, other)
    transform = prepare(_permute_cube())
    expected = _expected_rgba(pixels, transform)
    assert [tuple(p) for p in expected[0, :, :3]] == [_scalar(p[:3]) for p in pixels[0]]
    other_before = other.pixels.copy()
    preview = color_lookup_preview(doc, transform)
    assert isinstance(preview, WindowPreview) and preview.pointwise
    np.testing.assert_array_equal(preview.render(doc.rect), expected)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    assert apply_color_lookup(doc, transform)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    np.testing.assert_array_equal(other.pixels, other_before)
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)


def test_hard_and_feathered_selections_match_preview_and_the_feather_rule():
    from daubed.core.stamp import blend_through

    pixels = [[(10, 120, 250, 255), (255, 0, 77, 128), (3, 200, 64, 0),
               (40, 90, 160, 0), (7, 8, 9, 30)]]
    transform = prepare(_permute_cube())
    candidate = _expected_rgba(pixels, transform)

    hard = _rgba(pixels)
    hard.selection = Selection.from_mask(hard.rect, np.array([[True, False, True, False, True]]))
    shown = color_lookup_preview(hard, transform).render(hard.rect)
    assert apply_color_lookup(hard, transform)
    keep = np.array([True, False, True, False, True])
    np.testing.assert_array_equal(hard.active_layer.pixels[0, keep], candidate[0, keep])
    np.testing.assert_array_equal(hard.active_layer.pixels[0, ~keep], np.array(pixels[0])[~keep])
    np.testing.assert_array_equal(shown, hard.active_layer.pixels)

    feather = _rgba(pixels)
    # Offset by one: the selection's bounds start at x=1.
    coverage = np.array([[0, 255, 127, 1]], dtype=np.uint8)
    feather.selection = Selection.from_coverage(Rect(1, 0, 4, 1), coverage)
    shown = color_lookup_preview(feather, transform).render(feather.rect)
    assert apply_color_lookup(feather, transform)
    original = np.array(pixels, dtype=np.uint8)
    blended = blend_through(original[:, 1:], candidate[:, 1:], coverage)
    np.testing.assert_array_equal(feather.active_layer.pixels[:, 0], original[:, 0])
    np.testing.assert_array_equal(feather.active_layer.pixels[:, 1:], blended)
    # Full coverage over alpha 0 recolours the hidden RGB; partial keeps it.
    assert tuple(feather.active_layer.pixels[0, 2, :3]) == tuple(candidate[0, 2, :3])
    assert tuple(feather.active_layer.pixels[0, 3]) == tuple(original[0, 3])
    np.testing.assert_array_equal(shown, feather.active_layer.pixels)


def test_stepped_preview_crops_match_apply_over_tile_boundaries():
    w, h = 531, 9
    y, x = np.ogrid[:h, :w]
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[..., 0] = (x * 7) % 256
    pixels[..., 1] = (y * 31 + x) % 256
    pixels[..., 2] = (x * 3 + y) % 256
    pixels[..., 3] = (x + y) % 256
    doc = _rgba(pixels)
    transform = prepare(_permute_cube(5))
    render = color_lookup_preview(doc, transform).render
    crop = Rect(5, 1, w - 6, h - 2)
    stepped = render(crop, step=3)
    plain = render(Rect(3, 0, 300, 9))
    assert apply_color_lookup(doc, transform)
    np.testing.assert_array_equal(stepped, doc.active_layer.pixels[1 : h - 1 : 3, 5 : w - 1 : 3])
    np.testing.assert_array_equal(plain, doc.active_layer.pixels[:, 3:303])


@pytest.mark.parametrize("field", ["locked", "visible"])
def test_a_locked_or_hidden_truecolour_layer_is_refused(field):
    doc = _rgba([[(1, 2, 3, 255)]])
    setattr(doc.active_layer, field, field == "locked")
    assert color_lookup_refusal(doc)
    with pytest.raises(ValueError):
        apply_color_lookup(doc, prepare(_permute_cube()))


def test_a_cancel_at_the_last_checkpoint_writes_nothing():
    doc = _rgba(np.full((3, 600, 4), (18, 80, 200, 23), dtype=np.uint8))
    before = doc.active_layer.pixels.copy()

    def stop():
        raise Cancelled

    with pytest.raises(Cancelled):
        apply_color_lookup(doc, prepare(_permute_cube()), before_write=stop)
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert doc.active_layer.revision == 0 and not doc.history.undo_items()
    indexed = _indexed()
    palette = indexed.palette
    with pytest.raises(Cancelled):
        apply_color_lookup(indexed, prepare(_permute_cube()), before_write=stop)
    assert indexed.palette is palette and not indexed.history.undo_items()


# The window.


def _write_cube(path, body="LUT_3D_SIZE 2\n"):
    rows = []
    for b in range(2):
        for g in range(2):
            for r in range(2):
                rows.append(f"{g} {b} {r}")
    path.write_text(body + "\n".join(rows) + "\n")
    return str(path)


def _adopt(window, doc):
    window._adopt_document(doc, None, append=True)
    return doc


def _rgba_doc():
    pixels = np.zeros((4, 4, 4), dtype=np.uint8)
    pixels[...] = (200, 30, 90, 255)
    return _rgba(pixels, Layer(pixels=np.full((4, 4, 4), 9, dtype=np.uint8), name="Other"))


def test_the_action_greys_with_reasons_and_refuses_direct_calls(window, monkeypatch):
    action = window._actions[ACTION]
    window._update_operation_actions()
    assert not action.isEnabled()
    monkeypatch.setattr(ColorLookupDialog, "exec_", lambda d: pytest.fail("opened"))
    window.color_lookup()
    doc = _adopt(window, _indexed())
    window._update_operation_actions()
    assert action.isEnabled()
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    window._after_selection_change()
    assert not action.isEnabled() and action.statusTip() == SELECTION_ON_INDEXED_REASON
    window.color_lookup()
    assert window.status_message == SELECTION_ON_INDEXED_REASON
    doc.selection = None
    window._after_selection_change()
    assert action.isEnabled()
    window.start_macro_recording()
    assert not action.isEnabled() and "macro" in action.statusTip()
    window.color_lookup()
    assert not window.macro_recorder.steps and not doc.history.undo_items()
    window.macro_recorder.stop()
    window._update_macro_actions()
    assert action.isEnabled()
    rgba = _adopt(window, _rgba_doc())
    rgba.active_layer.locked = True
    window._update_document_actions()
    assert not action.isEnabled() and "locked" in action.statusTip()


def test_accept_applies_the_loaded_snapshot_and_remembers_it(window, monkeypatch, tmp_path):
    doc = _adopt(window, _rgba_doc())
    other = doc.layers[1].pixels.copy()
    path = _write_cube(tmp_path / "swap.cube")
    window._last_effect = ("invert", {})

    def exec_(dialog):
        ok = dialog._ok
        assert not ok.isEnabled() and not dialog.strength.isEnabled()
        assert window.canvas.preview is None
        dialog.load_path(path)
        assert ok.isEnabled() and "3D, 2 x 2 x 2" in dialog.summary.text()
        assert isinstance(window.canvas.preview, WindowPreview)
        dialog.preview_box.setChecked(False)
        assert window.canvas.preview is None
        dialog.preview_box.setChecked(True)
        # The file changes after loading: the loaded table must still win.
        (tmp_path / "swap.cube").write_text("garbage")
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(ColorLookupDialog, "exec_", exec_)
    window.color_lookup()
    assert window.canvas.preview is None
    assert doc.active_layer.pixels[0, 0].tolist() == [30, 90, 200, 255]
    np.testing.assert_array_equal(doc.layers[1].pixels, other)
    assert [item.description for item in doc.history.undo_items()] == [DESCRIPTION]
    assert window._color_lookup_recent == [path]
    assert window._last_effect == ("invert", {})
    window.undo()
    assert doc.active_layer.pixels[0, 0].tolist() == [200, 30, 90, 255]


def test_a_failed_replacement_disables_ok_and_cancel_keeps_the_choice(
    window, monkeypatch, tmp_path
):
    doc = _adopt(window, _rgba_doc())
    good = _write_cube(tmp_path / "good.cube")
    bad = tmp_path / "bad.cube"
    bad.write_text("LUT_3D_SIZE 2\n0 0 0\n")
    from daubed.ui import progress

    def exec_(dialog):
        dialog.load_path(good)
        assert dialog._ok.isEnabled()
        with monkeypatch.context() as patch:
            class Cancel:
                def report(self, *args):
                    raise Cancelled
            patch.setattr(progress, "open_progress", lambda *a: nullcontext(Cancel()))
            dialog.load_path(str(bad))
        assert dialog._ok.isEnabled() and dialog.values()[1] == good
        dialog.load_path(str(bad))
        assert not dialog._ok.isEnabled() and window.canvas.preview is None
        assert dialog.error.isVisibleTo(dialog) and "1 rows" in dialog.error.text()
        assert dialog.file_name.text() == "bad.cube"
        dialog.accept()
        assert dialog.result() != QDialog.Accepted
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(ColorLookupDialog, "exec_", exec_)
    before = doc.active_layer.pixels.copy()
    window.color_lookup()
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert not doc.history.undo_items() and window._color_lookup_recent == []
    assert window.canvas.preview is None


def test_rejecting_with_a_live_preview_clears_it(window, monkeypatch, tmp_path):
    doc = _adopt(window, _rgba_doc())
    path = _write_cube(tmp_path / "swap.cube")

    def exec_(dialog):
        dialog.load_path(path)
        assert window.canvas.preview is not None
        return QDialog.Rejected

    monkeypatch.setattr(ColorLookupDialog, "exec_", exec_)
    window.color_lookup()
    assert window.canvas.preview is None and not doc.history.undo_items()


@pytest.mark.parametrize(
    "ending", ["target", "document", "selection", "pending", "noop", "before_write"],
)
def test_a_stale_or_unchanged_accept_never_writes(window, monkeypatch, tmp_path, ending):
    from daubed.ui import progress

    doc = _adopt(window, _rgba_doc())
    path = _write_cube(tmp_path / "swap.cube")
    before = doc.active_layer.pixels.copy()
    if ending == "noop":
        doc.active_layer.pixels[...] = (50, 50, 50, 255)
        path = str(tmp_path / "id.cube")
        (tmp_path / "id.cube").write_text("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n")
        before = doc.active_layer.pixels.copy()
    refreshed = []
    monkeypatch.setattr(window, "_after_history_change", lambda *a: refreshed.append(a))

    def exec_(dialog):
        dialog.load_path(path)
        if ending == "target":
            doc.active_index = 1
        elif ending == "document":
            _adopt(window, _rgba_doc())
        elif ending == "selection":
            doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
        elif ending == "pending":
            monkeypatch.setattr(type(window.canvas), "tool_has_uncommitted_change", True)
        return QDialog.Accepted

    if ending == "before_write":
        class Invalidate:
            def report(self, done, total, note=""):
                if note == "Preparing edit":
                    doc.active_layer.locked = True

        monkeypatch.setattr(progress, "open_progress", lambda *a: nullcontext(Invalidate()))
    monkeypatch.setattr(ColorLookupDialog, "exec_", exec_)
    window.color_lookup()
    assert window.canvas.preview is None and not refreshed
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    if ending == "noop":
        assert window._color_lookup_recent == [path]
    else:
        assert window._color_lookup_recent == []
        assert window.status_message


def test_redo_survives_a_no_op_accept(window, monkeypatch, tmp_path):
    doc = _adopt(window, _rgba_doc())
    swap = _write_cube(tmp_path / "swap.cube")
    (tmp_path / "id.cube").write_text("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n")
    chosen = [swap]

    def exec_(dialog):
        dialog.load_path(chosen[0])
        return QDialog.Accepted

    monkeypatch.setattr(ColorLookupDialog, "exec_", exec_)
    window.color_lookup()
    window.undo()
    chosen[0] = str(tmp_path / "id.cube")
    window.color_lookup()
    assert doc.history.redo_items()


def test_recent_is_bounded_most_recent_first_and_deduplicated(window, monkeypatch, tmp_path):
    for i in range(10):
        window._remember_color_lookup(str(tmp_path / f"{i}" / "look.cube"))
    window._remember_color_lookup(str(tmp_path / "5" / "look.cube"))
    recent = window._color_lookup_recent
    assert len(recent) == 8 and Path(recent[0]) == tmp_path / "5" / "look.cube"
    assert Path(recent[1]) == tmp_path / "9" / "look.cube" and len(set(recent)) == 8
    doc = _adopt(window, _rgba_doc())
    path = _write_cube(tmp_path / "swap.cube")
    window._color_lookup_recent = [path]
    seen = []

    def exec_(dialog):
        actions = dialog.recent_menu.actions()
        assert dialog.lut is None
        assert [a.text() for a in actions] == [f"swap.cube ({tmp_path.name})"]
        actions[0].trigger()
        seen.append(dialog.values()[1])
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(ColorLookupDialog, "exec_", exec_)
    window.color_lookup()
    assert seen == [path] and not doc.history.undo_items()


def test_browse_loads_the_chosen_file_and_a_cancelled_chooser_keeps_the_choice(
    window, monkeypatch, tmp_path
):
    from PyQt5.QtWidgets import QFileDialog

    _adopt(window, _rgba_doc())
    path = _write_cube(tmp_path / "swap.cube")
    answers = [(path, ""), ("", "")]
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: answers.pop(0))
    seen = []

    def exec_(dialog):
        dialog.browse.click()
        seen.append(dialog.values()[1])
        dialog.browse.click()
        seen.append(dialog.values()[1])
        # An explicit reload sees the file as it is now.
        (tmp_path / "swap.cube").write_text("LUT_1D_SIZE 2\n0 0 0\n")
        dialog.load_path(path)
        seen.append(dialog.values()[0])
        return QDialog.Rejected

    monkeypatch.setattr(ColorLookupDialog, "exec_", exec_)
    window.color_lookup()
    assert seen == [path, path, None]
