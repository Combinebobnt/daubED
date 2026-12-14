"""Style Transfer on documents, headless, then its dialog and menu transaction.

The quilt itself is pinned by `tests/test_texture_transfer.py`'s scalar
oracle. This file is about what the document wrapper adds to it: which pixels
may be written, what an indexed image accepts as a source, the truecolour
steps after the quilt, the one result preview and Apply share, and the window
refusing to write into a target that changed under the dialog.

Controls, each run red against mutated source and then restored:

- `_writable` treating every pixel as visible: the hidden-colour test.
- `source_refusal` skipping the palette comparison: the indexed refusal tests.
- `_compute` returning the hard result instead of blending through a
  feather: the feathered selection test.
- `ensure` never holding its result: the run-once tests.
- `ensure` keeping the second quilt to land: the two-thread test.
- The dialog never refitting its height: the growing tests, one each for
  a refusal and for a failed load.
- The window's `finally` no longer clearing the preview: the reject test.
- The window's context check answering "" always: the stale accept tests.
"""

from __future__ import annotations

import threading
from contextlib import nullcontext

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st
from PyQt5.QtWidgets import QDialog

from daubed.core import texture_transfer
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.image_source import SourceChoice, SourceSnapshot, snapshot_layer
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_ops import luma_values
from daubed.core.preview import WindowPreview
from daubed.core.progress import Cancelled, CancelToken, RecordingProgress, cancel_scope
from daubed.core.selection import Selection
from daubed.ops.style_transfer import (
    COLOURS_ORIGINAL,
    DESCRIPTION,
    NO_PATCH_REASON,
    PALETTE_REASON,
    TRUECOLOUR_ONLY_REASON,
    Settings,
    StyleTransferRender,
    apply_style_transfer,
    estimate_blocks,
    patch_refusal,
    source_refusal,
    style_transfer_refusal,
    style_transfer_render,
)
from daubed.ui import command_registry
from daubed.ui.main_window import (
    FINISH_CANVAS_EDIT,
    STYLE_TRANSFER_CONTEXT_CHANGED,
    STYLE_TRANSFER_NEEDS_IMAGE,
    STYLE_TRANSFER_NEEDS_SOURCE,
    STYLE_TRANSFER_NOT_RECORDED,
)
from daubed.ui.source_combo import PROMPT
from daubed.ui.style_transfer_dialog import PREVIEW_BLOCKS_LIMIT, StyleTransferDialog

ACTION = "effects-style-transfer"

#: Small patches and two passes: every scoring term runs, in milliseconds.
QUICK = Settings(patch_size=6, passes=2)


def _noise(seed, h, w, low=0, high=256):
    return np.random.default_rng(seed).integers(low, high, size=(h, w, 3), dtype=np.uint8)


def _target_pixels(seed=3, h=14, w=16, hidden=(0, 0, 0)):
    """Noise over a left-to-right ramp, with two transparent areas whose
    stored colour is `hidden` and one partly transparent pixel."""
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    ramp = (np.arange(w) * 12)[None, :, None]
    pixels[..., :3] = _noise(seed, h, w, 0, 64) + ramp
    pixels[..., 3] = 255
    pixels[2:5, 3:9, 3] = 0
    pixels[9:, 12:, 3] = 0
    pixels[0, 0, 3] = 128
    pixels[pixels[..., 3] == 0, :3] = hidden
    return pixels


def _rgba(pixels, *others):
    pixels = np.array(pixels, dtype=np.uint8)
    h, w = pixels.shape[:2]
    return Document(size=Size(w, h), kind=PixelKind.RGBA8,
                    layers=[Layer(pixels=pixels.copy(), name="Target"), *others], active_index=0)


def _style(seed=7, h=12, w=12, low=0, high=256) -> SourceSnapshot:
    rgba = np.dstack([_noise(seed, h, w, low, high), np.full((h, w), 255, dtype=np.uint8)])
    return SourceSnapshot(rgba=rgba)


def _colour_keys(rgb):
    rgb = rgb.astype(np.int64)
    return rgb[..., 0] << 16 | rgb[..., 1] << 8 | rgb[..., 2]


def _apply(doc, snapshot, settings=QUICK, **kwargs):
    return apply_style_transfer(doc, style_transfer_render(doc, snapshot, settings), **kwargs)


#: Target indices come from 0..2 and style indices from 3, 4, 6, 7, so a
#: written pixel and a kept one can never be confused. 2 and 3 share a colour.
_STYLE_INDICES = (3, 4, 6, 7)


def _palette():
    entries = np.array([
        [10, 40, 90, 255], [200, 190, 60, 255], [90, 52, 11, 255], [90, 52, 11, 255],
        [240, 240, 230, 255], [200, 10, 10, 0], [3, 4, 5, 255], [120, 128, 7, 255],
    ], dtype=np.uint8)
    return Palette(entries, trns_length=6)


def _indexed(h=14, w=16, palette=None):
    """Transparent index 5 (not 0), holes in the target, a hidden stripe in
    the style layer, and the target active."""
    rng = np.random.default_rng(11)
    target = rng.integers(0, 3, size=(h, w), dtype=np.uint8)
    target[5:8, 2:6] = 5
    style = np.array(_STYLE_INDICES, dtype=np.uint8)[rng.integers(0, 4, size=(h, w))]
    style[:, 7] = 5
    layers = [Layer(pixels=style, name="Style"), Layer(pixels=target, name="Target")]
    return Document(size=Size(w, h), kind=PixelKind.INDEX8, palette=palette or _palette(),
                    layers=layers, active_index=1)


def _ragged_mask(h, w):
    """A selection that is not a rectangle and leaves a margin unselected."""
    mask = np.zeros((h, w), dtype=bool)
    mask[1 : h - 2, 2 : w - 1] = True
    mask[3:6, 9:12] = False
    return mask


# What may be written.


@hypothesis_settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 100_000), selected=st.booleans(),
       patch=st.sampled_from([4, 6]), passes=st.integers(1, 2))
def test_only_visible_style_colours_are_written_and_only_where_allowed(
    seed, selected, patch, passes
):
    """At Colours Style, full Strength and a hard selection the result is a
    pure copy: nothing a visible style pixel does not hold, nowhere but the
    visible, selected pixels."""
    rng = np.random.default_rng(seed)
    h, w = (int(n) for n in rng.integers(5, 13, size=2))
    pixels = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    pixels[..., 3] = rng.choice(np.array([0, 90, 255], dtype=np.uint8), size=(h, w))
    doc = _rgba(pixels)
    allowed = pixels[..., 3] > 0
    if selected:
        mask = rng.random((h, w)) < 0.6
        mask[0, 0] = True
        doc.selection = Selection.from_mask(doc.rect, mask)
        allowed &= mask
    rgba = rng.integers(0, 256, size=(14, 15, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    rgba[rng.integers(0, 14, size=3), rng.integers(0, 15, size=3), 3] = 0
    snapshot = SourceSnapshot(rgba=rgba)
    assume(not patch_refusal(snapshot, patch))

    _apply(doc, snapshot, Settings(patch_size=patch, passes=passes, seed=seed % 100))
    after = doc.active_layer.pixels
    np.testing.assert_array_equal(after[~allowed], pixels[~allowed])
    np.testing.assert_array_equal(after[..., 3], pixels[..., 3])
    offered = np.unique(_colour_keys(rgba[..., :3][rgba[..., 3] > 0]))
    assert np.isin(_colour_keys(after[..., :3][allowed]), offered).all()


def test_a_colour_hidden_under_a_transparent_pixel_cannot_steer_the_result():
    black, magenta = (_rgba(_target_pixels(hidden=hidden)) for hidden in ((0, 0, 0), (255, 0, 255)))
    assert _apply(black, _style()) and _apply(magenta, _style())
    visible = _target_pixels()[..., 3] > 0
    one, other = black.active_layer.pixels, magenta.active_layer.pixels
    np.testing.assert_array_equal(one[visible], other[visible])
    assert (one[visible] != _target_pixels()[visible]).any()
    np.testing.assert_array_equal(other[~visible], _target_pixels(hidden=(255, 0, 255))[~visible])


@pytest.mark.parametrize("field", ["locked", "visible"])
def test_a_locked_or_hidden_layer_is_refused(field):
    doc = _rgba(_target_pixels())
    setattr(doc.active_layer, field, field == "locked")
    assert style_transfer_refusal(doc)
    with pytest.raises(ValueError):
        apply_style_transfer(doc, StyleTransferRender(doc, _style(), QUICK))
    assert not doc.history.undo_items()


def test_a_render_built_for_another_target_is_refused():
    doc = _rgba(_target_pixels(), Layer(pixels=_target_pixels(seed=4), name="Other"))
    render = style_transfer_render(doc, _style(), QUICK)
    doc.active_index = 1
    with pytest.raises(ValueError):
        apply_style_transfer(doc, render)
    with pytest.raises(ValueError):
        apply_style_transfer(_rgba(_target_pixels()), render)
    assert not doc.history.undo_items()


# Cancelling.


class _CancelAtTheLastBlock(RecordingProgress):
    def report(self, done, total, note=""):
        super().report(done, total, note)
        if done == total:
            raise Cancelled


def test_a_cancel_at_the_last_block_or_before_the_write_leaves_the_document_alone():
    doc = _rgba(_target_pixels())
    before = doc.active_layer.pixels.copy()
    render = style_transfer_render(doc, _style(), QUICK)
    progress = _CancelAtTheLastBlock()
    with pytest.raises(Cancelled):
        apply_style_transfer(doc, render, progress=progress)
    assert len(progress.calls) > 1 and not render.finished

    def stop():
        raise Cancelled

    with pytest.raises(Cancelled):
        apply_style_transfer(doc, render, before_write=stop)
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert doc.active_layer.revision == 0
    assert not doc.history.undo_items() and doc.history.is_clean
    # The second run finished its quilt, so the render can still be applied.
    assert render.finished and apply_style_transfer(doc, render)


def test_a_cancel_token_set_mid_run_stops_within_one_block():
    doc = _rgba(_target_pixels())
    token = CancelToken()

    class SetAtTheSecond(RecordingProgress):
        def report(self, done, total, note=""):
            super().report(done, total, note)
            if len(self.calls) == 2:
                token.cancel()

    progress = SetAtTheSecond()
    with cancel_scope(token), pytest.raises(Cancelled):
        _apply(doc, _style(), progress=progress)
    assert 2 <= len(progress.calls) <= 3 < progress.calls[0][1]
    assert not doc.history.undo_items()


# Indexed.


def test_an_indexed_target_takes_only_the_style_layers_visible_indices():
    doc = _indexed()
    palette = doc.palette
    style_layer, target_layer = doc.layers
    before = target_layer.pixels.copy()
    style_before = style_layer.pixels.copy()
    mask = _ragged_mask(*before.shape)
    doc.selection = Selection.from_mask(doc.rect, mask)
    snapshot = snapshot_layer(doc, style_layer)
    assert source_refusal(doc, snapshot) == ""
    assert _apply(doc, snapshot)

    allowed = mask & (before != 5)
    after = target_layer.pixels
    assert np.isin(after[allowed], _STYLE_INDICES).all()
    np.testing.assert_array_equal(after[~allowed], before[~allowed])
    np.testing.assert_array_equal(style_layer.pixels, style_before)
    assert doc.palette is palette
    assert [item.description for item in doc.history.undo_items()] == [DESCRIPTION]
    doc.history.undo(doc)
    np.testing.assert_array_equal(target_layer.pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(target_layer.pixels, after)


def test_a_partly_transparent_palette_entry_is_written_over_and_copied_like_any_other():
    """Only a fully transparent index is left alone and left behind. A pixel
    given a partly transparent entry takes that entry's transparency, which
    is what the help says of an indexed image."""
    entries = np.array(_palette().entries, dtype=np.uint8)
    entries[1, 3] = entries[4, 3] = 128
    doc = _indexed(palette=Palette(entries, trns_length=6))
    style_layer, target_layer = doc.layers
    before = target_layer.pixels.copy()
    assert (before == 1).any() and (style_layer.pixels == 4).any(), "the premise"
    assert _apply(doc, snapshot_layer(doc, style_layer))
    after = target_layer.pixels
    hidden = before == 5
    assert (after[hidden] == 5).all() and not (after[~hidden] == 5).any()
    # Every other pixel was rebuilt, the partly transparent ones among them.
    assert np.isin(after[~hidden], _STYLE_INDICES).all()
    assert (after == 4).any()


def _other_palette_snapshot(doc, channel):
    snapshot = snapshot_layer(doc, doc.layers[0])
    entries = snapshot.palette_entries.copy()
    entries[7, channel] ^= 1
    return SourceSnapshot(rgba=snapshot.rgba, indices=snapshot.indices, palette_entries=entries)


@pytest.mark.parametrize("source", ["truecolour", "other-colour", "other-alpha"])
def test_an_indexed_target_refuses_a_source_on_any_other_palette(source):
    doc = _indexed()
    before = doc.active_layer.pixels.copy()
    if source == "truecolour":
        snapshot = _style(h=14, w=16)
    else:
        # One bit of one entry, in a colour channel or in alpha alone.
        snapshot = _other_palette_snapshot(doc, 2 if source == "other-colour" else 3)
    assert source_refusal(doc, snapshot) == PALETTE_REASON
    with pytest.raises(ValueError, match="same palette"):
        style_transfer_render(doc, snapshot, QUICK)
    with pytest.raises(ValueError, match="same palette"):
        apply_style_transfer(doc, StyleTransferRender(doc, snapshot, QUICK))
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert not doc.history.undo_items()


def test_the_palette_rule_compares_bytes_and_binds_only_an_indexed_target():
    doc, twin = _indexed(), _indexed()
    assert doc.palette is not twin.palette
    assert source_refusal(doc, snapshot_layer(twin, twin.layers[0])) == ""
    truecolour = _rgba(_target_pixels())
    assert source_refusal(truecolour, snapshot_layer(twin, twin.layers[0])) == ""
    assert source_refusal(truecolour, _style()) == ""


# Truecolour, after the quilt.


def test_a_feathered_selection_blends_the_hard_result_by_coverage():
    pixels = _target_pixels()
    pixels[..., 3] = 255
    bounds = Rect(2, 1, 11, 10)
    coverage = np.full((bounds.h, bounds.w), 255, dtype=np.uint8)
    coverage[:, :4] = 64
    coverage[:3, :] = 128
    coverage[6:8, 5:8] = 0
    hard, feathered = _rgba(pixels), _rgba(pixels)
    hard.selection = Selection.from_mask(bounds, coverage > 0)
    feathered.selection = Selection.from_coverage(bounds, coverage)
    assert _apply(hard, _style()) and _apply(feathered, _style())

    full = np.zeros(pixels.shape[:2], dtype=np.uint8)
    full[bounds.slices()] = coverage
    candidate, blended = hard.active_layer.pixels, feathered.active_layer.pixels
    np.testing.assert_array_equal(candidate[full == 0], pixels[full == 0])
    assert (candidate[full > 0] != pixels[full > 0]).any()
    partial = 0
    for y, x in np.ndindex(full.shape):
        amount = int(full[y, x])
        for channel in range(3):
            start, end = int(pixels[y, x, channel]), int(candidate[y, x, channel])
            got = int(blended[y, x, channel])
            if amount in (0, 255):
                assert got == (end if amount else start)
            else:
                # Float32 arithmetic, so a tie may round either way.
                assert abs(got - (start + (end - start) * amount / 255)) <= 0.51
                partial += got != end
        assert blended[y, x, 3] == 255
    assert partial


def test_strength_mixes_with_the_original_and_zero_is_no_edit(monkeypatch):
    pixels = _target_pixels()
    whole, half, none = _rgba(pixels), _rgba(pixels), _rgba(pixels)
    assert _apply(whole, _style())
    assert _apply(half, _style(), Settings(patch_size=6, passes=2, strength=50))
    quilt, mixed = whole.active_layer.pixels, half.active_layer.pixels
    for y, x in np.ndindex(pixels.shape[:2]):
        for channel in range(3):
            start, end = int(pixels[y, x, channel]), int(quilt[y, x, channel])
            assert mixed[y, x, channel] == (start * 50 + end * 50 + 50) // 100
    np.testing.assert_array_equal(mixed[..., 3], pixels[..., 3])

    monkeypatch.setattr(texture_transfer, "transfer", lambda *a, **k: pytest.fail("quilted"))
    assert not _apply(none, _style(), Settings(strength=0))
    assert not none.history.undo_items() and none.active_layer.revision == 0


def test_colours_original_moves_brightness_and_keeps_each_pixels_own_colour():
    flat = np.full((12, 12, 4), (120, 80, 40, 255), dtype=np.uint8)
    # A mid-range style: its brightness change never clips a channel.
    snapshot = _style(low=60, high=140)
    styled, kept = _rgba(flat), _rgba(flat)
    assert _apply(styled, snapshot)
    assert _apply(kept, snapshot, Settings(patch_size=6, passes=2, colours=COLOURS_ORIGINAL))
    out = kept.active_layer.pixels.astype(np.int64)
    # One amount added to all three channels: the differences between them stay.
    assert (out[..., 0] - out[..., 1] == 40).all() and (out[..., 1] - out[..., 2] == 40).all()
    assert len(np.unique(out[..., 0])) > 4
    wanted = luma_values(styled.active_layer.pixels[..., :3])
    assert np.abs(luma_values(kept.active_layer.pixels[..., :3]) - wanted).max() <= 0.5 + 1e-9


# One quilt per render.


def _count_quilts(monkeypatch):
    calls = []
    real = texture_transfer.transfer

    def counted(*args, **kwargs):
        calls.append(kwargs["seed"])
        return real(*args, **kwargs)

    monkeypatch.setattr(texture_transfer, "transfer", counted)
    return calls


def test_a_render_quilts_once_however_often_it_is_cropped_or_applied(monkeypatch):
    calls = _count_quilts(monkeypatch)
    doc = _rgba(_target_pixels())
    render = style_transfer_render(doc, _style(), QUICK)
    assert not calls and not render.finished
    left = render(Rect(0, 0, 5, 14))
    whole = render(doc.rect)
    assert calls == [QUICK.seed] and render.finished
    np.testing.assert_array_equal(left, whole[:, :5])
    np.testing.assert_array_equal(doc.active_layer.pixels, _target_pixels())
    assert apply_style_transfer(doc, render)
    np.testing.assert_array_equal(doc.active_layer.pixels, whole)
    assert calls == [QUICK.seed]


def test_two_threads_finishing_one_render_share_the_first_result(monkeypatch):
    """The preview worker and Apply are different threads. Whichever quilt
    lands second is dropped, so both hold the one result."""
    doc = _rgba(_target_pixels())
    render = style_transfer_render(doc, _style(), QUICK)
    real = texture_transfer.transfer
    both_quilting = threading.Barrier(2, timeout=30)

    def together(*args, **kwargs):
        both_quilting.wait()
        return real(*args, **kwargs)

    monkeypatch.setattr(texture_transfer, "transfer", together)
    results = []
    threads = [threading.Thread(target=lambda: results.append(render.ensure())) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(results) == 2 and results[0] is not None
    assert results[0] is results[1] and render.ensure() is results[0]


def test_a_quilt_that_changes_no_pixel_or_has_none_to_write_is_no_edit(monkeypatch):
    calls = _count_quilts(monkeypatch)
    flat = np.full((12, 12, 4), (120, 80, 40, 255), dtype=np.uint8)
    same = _rgba(flat)
    # A style of the layer's own one colour: the quilt runs and copies it back.
    assert not _apply(same, SourceSnapshot(rgba=flat.copy()))
    assert len(calls) == 1
    assert not same.history.undo_items() and same.active_layer.revision == 0

    # A selection holding only transparent pixels leaves nothing to write.
    doc = _rgba(_target_pixels())
    doc.selection = Selection.from_rect(Rect(3, 2, 6, 3))
    assert not doc.active_layer.pixels[2:5, 3:9, 3].any(), "the premise"
    assert not _apply(doc, _style())
    assert len(calls) == 1
    assert not doc.history.undo_items() and doc.active_layer.revision == 0


def test_a_render_cancelled_part_way_holds_nothing_and_quilts_again(monkeypatch):
    calls = _count_quilts(monkeypatch)
    doc = _rgba(_target_pixels())
    render = style_transfer_render(doc, _style(), QUICK)
    token = CancelToken()
    token.cancel()
    with cancel_scope(token), pytest.raises(Cancelled):
        render(doc.rect)
    assert len(calls) == 1 and not render.finished
    assert apply_style_transfer(doc, render)
    assert len(calls) == 2


# The dialog.


def _choice(label, snapshot):
    return SourceChoice(label, lambda: snapshot)


def _pick(dialog, label):
    combo = dialog.source
    row = combo.findText(label)
    assert row >= 0
    combo.setCurrentIndex(row)
    combo.activated.emit(row)


def _dialog(doc, sources, specs, **kwargs):
    return StyleTransferDialog(doc, None, preview=specs.append, sources=sources, **kwargs)


def test_nothing_is_chosen_until_a_source_is_picked(qapp):
    specs = []
    dialog = _dialog(_rgba(_target_pixels()), [_choice("Rock", _style())], specs)
    assert dialog.source.currentText() == PROMPT
    assert not dialog._ok.isEnabled() and dialog.render() is None and specs == [None]
    dialog.accept()
    assert dialog.result() != QDialog.Accepted
    _pick(dialog, "Rock")
    assert dialog._ok.isEnabled() and isinstance(specs[-1], WindowPreview)
    assert specs[-1].render is dialog.render()
    dialog.deleteLater()


@pytest.mark.parametrize("style", ["smaller-than-a-patch", "no-whole-visible-patch"])
def test_a_style_with_no_patch_to_copy_is_refused_inline(qapp, style):
    if style == "smaller-than-a-patch":
        snapshot = _style(h=5, w=5)
    else:
        rgba = _style().rgba.copy()
        rgba[::3, :, 3] = 0
        rgba[:, ::3, 3] = 0
        snapshot = SourceSnapshot(rgba=rgba)
    specs = []
    dialog = _dialog(_rgba(_target_pixels()), [_choice("Scrap", snapshot)], specs,
                     settings=Settings(patch_size=6))
    _pick(dialog, "Scrap")
    assert dialog.refusal.isVisibleTo(dialog) and dialog.refusal.text() == NO_PATCH_REASON
    assert not dialog._ok.isEnabled() and dialog.render() is None and specs[-1] is None
    dialog.fields["patch_size"].setValue(4)
    whole = style == "smaller-than-a-patch"
    assert dialog._ok.isEnabled() is whole and dialog.refusal.isVisibleTo(dialog) is not whole
    dialog.deleteLater()


def test_an_indexed_dialog_refuses_a_foreign_palette_and_greys_what_mints_colours(qapp):
    doc = _indexed()
    specs = []
    dialog = _dialog(doc, [
        _choice("Photo", _style(h=14, w=16)),
        _choice("Layer", snapshot_layer(doc, doc.layers[0])),
    ], specs)
    for name in ("colours", "strength"):
        assert not dialog.fields[name].isEnabled()
        assert TRUECOLOUR_ONLY_REASON in dialog.fields[name].toolTip()
    assert dialog.fields["patch_size"].isEnabled()
    _pick(dialog, "Photo")
    assert dialog.refusal.isVisibleTo(dialog) and dialog.refusal.text() == PALETTE_REASON
    assert not dialog._ok.isEnabled() and dialog.render() is None and specs[-1] is None
    dialog.accept()
    assert dialog.result() != QDialog.Accepted
    _pick(dialog, "Layer")
    assert dialog._ok.isEnabled() and not dialog.refusal.isVisibleTo(dialog)
    dialog.deleteLater()


def test_the_dialog_grows_when_a_refusal_appears(qapp):
    doc = _indexed()
    dialog = _dialog(doc, [_choice("Photo", _style(h=14, w=16))], [])
    dialog.show()
    qapp.processEvents()
    opened = dialog.height()
    _pick(dialog, "Photo")
    qapp.processEvents()
    layout = dialog.layout()
    assert dialog.refusal.isVisible()
    assert layout.totalHeightForWidth(dialog.width()) > opened, "the premise"
    assert dialog.height() >= layout.totalHeightForWidth(dialog.width())
    dialog.hide()
    dialog.deleteLater()


def test_the_dialog_grows_when_a_failed_load_says_why(qapp):
    def broken():
        raise OSError("the file went away while it was being read " * 3)

    dialog = _dialog(_rgba(_target_pixels()), [SourceChoice("Broken", broken)], [])
    dialog.show()
    qapp.processEvents()
    opened = dialog.height()
    _pick(dialog, "Broken")
    qapp.processEvents()
    layout = dialog.layout()
    assert dialog.refusal.isVisible() and "went away" in dialog.refusal.text()
    assert layout.totalHeightForWidth(dialog.width()) > opened, "the premise"
    assert dialog.height() >= layout.totalHeightForWidth(dialog.width())
    dialog.hide()
    dialog.deleteLater()


def test_a_failed_or_cancelled_load_keeps_the_earlier_source(qapp, monkeypatch):
    from daubed.ui import progress

    def broken():
        raise OSError("gone")

    specs = []
    dialog = _dialog(_rgba(_target_pixels()), [
        _choice("Rock", _style()), SourceChoice("Broken", broken), _choice("Moss", _style(seed=8)),
    ], specs)
    _pick(dialog, "Rock")
    held = dialog.render()
    _pick(dialog, "Broken")
    assert dialog.source.currentText() == "Rock" and "gone" in dialog.refusal.text()
    with monkeypatch.context() as patch:
        class Cancel:
            def report(self, *args):
                raise Cancelled
        patch.setattr(progress, "open_progress", lambda *a: nullcontext(Cancel()))
        _pick(dialog, "Moss")
    assert dialog.source.currentText() == "Rock" and dialog.render() is held
    # The next change settles the line again: the kept source still applies.
    dialog.fields["seed"].setValue(5)
    assert dialog._ok.isEnabled() and not dialog.refusal.isVisibleTo(dialog)
    dialog.deleteLater()


def test_preview_starts_off_only_above_the_patch_limit(qapp):
    small, large = _rgba(_target_pixels()), _rgba(np.zeros((400, 400, 4), dtype=np.uint8))
    defaults = Settings()
    counts = [
        estimate_blocks(doc.rect, defaults.patch_size, defaults.passes) for doc in (small, large)
    ]
    assert counts[0] <= PREVIEW_BLOCKS_LIMIT < counts[1]
    specs = []
    dialog = _dialog(small, [_choice("Rock", _style())], specs)
    assert dialog.preview_box.isChecked() and "Preview is off" not in dialog.estimate.text()
    dialog.deleteLater()

    dialog = _dialog(large, [_choice("Rock", _style())], specs)
    assert not dialog.preview_box.isChecked()
    assert f"About {counts[1]} patches" in dialog.estimate.text()
    assert "Preview is off" in dialog.estimate.text()
    _pick(dialog, "Rock")
    assert dialog._ok.isEnabled() and specs[-1] is None
    dialog.preview_box.setChecked(True)
    assert specs[-1].render is dialog.render() and "Preview is off" not in dialog.estimate.text()
    dialog.deleteLater()

    # A selection is what gets rebuilt, so it is what the estimate counts.
    large.selection = Selection.from_rect(Rect(10, 10, 16, 14))
    dialog = _dialog(large, [_choice("Rock", _style())], specs)
    assert dialog.preview_box.isChecked()
    dialog.deleteLater()


# The window.


def _adopt(window, doc):
    window._adopt_document(doc, None, append=True)
    return doc


def _style_doc():
    return _rgba(_style().rgba)


def _two_images(window):
    """A style image and then the target, which is left active. Returns the
    target and the style image's row label."""
    other = _adopt(window, _style_doc())
    doc = _adopt(
        window, _rgba(_target_pixels(), Layer(pixels=_target_pixels(seed=4), name="Other"))
    )
    assert window._document is doc
    name = window._docset.display_name(next(e for e in window._docset if e.document is other))
    return doc, name


def _effects_menu(window):
    return next(a.menu() for a in window.menuBar().actions() if a.text() == "Effe&cts")


def test_the_command_ships_unbound_in_the_effects_section():
    assert command_registry.by_id()[ACTION].label == "Style Transfer..."
    assert command_registry.default_for(ACTION) == ("", "")
    assert command_registry.section_of(ACTION) == "Effects"


def test_the_action_greys_with_reasons_and_refuses_direct_calls(window, monkeypatch):
    action = window._actions[ACTION]
    window._update_operation_actions()
    assert not action.isEnabled() and action.statusTip() == STYLE_TRANSFER_NEEDS_IMAGE
    monkeypatch.setattr(StyleTransferDialog, "exec_", lambda d: pytest.fail("opened"))
    window.style_transfer()

    # One image of one layer: nothing to take a style from.
    doc = _adopt(window, _rgba(_target_pixels()))
    window._update_operation_actions()
    assert not action.isEnabled() and action.statusTip() == STYLE_TRANSFER_NEEDS_SOURCE
    window.style_transfer()
    assert window.status_message == STYLE_TRANSFER_NEEDS_SOURCE
    assert not doc.history.undo_items()


def test_closing_the_only_other_image_greys_the_row_and_the_menu_resettles_it(window):
    action = window._actions[ACTION]
    other = _adopt(window, _style_doc())
    doc = _adopt(window, _rgba(_target_pixels()))
    window._update_operation_actions()
    assert action.isEnabled()
    index = next(i for i, entry in enumerate(window._docset) if entry.document is other)
    window.close_document(index)
    assert window._document is doc
    assert not action.isEnabled() and action.statusTip() == STYLE_TRANSFER_NEEDS_SOURCE
    # Whatever left the row stale, opening the menu settles it again.
    action.setEnabled(True)
    _effects_menu(window).aboutToShow.emit()
    assert not action.isEnabled() and action.statusTip() == STYLE_TRANSFER_NEEDS_SOURCE


def test_a_second_layer_is_source_enough_and_each_other_gate_names_itself(window, monkeypatch):
    action = window._actions[ACTION]
    monkeypatch.setattr(StyleTransferDialog, "exec_", lambda d: pytest.fail("opened"))
    doc = _adopt(
        window, _rgba(_target_pixels(), Layer(pixels=_target_pixels(seed=4), name="Other"))
    )
    window._update_operation_actions()
    assert action.isEnabled()

    with monkeypatch.context() as patch:
        patch.setattr(type(window.canvas), "tool_has_uncommitted_change", True)
        window._update_operation_actions()
        assert not action.isEnabled() and action.statusTip() == FINISH_CANVAS_EDIT
    window._update_operation_actions()
    assert action.isEnabled()

    window.start_macro_recording()
    assert not action.isEnabled() and action.statusTip() == STYLE_TRANSFER_NOT_RECORDED
    window.style_transfer()
    assert not window.macro_recorder.steps and not doc.history.undo_items()
    window.macro_recorder.stop()
    window._update_macro_actions()
    assert action.isEnabled()

    doc.active_layer.locked = True
    window._update_document_actions()
    assert not action.isEnabled() and "locked" in action.statusTip()
    doc.active_layer.locked = False
    doc.active_layer.visible = False
    window._update_document_actions()
    assert not action.isEnabled() and action.statusTip()


def test_accept_writes_one_undoable_item_and_leaves_repeat_alone(window, monkeypatch):
    doc, name = _two_images(window)
    before = doc.active_layer.pixels.copy()
    other = doc.layers[1].pixels.copy()
    window._last_effect = ("invert", {})
    window._update_repeat_effect_actions()
    repeat = window._actions["effects-repeat-last"].text()
    seen = {}

    def exec_(dialog):
        seen["labels"] = [dialog.source.itemText(i) for i in range(dialog.source.count())]
        assert not dialog._ok.isEnabled() and window.canvas.preview is None
        dialog.fields["patch_size"].setValue(6)
        _pick(dialog, name)
        assert isinstance(window.canvas.preview, WindowPreview)
        dialog.preview_box.setChecked(False)
        assert window.canvas.preview is None
        dialog.preview_box.setChecked(True)
        assert window.canvas.preview.render is dialog.render()
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(StyleTransferDialog, "exec_", exec_)
    window.style_transfer()
    assert seen["labels"] == [PROMPT, name, "Layer 1 of 2: Other"]
    assert window.canvas.preview is None
    visible = before[..., 3] > 0
    after = doc.active_layer.pixels.copy()
    offered = np.unique(_colour_keys(_style().rgba[..., :3]))
    assert np.isin(_colour_keys(after[..., :3][visible]), offered).all()
    np.testing.assert_array_equal(after[~visible], before[~visible])
    np.testing.assert_array_equal(doc.layers[1].pixels, other)
    assert [item.description for item in doc.history.undo_items()] == [DESCRIPTION]
    assert window._last_effect == ("invert", {})
    window._update_repeat_effect_actions()
    assert window._actions["effects-repeat-last"].text() == repeat
    window.undo()
    np.testing.assert_array_equal(doc.active_layer.pixels, before)

    # The next opening starts from those settings, and from no source.
    def reopened(dialog):
        seen["settings"] = dialog.settings()
        seen["source"] = dialog.source.currentText()
        seen["ok"] = dialog._ok.isEnabled()
        return QDialog.Rejected

    monkeypatch.setattr(StyleTransferDialog, "exec_", reopened)
    window.style_transfer()
    assert seen["settings"] == Settings(patch_size=6)
    assert seen["source"] == PROMPT and not seen["ok"]


def test_rejecting_with_a_live_preview_clears_it(window, monkeypatch):
    doc, name = _two_images(window)

    def exec_(dialog):
        _pick(dialog, name)
        assert window.canvas.preview is not None
        return QDialog.Rejected

    monkeypatch.setattr(StyleTransferDialog, "exec_", exec_)
    window.style_transfer()
    assert window.canvas.preview is None and not doc.history.undo_items()
    assert window._style_transfer_settings is None


@pytest.mark.parametrize(
    "ending", ["target", "document", "selection", "pixels", "pending", "before_write"],
)
def test_an_accept_into_a_changed_target_never_writes(window, monkeypatch, ending):
    from daubed.ui import progress

    doc, name = _two_images(window)
    before = doc.active_layer.pixels.copy()
    refreshed = []
    monkeypatch.setattr(window, "_after_history_change", lambda *a: refreshed.append(a))

    def exec_(dialog):
        dialog.fields["patch_size"].setValue(6)
        _pick(dialog, name)
        dialog.accept()
        if ending == "target":
            doc.active_index = 1
        elif ending == "document":
            _adopt(window, _style_doc())
        elif ending == "selection":
            doc.selection = Selection.from_rect(Rect(0, 0, 8, 8))
        elif ending == "pixels":
            # An edit that puts back the same bytes still moved the layer on.
            doc.active_layer.touch()
        elif ending == "pending":
            monkeypatch.setattr(type(window.canvas), "tool_has_uncommitted_change", True)
        return dialog.result()

    if ending == "before_write":
        class Invalidate:
            def report(self, done, total, note=""):
                if note == "Preparing edit":
                    doc.active_layer.locked = True

        monkeypatch.setattr(progress, "open_progress", lambda *a: nullcontext(Invalidate()))
    monkeypatch.setattr(StyleTransferDialog, "exec_", exec_)
    window.style_transfer()
    assert window.canvas.preview is None and not refreshed
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert window.status_message
    if ending in ("target", "document", "selection", "pixels"):
        assert window.status_message == STYLE_TRANSFER_CONTEXT_CHANGED


@pytest.mark.parametrize("preview", ["finished", "changed-after", "cancelled", "never-run"])
def test_apply_reuses_a_finished_preview_and_otherwise_quilts_exactly_once(
    window, monkeypatch, preview
):
    calls = _count_quilts(monkeypatch)
    doc, name = _two_images(window)
    before = doc.active_layer.pixels.copy()
    shown = []

    def exec_(dialog):
        dialog.fields["patch_size"].setValue(6)
        _pick(dialog, name)
        build = window.canvas.preview.render
        if preview == "cancelled":
            token = CancelToken()
            token.cancel()
            with cancel_scope(token), pytest.raises(Cancelled):
                build(doc.rect)
        elif preview != "never-run":
            shown.append(build(doc.rect))
        if preview == "changed-after":
            dialog.fields["seed"].setValue(2)
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(StyleTransferDialog, "exec_", exec_)
    window.style_transfer()
    during_the_dialog = {"finished": 1, "changed-after": 1, "cancelled": 1, "never-run": 0}[preview]
    at_apply = 0 if preview == "finished" else 1
    assert len(calls) == during_the_dialog + at_apply
    assert calls[-1] == (2 if preview == "changed-after" else 1)
    assert (doc.active_layer.pixels != before).any()
    if preview == "finished":
        np.testing.assert_array_equal(doc.active_layer.pixels, shown[0])
