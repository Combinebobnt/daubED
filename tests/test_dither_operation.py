"""Dither's document, preview and transaction contracts."""

import numpy as np
import pytest
from ops_fixtures import indexed_doc

from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history.snapshot import MultiSnapshotItem
from daubed.core.history.stack import HistoryStack
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import LayersPreview, preview_for, previewed_window
from daubed.core.progress import (
    NULL_PROGRESS,
    Cancelled,
    CancelToken,
    RecordingProgress,
    cancel_scope,
)
from daubed.core.selection import Selection
from daubed.io.formats import load_any, save_any
from daubed.ops.dither import DitherOperation, palette_colours
from daubed.ops.over_layers import LayersOutcome, apply_over_layers, layers_refusal
from daubed.ops.provenance import extract


def _doc(*, count=1, size=Size(28, 23)):
    layers = []
    for n in range(count):
        arrays = np.random.default_rng(n).integers(0, 256, (size.h, size.w, 4), dtype=np.uint8)
        layers.append(Layer(arrays, name=f"L{n}"))
    return Document(size, PixelKind.RGBA8, layers, offsets=Point(-19, 56), active_index=count - 1)


def _batch(doc, values, progress=NULL_PROGRESS):
    return apply_over_layers(
        DitherOperation(), doc, range(len(doc.layers)), values,
        progress=progress, describe=lambda count: f"Dither ({count} layers)",
    )


@pytest.mark.parametrize("method,strength", [
    ("bayer2", 100), ("bayer4", 100), ("bayer8", 100), ("blue_noise", 100),
    ("dots", 100), ("lines", 100), ("atkinson", 0),
])
@pytest.mark.parametrize("feathered", [False, True])
def test_pointwise_window_samples_the_same_phase_and_selection_as_commit(
    method, strength, feathered
):
    doc = _doc()
    bounds = Rect(5, 3, 19, 17)
    coverage = np.resize(np.array([0, 255, 173, 255, 0], dtype=np.uint8), (bounds.h, bounds.w))
    doc.selection = (Selection.from_coverage(bounds, coverage) if feathered
                     else Selection.from_mask(bounds, coverage > 0))
    values = dict(method=method, strength=strength, levels=2, period=7, angle=32, alpha="binary")
    op = DitherOperation()
    spec = preview_for(op, values, doc)
    assert spec.pointwise
    windows = (Rect(1, 2, 23, 19), Rect(8, 4, 14, 15), Rect(2, 0, 4, 4))
    reads = [(win, step, spec.render(win, step=step).copy())
             for win in windows for step in (1, 3, 7)]
    left = spec.render(Rect(0, 0, 13, doc.size.h)).copy()
    right = spec.render(Rect(13, 0, doc.size.w - 13, doc.size.h)).copy()
    assert op.apply(doc, values, NULL_PROGRESS)
    actual = doc.active_layer.pixels
    np.testing.assert_array_equal(np.concatenate((left, right), axis=1), actual)
    for win, step, pixels in reads:
        np.testing.assert_array_equal(pixels, actual[win.slices()][::step, ::step])


def test_bayer_phase_is_absolute_in_preview_and_commit_not_just_consistent():
    doc = _doc(size=Size(4, 3))
    doc.active_layer.pixels[:] = (128, 128, 128, 255)
    doc.selection = Selection.from_rect(Rect(1, 0, 2, 2))
    op = DitherOperation()
    values = {"method": "bayer2", "levels": 2}
    crop = Rect(1, 0, 2, 2)
    expected = [[0, 255], [255, 0]]
    np.testing.assert_array_equal(preview_for(op, values, doc).render(crop)[:, :, 0], expected)
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels[crop.slices()][:, :, 0], expected)


def test_pointwise_executes_only_the_sample_grid(monkeypatch):
    from daubed.core import dither

    doc = _doc()
    doc.selection = Selection.from_rect(Rect(5, 3, 19, 17))
    spec = preview_for(DitherOperation(), {}, doc)
    counts = []
    real = dither.dither_rgba

    def record(src, *args, **kwargs):
        counts.append((src.shape, kwargs["x"], kwargs["y"], kwargs["step"]))
        return real(src, *args, **kwargs)

    monkeypatch.setattr(dither, "dither_rgba", record)
    spec.render(doc.rect, step=4)
    assert counts == [((4, 4, 4), 8, 4, 4)]


def test_large_diffusion_is_opt_in_but_preview_can_run_and_survives_value_changes(
    qapp, monkeypatch
):
    from daubed.ops import dither
    from daubed.ui.dither_dialog import DitherDialog

    monkeypatch.setattr(dither, "_OPT_IN_DIFFUSION_PIXELS", 400)
    doc = _doc()
    op = DitherOperation()
    pushed = []
    dialog = DitherDialog(op, doc, preview=pushed.append)
    assert dialog.preview_box.isChecked() and pushed[-1].pointwise
    dialog._apply_preset({"method": "floyd-steinberg"})
    assert not dialog.preview_box.isChecked() and pushed[-1] is None
    assert "full selection or layer" in dialog.preview_box.toolTip()
    dialog.preview_box.setChecked(True)
    assert not pushed[-1].pointwise
    dialog._apply_preset({"levels": 3})
    assert dialog.preview_box.isChecked() and not pushed[-1].pointwise
    dialog._apply_preset({"strength": 0})
    assert dialog.preview_box.isChecked() and pushed[-1].pointwise
    assert not dialog.preview_box.toolTip()
    doc.selection = Selection.from_rect(Rect(4, 3, 13, 12))
    dialog._apply_preset({"strength": 100})
    assert dialog.preview_box.isChecked() and not pushed[-1].pointwise
    dialog.deleteLater()


def test_diffusion_reads_left_predecessor_and_caches_once_after_success(monkeypatch):
    from daubed.core import dither

    doc = _doc(size=Size(4, 1))
    doc.active_layer.pixels[0] = [(90, 90, 90, 255), (100, 100, 100, 255),
                                  (90, 90, 90, 255), (65, 65, 65, 255)]
    doc.selection = Selection.from_rect(Rect(1, 0, 2, 1))
    values = {"levels": 2, "method": "floyd-steinberg"}
    op = DitherOperation()
    real = dither.dither_rgba
    calls = []
    token = CancelToken()

    def record(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append(result.shape)
        if len(calls) == 1:
            token.cancel()  # finished cooking, but stale before publication
        return result

    monkeypatch.setattr(dither, "dither_rgba", record)
    spec = preview_for(op, values, doc)
    assert not spec.pointwise
    assert calls == []
    with cancel_scope(token), pytest.raises(Cancelled):
        spec.render(Rect(2, 0, 1, 1))
    assert tuple(spec.render(Rect(2, 0, 1, 1))[0, 0]) == (255, 255, 255, 255)
    preview = spec.render(doc.rect)
    np.testing.assert_array_equal(previewed_window(doc, spec, doc.rect, step=2), preview[::2, ::2])
    assert calls == [(1, 2, 4), (1, 2, 4)]
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, preview)


def test_feather_blends_from_original_premultiplied_including_transparent_candidate():
    doc = _doc(size=Size(3, 1))
    doc.active_layer.pixels[0] = [(231, 77, 33, 120), (210, 60, 120, 141), (211, 44, 12, 0)]
    doc.selection = Selection.from_coverage(doc.rect, np.array([[128, 128, 128]], dtype=np.uint8))
    op = DitherOperation()
    values = dict(method="bayer2", target="two", colour_a=(4, 10, 20, 255),
                  colour_b=(4, 10, 20, 255), strength=0, alpha="binary")
    # Alpha 120 drops, so its RGB still comes only from the source; alpha 141
    # rises to opaque and the blend weights its new RGB by that higher alpha.
    expected = [[(231, 77, 33, 60), (77, 28, 55, 198), (211, 44, 12, 0)]]
    np.testing.assert_array_equal(preview_for(op, values, doc).render(doc.rect), expected)
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_multilayer_frame_previews_match_one_atomic_undo_item_even_over_budget():
    doc = _doc(count=3)
    doc.selection = Selection.from_rect(Rect(3, 5, 22, 11))
    doc.history = HistoryStack(max_items=1, max_bytes=1)
    before = [layer.pixels.copy() for layer in doc.layers]
    active = doc.active_index
    values = {"method": "atkinson", "levels": 7}
    spec = preview_for(DitherOperation(), values, doc, layers=range(3))
    assert isinstance(spec, LayersPreview)
    frames = [previewed_window(doc, spec, doc.rect, frame=layer.uid).copy() for layer in doc.layers]
    progress = RecordingProgress()
    assert _batch(doc, values, progress) == LayersOutcome(3, 0)
    counts = [done for done, total, _note in progress.calls if total == 3000]
    assert counts == sorted(counts) and counts[0] == 0 and counts[-1] == 3000
    (item,) = doc.history.undo_items()
    assert isinstance(item, MultiSnapshotItem) and item.description == "Dither (3 layers)"
    assert item.provenance.step.operation == "dither" and len(extract(doc.history)) == 1
    assert doc.active_index == active
    for layer, expected in zip(doc.layers, frames, strict=True):
        np.testing.assert_array_equal(layer.pixels, expected)
    doc.history.undo(doc)
    for layer, expected in zip(doc.layers, before, strict=True):
        np.testing.assert_array_equal(layer.pixels, expected)
    doc.history.redo(doc)
    for layer, expected in zip(doc.layers, frames, strict=True):
        np.testing.assert_array_equal(layer.pixels, expected)


@pytest.mark.parametrize("when", ["third layer", "publication"])
def test_cancel_after_preparing_members_keeps_pixels_revisions_and_original_redo(when):
    doc = _doc(count=3)
    op = DitherOperation()
    assert op.apply(doc, {}, NULL_PROGRESS)
    doc.history.undo(doc)
    (redo,) = doc.history.redo_items()
    before = [layer.pixels.copy() for layer in doc.layers]
    revisions = [layer.revision for layer in doc.layers]
    active, doc_revision = doc.active_index, doc.revision

    class Reporter:
        def report(self, done, total, note=""):
            if (when == "third layer" and note.startswith("Layer 3")) or done == total:
                raise Cancelled

    with pytest.raises(Cancelled):
        _batch(doc, {}, Reporter())
    assert not doc.history.undo_items()
    assert doc.history.redo_items()[0] is redo
    assert doc.active_index == active and doc.revision == doc_revision
    assert [layer.revision for layer in doc.layers] == revisions
    for layer, expected in zip(doc.layers, before, strict=True):
        np.testing.assert_array_equal(layer.pixels, expected)


def test_noop_hidden_locked_indexed_and_invalid_targets_do_not_write():
    op = DitherOperation()
    doc = _doc(count=2)
    doc.active_layer.pixels[:, :, 3] = 0
    assert not op.apply(doc, {"alpha": "binary"}, NULL_PROGRESS)
    assert doc.active_layer.revision == 0 and not doc.history.can_undo
    doc.layers[0].locked = True
    with pytest.raises(ValueError, match="locked"):
        _batch(doc, {})
    doc.layers[0].locked = False
    doc.layers[0].visible = False
    with pytest.raises(ValueError, match="hidden"):
        _batch(doc, {})
    indexed = indexed_doc()
    assert not op.can_open(indexed).enabled
    with pytest.raises(ValueError, match="truecolour"):
        op.apply(indexed, {}, NULL_PROGRESS)
    op.set_option("target", "former")
    assert not op.can_run(doc).enabled and op.can_open(doc).enabled
    assert layers_refusal(op, doc, [1], opening=True) == ""
    assert "former" in layers_refusal(op, doc, [1])
    for values in ({"target": "former"}, {"target": "loaded", "palette": [(256, 0, 0)]}):
        assert preview_for(op, values, doc) is None
        with pytest.raises(ValueError):
            op.apply(doc, values, NULL_PROGRESS)


@pytest.mark.parametrize("suffix, count", [(".png", 1), (".daub", 2)])
def test_saved_dither_stays_truecolour_with_offsets_alpha_and_layer_names(tmp_path, suffix, count):
    doc = _doc(count=count)
    palette = Palette(
        np.array([[1, 2, 3, 0], [50, 60, 70, 120], [50, 60, 70, 255]], dtype=np.uint8)
    )
    assert palette_colours(palette) == ((50, 60, 70),)
    doc.former_palette = palette
    doc.selection = Selection.from_rect(Rect(3, 2, 11, 12))
    before = [layer.pixels.copy() for layer in doc.layers]
    assert _batch(doc, {"target": "former"}).changed == count
    assert doc.palette is None and doc.former_palette is palette
    for layer, old in zip(doc.layers, before, strict=True):
        np.testing.assert_array_equal(layer.pixels[:, :, 3], old[:, :, 3])
        assert tuple(layer.pixels[2, 3, :3]) == (50, 60, 70)
        np.testing.assert_array_equal(layer.pixels[0], old[0])
    path = tmp_path / ("dithered" + suffix)
    save_any(doc, path)
    loaded = load_any(path)
    assert loaded.kind == PixelKind.RGBA8 and loaded.palette is None
    assert loaded.offsets == doc.offsets and len(loaded.layers) == count
    for got, want in zip(loaded.layers, doc.layers, strict=True):
        if suffix == ".daub":
            assert got.name == want.name
        np.testing.assert_array_equal(got.pixels, want.pixels)
