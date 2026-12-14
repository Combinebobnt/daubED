"""Colour to Alpha: unmix exactness, thresholds, alpha handling and the command seams."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.flatten import flatten_rgba
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS
from daubed.core.selection import Selection
from daubed.core.unmix import (
    key_opacity,
    masked_alpha,
    quantise_opacity,
    recover_colour,
    remap_opacity,
)
from daubed.ops.colour_to_alpha import ColourToAlphaOperation, _operation_kernel
from daubed.ops.macro import Macro, MacroStep, replay

MID_KEY = (37, 140, 201)


def _rgba(pixels):
    pixels = np.array(pixels, dtype=np.uint8, copy=True)
    h, w = pixels.shape[:2]
    return Document(size=Size(w, h), kind=PixelKind.RGBA8,
                    layers=[Layer(pixels=pixels, name="Target")], active_index=0)


def _reference_opacity(p, c):
    """Float64 per-pixel reference, written out channel by channel."""
    best = 0.0
    for pi, ci in zip(p, c):
        if pi > ci:
            best = max(best, (pi - ci) / (255.0 - ci))
        elif pi < ci:
            best = max(best, (ci - pi) / ci)
    return best


def _unmix(pixels, key, **values):
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    h, w = pixels.shape[:2]
    kernel = _operation_kernel({"key_colour": (*key, 255), **values})
    return kernel(pixels, Rect(0, 0, w, h))


def _recomposite(result, key):
    h, w = result.shape[:2]
    under = np.empty_like(result)
    under[...] = (*key, 255)
    return flatten_rgba([Layer(pixels=under, name="Key"), Layer(pixels=result, name="Unmixed")],
                        Size(w, h))


@pytest.mark.parametrize(("pixel", "key", "expected"), [
    ((178, 178, 178), (255, 255, 255), (0, 0, 0, 77)),
    ((255, 255, 255), (255, 255, 255), (255, 255, 255, 0)),
    ((0, 0, 0), (255, 255, 255), (0, 0, 0, 255)),
    ((255, 0, 0), (0, 0, 0), (255, 0, 0, 255)),
])
def test_literal_unmix_matches_the_float_reference(pixel, key, expected):
    result = _unmix([[(*pixel, 255)]], key)
    assert tuple(result[0, 0]) == expected
    a = _reference_opacity(pixel, key)
    assert result[0, 0, 3] == int(np.ceil(255 * a - 1e-9))
    assert key_opacity(np.array(pixel), key) == pytest.approx(a)


def test_remap_opacity_edges_and_crossed_thresholds():
    a = np.array([0.0, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0])
    np.testing.assert_array_equal(remap_opacity(a, 0.0, 1.0), a)
    np.testing.assert_allclose(remap_opacity(a, 0.3, 0.6), [0, 0, 0, 0.5, 1, 1, 1])
    np.testing.assert_array_equal(remap_opacity(a, 0.5, 0.5), [0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(remap_opacity(a, 0.7, 0.4), [0, 0, 0, 0, 0, 1, 1])


def test_every_colour_recomposites_exactly_over_a_mid_tone_key():
    # All 2**24 colours in 256-row bands, so peak memory stays in tens of MB.
    values = np.arange(1 << 24, dtype=np.uint32).reshape(4096, 4096)
    failures = 0
    for top in range(0, 4096, 256):
        band = values[top:top + 256]
        original = np.empty(band.shape + (4,), dtype=np.uint8)
        original[..., 0] = band >> 16
        original[..., 1] = (band >> 8) & 255
        original[..., 2] = band & 255
        original[..., 3] = 255
        result = _unmix(original, MID_KEY)
        failures += int(np.any(_recomposite(result, MID_KEY) != original, axis=-1).sum())
    assert failures == 0


@pytest.mark.parametrize("key", [(0, 0, 0), (255, 255, 255)])
def test_a_seeded_colour_sample_recomposites_exactly_over_black_and_white(key):
    rng = np.random.default_rng(429)
    original = rng.integers(0, 256, size=(1024, 1024, 4), dtype=np.uint8)
    original[..., 3] = 255
    np.testing.assert_array_equal(_recomposite(_unmix(original, key), key), original)


def test_existing_alpha_is_multiplied_and_hidden_pixels_are_untouched():
    result = _unmix([[(128, 128, 128, 128), (200, 120, 40, 0)]], (0, 0, 0))
    assert tuple(result[0, 0]) == (255, 255, 255, 64)
    assert tuple(result[0, 1]) == (200, 120, 40, 0)


def test_masked_alpha_widens_uint8_operands_itself():
    full = np.array([255], dtype=np.uint8)
    assert masked_alpha(full, full)[0] == 255


def test_a_result_at_zero_alpha_keeps_its_colour():
    result = _unmix([[(10, 12, 8, 255)]], (0, 0, 0), transparent_below=10)
    assert tuple(result[0, 0]) == (10, 12, 8, 0)


def test_default_thresholds_equal_the_exact_path():
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, 256, size=(64, 64, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    a = key_opacity(pixels[..., :3], MID_KEY)
    alpha8 = quantise_opacity(a)
    exact = pixels.copy()
    partial = (alpha8 > 0) & (alpha8 < 255)
    exact[partial, :3] = recover_colour(pixels[partial, :3], MID_KEY, alpha8[partial] / 255.0)
    exact[..., 3] = alpha8
    np.testing.assert_array_equal(_unmix(pixels, MID_KEY), exact)


@pytest.mark.parametrize("key", [MID_KEY, (0, 0, 0), (255, 255, 255)])
def test_lowering_opaque_at_or_above_still_recomposites_exactly(key):
    # The remap only raises opacity there, so the recovered colour never clips.
    rng = np.random.default_rng(11)
    original = rng.integers(0, 256, size=(256, 256, 4), dtype=np.uint8)
    original[..., 3] = 255
    for high in (60, 90):
        result = _unmix(original, key, opaque_above=high)
        np.testing.assert_array_equal(_recomposite(result, key), original)


def test_thresholds_make_near_solid_pixels_solid_and_near_key_pixels_clear():
    # Over black, (204, 0, 0) is a = 0.8, (20, 0, 0) is a ~ 0.078.
    pixels = [[(204, 0, 0, 255), (20, 0, 0, 255), (102, 0, 0, 255)]]
    result = _unmix(pixels, (0, 0, 0), transparent_below=10, opaque_above=60)
    assert tuple(result[0, 0]) == (204, 0, 0, 255)
    assert tuple(result[0, 1]) == (20, 0, 0, 0)
    assert 0 < result[0, 2, 3] < 255
    crossed = _unmix(pixels, (0, 0, 0), transparent_below=50, opaque_above=20)
    assert sorted(set(crossed[0, :, 3].tolist())) == [0, 255]


def test_indexed_documents_are_refused_with_the_reason():
    doc = Document(
        size=Size(1, 1),
        kind=PixelKind.INDEX8,
        palette=Palette(np.array([[0, 0, 0, 255]], dtype=np.uint8)),
        layers=[Layer(pixels=np.zeros((1, 1), dtype=np.uint8), name="I")],
        active_index=0,
    )
    op = ColourToAlphaOperation()
    reason = op.can_run(doc).reason
    assert "indexed image cannot hold" in reason and "Colour to Transparency" in reason
    assert op.preview_window({}, doc) is None
    assert not op.apply(doc, {}, NULL_PROGRESS)
    assert not doc.history.undo_items()


def test_hard_selection_narrows_and_preview_equals_apply():
    row = [(200, 120, 40, 255), (30, 30, 30, 255), (255, 0, 0, 255), (90, 90, 90, 128)]
    doc = _rgba([row, row, row])
    doc.selection = Selection.from_rect(Rect(1, 0, 3, 2))
    op = ColourToAlphaOperation()
    render = op.preview_window({}, doc)
    preview = render(doc.rect)
    odd = render(Rect(1, 1, 3, 2))
    assert op.is_pointwise_window({}, doc)
    stepped = render(doc.rect, step=2)
    assert op.apply(doc, {}, NULL_PROGRESS)
    after = doc.active_layer.pixels
    np.testing.assert_array_equal(preview, after)
    np.testing.assert_array_equal(odd, after[1:3, 1:4])
    np.testing.assert_array_equal(stepped, after[::2, ::2])
    np.testing.assert_array_equal(after[2], row)
    np.testing.assert_array_equal(after[:, 0], [row[0]] * 3)
    assert tuple(after[0, 1]) == (255, 255, 255, 30)


def test_feathered_selection_blends_through_coverage():
    doc = _rgba([[(128, 128, 128, 255)] * 3])
    doc.selection = Selection.from_coverage(
        Rect(0, 0, 3, 1), np.array([[255, 128, 0]], dtype=np.uint8)
    )
    assert ColourToAlphaOperation().apply(doc, {}, NULL_PROGRESS)
    alpha = doc.active_layer.pixels[0, :, 3]
    assert alpha[0] == 128 and alpha[2] == 255 and 128 < alpha[1] < 255


def test_one_undo_step_and_no_op_records_nothing():
    source = [[(128, 64, 32, 255), (5, 5, 5, 255)]]
    doc = _rgba(source)
    op = ColourToAlphaOperation()
    assert op.apply(doc, {}, NULL_PROGRESS)
    after = doc.active_layer.pixels.copy()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, after)

    clear = _rgba([[(9, 9, 9, 0)]])
    assert not op.apply(clear, {}, NULL_PROGRESS)
    assert not clear.history.undo_items()
    solid = _rgba([[(255, 0, 0, 255), (0, 255, 255, 200)]])
    assert not op.apply(solid, {}, NULL_PROGRESS)
    assert not solid.history.undo_items()


def test_macro_replay_runs_the_same_unmix():
    values = {"key_colour": (255, 255, 255, 255), "transparent_below": 0, "opaque_above": 100}
    doc = _rgba([[(178, 178, 178, 255)]])
    macro = Macro(name="c2a", title="C2A", steps=(MacroStep("colour_to_alpha", values),))
    outcome = replay(macro, doc, {"colour_to_alpha": ColourToAlphaOperation})
    assert outcome.refused_at is None
    assert tuple(doc.active_layer.pixels[0, 0]) == (0, 0, 0, 77)
