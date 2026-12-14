"""Synthesise Texture on documents, headless.

The quilt itself is pinned by `tests/test_texture_synthesis.py`'s scalar
oracle. This file is about what the document side adds: what the sample is,
what refuses, and the new document the result becomes.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from daubed.core.color_profile import ColorProfile
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.core.resolution import Resolution, ResolutionUnit
from daubed.core.selection import Selection
from daubed.ops import texture_synthesis as op
from daubed.ops.texture_synthesis import (
    NO_PATCH_REASON,
    NO_SAMPLE_REASON,
    SAMPLE_TOO_LARGE_REASON,
    TILE_NONE,
    Settings,
    layout_refusal,
    patch_refusal,
    sample_from,
    synthesis_refusal,
    synthesise_document,
)

QUICK = Settings(width=24, height=20, patch_size=8)


def _palette():
    """Index 5 transparent, not 0, and 2 duplicating 3's colour."""
    entries = np.array([
        [10, 40, 90, 255], [200, 190, 60, 255], [90, 52, 11, 255], [90, 52, 11, 255],
        [240, 240, 230, 255], [200, 10, 10, 0], [3, 4, 5, 255], [120, 128, 7, 255],
    ], dtype=np.uint8)
    return Palette(entries, trns_length=6)


def _indexed(h=20, w=24):
    rng = np.random.default_rng(1)
    pixels = np.array([2, 3, 4, 6], dtype=np.uint8)[rng.integers(0, 4, size=(h, w))]
    pixels[:, :2] = 5
    return Document(size=Size(w, h), kind=PixelKind.INDEX8, palette=_palette(),
                    layers=[Layer(pixels=pixels, name="Sample")], save_bit_depth=4,
                    resolution=Resolution(Fraction(72), Fraction(72), ResolutionUnit.INCH),
                    color_profile=ColorProfile(gamma=55555))


def _truecolour(h=20, w=24, seed=2):
    rgba = np.random.default_rng(seed).integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=rgba, name="Sample")]
    )


def test_indexed_in_indexed_out_on_the_same_palette_with_only_sample_indices():
    doc = _indexed()
    result = synthesise_document(doc, QUICK)
    assert result.kind is PixelKind.INDEX8
    assert result.palette is doc.palette
    assert result.size == Size(24, 20)
    assert len(result.layers) == 1
    assert result.offsets is None
    assert result.save_bit_depth == doc.save_bit_depth
    assert result.resolution == doc.resolution
    assert result.color_profile == doc.color_profile
    assert set(np.unique(result.layers[0].pixels).tolist()) <= {2, 3, 4, 6}


def test_truecolour_copies_rgba_including_partial_alpha():
    doc = _truecolour()
    doc.layers[0].pixels[:, :, 3] = 128
    result = synthesise_document(doc, QUICK)
    out = result.layers[0].pixels
    assert out.shape == (20, 24, 4)
    sample = {tuple(p) for p in doc.layers[0].pixels.reshape(-1, 4).tolist()}
    assert {tuple(p) for p in out.reshape(-1, 4).tolist()} <= sample


def test_the_source_document_is_read_and_never_edited():
    doc = _indexed()
    doc.selection = Selection.from_rect(Rect(2, 0, 20, 20))
    before = doc.layers[0].pixels.copy()
    synthesise_document(doc, QUICK)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert doc.layers[0].revision == 0


def test_pixels_outside_the_selection_never_appear():
    doc = _truecolour(30, 30)
    marker = (1, 2, 3, 255)
    doc.layers[0].pixels[:, 15:] = marker
    doc.selection = Selection.from_rect(Rect(0, 0, 15, 30))
    sample = sample_from(doc)
    assert sample.size == Size(15, 30)
    out = synthesise_document(doc, QUICK).layers[0].pixels
    assert not (out == marker).all(axis=2).any()


def test_a_feathered_selection_counts_any_coverage():
    doc = _truecolour(30, 30)
    coverage = np.zeros((30, 30), dtype=np.uint8)
    coverage[5:25, 4:20] = 1
    doc.selection = Selection.from_coverage(doc.rect, coverage)
    assert sample_from(doc).size == Size(16, 20)


def test_the_sample_is_cropped_to_what_is_visible():
    doc = _indexed()
    sample = sample_from(doc)
    assert sample.size == Size(22, 20)
    assert sample.valid.all()
    assert sample.pixels.shape == (20, 22, 1)
    np.testing.assert_array_equal(
        sample.scoring, doc.palette.lut_straight[sample.pixels[:, :, 0]][:, :, :3]
    )


def test_a_fully_transparent_layer_is_refused():
    doc = _indexed()
    doc.layers[0].pixels[:] = 5
    assert synthesis_refusal(doc) == NO_SAMPLE_REASON
    with pytest.raises(ValueError, match=NO_SAMPLE_REASON):
        synthesise_document(doc, QUICK)


@pytest.mark.parametrize("state", ["locked", "visible"])
def test_a_locked_or_hidden_layer_is_still_a_sample(state):
    doc = _indexed()
    setattr(doc.layers[0], state, state == "locked")
    assert synthesis_refusal(doc) == ""
    assert synthesise_document(doc, QUICK).size == Size(24, 20)


def test_a_selected_group_is_refused():
    group = LayerGroup(next_uid(), "Bricks")
    doc = _indexed()
    doc.layers[0].group_uid = group.uid
    doc.layer_groups = (group,)
    doc.active_group = group.uid
    assert "layer group" in synthesis_refusal(doc)
    doc.active_group = None
    assert synthesis_refusal(doc) == ""


@pytest.mark.parametrize("side, refused", [(256, False), (257, True)])
def test_the_sample_cap(side, refused):
    doc = _truecolour(side, 20)
    assert (synthesis_refusal(doc) == SAMPLE_TOO_LARGE_REASON) is refused
    # A selection inside the cap is accepted from the same layer.
    doc.selection = Selection.from_rect(Rect(0, 0, 20, 100))
    assert synthesis_refusal(doc) == ""


def test_a_sample_with_no_whole_patch_names_patch_size():
    doc = _truecolour()
    doc.selection = Selection.from_rect(Rect(0, 0, 7, 20))
    sample = sample_from(doc)
    assert patch_refusal(sample, 8) == NO_PATCH_REASON
    assert "Patch size" in NO_PATCH_REASON
    with pytest.raises(ValueError, match="Patch size"):
        synthesise_document(doc, QUICK)


def test_a_layout_too_small_to_tile_names_the_axis_and_patch_and_untiled_is_fine():
    tight = Settings(width=16, height=64, patch_size=16)
    reason = layout_refusal(tight)
    assert reason.startswith("Width 16") and "Patch size" in reason and "Tile on" in reason
    assert layout_refusal(Settings(width=64, height=16, patch_size=16)).startswith("Height 16")
    assert layout_refusal(Settings(width=16, height=16, patch_size=16, tile=TILE_NONE)) == ""
    doc = _truecolour(40, 40)
    with pytest.raises(ValueError, match="Width 16"):
        synthesise_document(doc, tight)


def test_settings_clamp_and_default():
    settings = op.settings_from({"width": 5000, "patch_size": 1, "tile": "nonsense"})
    assert settings.width == 1024 and settings.patch_size == 8 and settings.tile == op.TILE_BOTH
    assert op.settings_from({}) == Settings()


def test_the_estimate_counts_blocks_times_candidates():
    doc = _truecolour()
    sample = sample_from(doc)
    work, seconds = op.estimate(sample, QUICK)
    assert work == op.estimate_blocks(20, 24, 8, True, True) * (24 - 7) * (20 - 7)
    assert seconds > 0
