"""Premultiplication, texture addressing, and lazy cache lifetime."""

import gc
import weakref

import numpy as np
import pytest

from daubed.core import footprint
from daubed.core.edges import EdgeBehaviour, remap_axis
from daubed.core.geometry import Rect
from daubed.core.progress import Cancelled, CancelToken, cancel_scope
from daubed.core.warp import _accumulate, _straight_bytes
from daubed.ops.vanishing_point import VanishingPointOperation
from tests.test_warp import _document


@pytest.fixture(autouse=True)
def fresh_cache():
    footprint.drop_pyramid_cache()
    yield
    footprint.drop_pyramid_cache()


@pytest.mark.parametrize("edge", list(EdgeBehaviour))
@pytest.mark.parametrize("shape", [(3, 5), (7, 1), (4, 4)])
def test_pyramid_matches_scalar_premultiplied_boxes_and_padding(edge, shape):
    src = np.arange(4*np.prod(shape), dtype=np.uint8).reshape(*shape, 4)
    src[0, 0] = (55, 44, 253, 0)
    pyramid = footprint.pyramid_for(src, 0, edge)
    base, *levels = pyramid.through(src, pyramid.top)
    assert base is src and levels[-1].shape == (1, 1, 4)
    premul = src.astype(np.float64)
    premul[..., :3] *= premul[..., 3:]
    for level in levels:
        h, w = premul.shape[:2]
        assert level.shape == ((h + 1) // 2, (w + 1) // 2, 4)
        expected = np.zeros(level.shape)
        for y, x in np.ndindex(level.shape[:2]):
            for dy, dx in np.ndindex(2, 2):
                iy, vy = remap_axis(2*y + dy, h, edge)
                ix, vx = remap_axis(2*x + dx, w, edge)
                if vy is None or (vy and vx):
                    expected[y, x] += premul[iy, ix] / 4
        if level.shape == (1, 1, 4) and edge is EdgeBehaviour.WRAP:
            full = src.astype(np.float64)
            full[..., :3] *= full[..., 3:]
            expected[0, 0] = full.mean(axis=(0, 1))
        np.testing.assert_array_equal(level, expected.astype(np.float32))
        assert level.dtype == np.float32 and not level.flags.writeable
        premul = expected


@pytest.mark.parametrize("edge", list(EdgeBehaviour))
def test_identity_footprints_match_bilinear_including_edges(edge):
    source = np.random.default_rng(419).integers(0, 256, (9, 13, 4), dtype=np.uint8)
    u, v = np.meshgrid(np.linspace(-4, 16, 14), np.linspace(-3, 12, 12))
    pyramid = footprint.pyramid_for(source, 0, edge)
    expected = np.zeros((*u.shape, 4))
    _accumulate(source, u, v, edge, expected, 1)
    result = footprint.sample_footprint(source, pyramid, u, v, (1, 0), (0, 1), edge, True, 0)
    np.testing.assert_array_equal(result, _straight_bytes(expected))


def test_wrap_repeats_without_phase_drift_on_odd_source():
    src = np.random.default_rng(419).integers(0, 256, (9, 13, 4), dtype=np.uint8)
    edge = EdgeBehaviour.WRAP
    pyramid = footprint.pyramid_for(src, 0, edge)
    phase = np.array([0, 1, 2, -9])
    for size in (1, 9, 1024):
        result = footprint.sample_footprint(src, pyramid, 2.25 + phase*13, 7.75 + phase*9,
                                            (size, 0), (0, size), edge, True, 0)
        assert np.all(result == result[0])


def test_odd_wrap_horizon_uses_the_mean_of_real_pixels():
    src = np.zeros((3, 16, 4), np.uint8)
    src[..., 3] = 255
    src[0, :, :3] = 255
    op = VanishingPointOperation()
    doc = _document(src.transpose(1, 0, 2).copy())
    result = op.preview_window(dict(vanish_y=0), doc)(doc.rect)
    assert np.all(result[0] == (85, 85, 85, 255))


def test_transparent_keeps_footprint_coverage_at_the_top_lod():
    src = np.full((8, 8, 4), 255, np.uint8)
    edge = EdgeBehaviour.TRANSPARENT
    pyramid = footprint.pyramid_for(src, 0, edge)
    size = np.array([79.9, 80, 80.1])
    rgba = footprint.sample_footprint(src, pyramid, np.full(3, 4), 4,
                                     (size, 0), (0, 1), edge, True, 0)
    assert rgba[:, 3].max() < 40
    assert np.ptp(rgba[:, 3]) <= 1


def test_constant_wrap_and_hidden_rgb_do_not_tint_filtered_results():
    op = VanishingPointOperation()
    source = np.full((31, 39, 4), (17, 75, 201, 157), np.uint8)
    doc = _document(source)
    output = op.preview_window(dict(vanish_y=0), doc)(doc.rect)
    np.testing.assert_array_equal(output, source)
    doc.active_layer.pixels[::2, ::2] = (255, 255, 0, 0)
    doc.active_layer.touch()
    output = op.preview_window(dict(vanish_y=0), doc)(doc.rect)
    visible = output[..., 3] != 0
    assert np.any(visible & (output[..., 3] != 157))
    assert np.all(output[visible, :3] == (17, 75, 201))


def test_cache_is_lazy_and_keys_on_source_revision_edge_and_drop():
    source = np.full((128, 128, 4), (50, 80, 100, 255), np.uint8)
    doc = _document(source)
    op = VanishingPointOperation()
    before = footprint.levels_built
    op.preview_window(dict(vanish_y=0, far_edge=1), doc)(Rect(62, 127, 5, 1))
    assert footprint.levels_built == before
    region = Rect(8, 0, 108, 1)
    first = op.preview_window(dict(vanish_y=0), doc)(region)
    assert footprint.levels_built > before
    warm = footprint.levels_built
    op.preview_window(dict(vanish_y=0, vanish_x=65), doc)(region)
    assert footprint.levels_built == warm
    # Keep the same ndarray identity, edit it in place and bump the revision.
    doc.active_layer.pixels[..., 0] = 130
    doc.active_layer.touch()
    changed = op.preview_window(dict(vanish_y=0), doc)(region)
    assert footprint.levels_built > warm and np.all(first[..., 0] == 50)
    assert np.all(changed[..., 0] == 130)
    warm = footprint.levels_built
    op.preview_window(dict(vanish_y=0, edge="clamp"), doc)(doc.rect)
    assert footprint.levels_built > warm
    warm = footprint.levels_built
    footprint.drop_pyramid_cache()
    replacement = op.preview_window(dict(vanish_y=0, edge="clamp"), doc)(doc.rect)
    assert footprint.levels_built > warm and np.all(replacement[..., 0] == 130)


def test_cache_does_not_keep_a_source_or_its_levels_alive():
    src = np.zeros((8, 8, 4), np.uint8)
    src_ref = weakref.ref(src)
    pyramid = footprint.pyramid_for(src, 0, EdgeBehaviour.WRAP)
    level_ref = weakref.ref(pyramid.through(src, 1)[1])
    other = src.copy()
    assert pyramid is not footprint.pyramid_for(other, 0, EdgeBehaviour.WRAP)
    assert pyramid is not footprint.pyramid_for(src, 0, EdgeBehaviour.WRAP)
    del pyramid
    assert level_ref() is None
    level_ref = weakref.ref(footprint.pyramid_for(src, 0, EdgeBehaviour.WRAP).through(src, 1)[1])
    del src
    gc.collect()
    assert src_ref() is None and level_ref() is None


def test_cancelled_pyramid_build_keeps_only_completed_levels(monkeypatch):
    src = np.zeros((16, 16, 4), np.uint8)
    pyramid = footprint.pyramid_for(src, 0, EdgeBehaviour.WRAP)
    before = footprint.levels_built
    box, token = footprint._box_level, CancelToken()

    def cancel_inside_level(source, edge):
        if source.shape[0] == 8:
            token.cancel()
        return box(source, edge)

    monkeypatch.setattr(footprint, "_box_level", cancel_inside_level)
    with cancel_scope(token), pytest.raises(Cancelled):
        pyramid.through(src, pyramid.top)
    assert footprint.levels_built == before + 1
    assert pyramid.through(src, 1)[1].shape == (8, 8, 4)
    assert footprint.levels_built == before + 1
    assert pyramid.through(src, pyramid.top)[-1].shape == (1, 1, 4)
    assert footprint.levels_built == before + pyramid.top
