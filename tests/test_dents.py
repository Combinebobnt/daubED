"""Fractional fBm oracle and common seeded-distort lifecycle checks."""

from itertools import product
from math import floor, sqrt

import numpy as np
import pytest
from test_frosted_glass import index_palette
from test_warp import _document, _scalar_sample, _scalar_tap

from daubed import macro_store, preset_store
from daubed.core.geometry import Point, Rect
from daubed.core.history import commands
from daubed.core.layer import FrameInfo, Layer
from daubed.core.noise import hash32
from daubed.core.preview import preview_for
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.ops import warp as warp_ops
from daubed.ops.distort import DentsOperation, FrostedGlassOperation
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers


def dent_inverse(x, y, *, strength, scale, roughness, seed):
    def value(i, j, seed):
        h = i * 374761393 + j * 668265263 + seed
        h = ((h ^ (h >> 13)) * 1274126177 + 2**63) % 2**64 - 2**63
        return ((h ^ (h >> 16)) & 255) / 255

    def field(axis):
        base_seed = hash32(0, 0, seed, (11 << 8) | axis)
        total = weights = 0.
        for n in range(8):
            freq = (2**n) / scale
            if freq > .5:
                break
            weight = (roughness / 100)**n
            u, v = (x - .5) * freq, (y - .5) * freq
            i, j = floor(u), floor(v)
            s, t = u - i, v - j
            s, t = s*s*(3 - 2*s), t*t*(3 - 2*t)
            for dx, dy in product((0, 1), repeat=2):
                total += weight * value(i + dx, j + dy, base_seed + n) * (
                    s if dx else 1 - s) * (t if dy else 1 - t)
            weights += weight
        return total / weights

    return tuple(p + strength / sqrt(2) * (2*field(axis) - 1)
                 for axis, p in enumerate((x, y)))


@pytest.mark.parametrize("x,y,roughness,offset", [
    (19.5, 9.5, 0, (-5.555654504, 2.624152403)),
    (19.5, 9.5, 35, (-3.397114476, 1.529468379)),
    (19.75, 9.25, 35, (-3.471592566, 1.498893056)),
])
def test_dents_continuous_landmarks(x, y, roughness, offset):
    values = dict(strength=16, scale=32, roughness=roughness, seed=17)
    mapper = DentsOperation._map(values, None)
    actual = [c.item() - p for c, p in zip(mapper(np.array([[x]]), np.array([[y]])), (x, y))]
    assert actual == pytest.approx(offset, abs=1e-9, rel=0)


@pytest.mark.parametrize("scale,roughness", [(2, 50), (5, 100), (8, 0), (23, 37), (256, 100)])
def test_dents_noise_agrees_with_fractional_scalar_fbm_and_varies_with_seed(scale, roughness):
    x = np.array([[-23.875, 2.25, 19.5, 131.75]])
    y = np.array([[-4.5], [9.25], [67.5]])
    values = dict(strength=49.7, scale=scale, roughness=roughness, seed=17)
    out = np.array(DentsOperation._map(values, None)(x, y))
    assert np.max(np.hypot(*(out - np.broadcast_arrays(x, y)))) <= values["strength"]
    expected = [[dent_inverse(a, b, **values) for a in x[0]] for b in y[:, 0]]
    np.testing.assert_allclose(out.transpose(1, 2, 0), expected, atol=1e-12, rtol=0)
    assert not np.array_equal(out, DentsOperation._map({**values, "seed": 3}, None)(x, y))


@pytest.mark.parametrize("shape", [(9, 16), (1, 5), (5, 1), (1, 1)])
@pytest.mark.parametrize("edge", ["clamp", "wrap", "mirror", "transparent"])
@pytest.mark.parametrize("quality", ["nearest", "bilinear", "2x2"])
def test_dents_sampling_with_all_edges_and_qualities(shape, edge, quality):
    h, w = shape
    rng = np.random.default_rng(355)
    indexed = quality == "nearest"
    if indexed:
        source = rng.integers(0, 16, shape, dtype=np.uint8)
        doc = _document(source, palette=index_palette(), depth=4)
    else:
        source = rng.integers(0, 256, (*shape, 4), dtype=np.uint8)
        doc = _document(source)
    values = dict(strength=13.7, scale=23, roughness=37, seed=17)

    def inverse(x, y):
        return dent_inverse(x, y, **values)

    def sample(x, y):
        if indexed:
            u, v = inverse(x + .5, y + .5)
            return _scalar_tap(source, floor(u), floor(v), edge, 5)
        return _scalar_sample(source, x + .5, y + .5, inverse, edge, quality)

    expected = [[sample(x, y) for x in range(w)] for y in range(h)]
    sampling = "bilinear" if quality == "bilinear" else "supersample"
    render = DentsOperation().preview_window(dict(values, edge=edge, sampling=sampling), doc)
    np.testing.assert_array_equal(render(doc.rect), expected)


@pytest.fixture(params=[FrostedGlassOperation, DentsOperation], ids=["frosted", "dents"])
def op(request):
    return request.param()


@pytest.mark.parametrize("indexed", [True, False], ids=["packed", "feather"])
def test_crops_tiles_and_sparse_grids_match_apply(op, indexed, monkeypatch):
    rng = np.random.default_rng(355)
    bounds = Rect(3, 5, 73, 47)
    coverage = rng.integers(0, 256, (bounds.h, bounds.w), dtype=np.uint8)
    if indexed:
        source = rng.integers(0, 16, (57, 89), dtype=np.uint8)
        selection = Selection.from_mask(bounds, coverage >= 73)
        doc = _document(source, palette=index_palette(), depth=4, selection=selection)
    else:
        source = rng.integers(0, 256, (57, 89, 4), dtype=np.uint8)
        selection = Selection.from_coverage(bounds, coverage)
        doc = _document(source, selection=selection)

    quality = (
        {"softness": 100} if isinstance(op, FrostedGlassOperation) else {"sampling": "supersample"}
    )
    values = dict(seed=17, edge="wrap", **quality)
    render = preview_for(op, values, doc).render
    expected = render(doc.rect)
    assert not np.array_equal(expected, source)
    np.testing.assert_array_equal(expected[:bounds.y], source[:bounds.y])
    np.testing.assert_array_equal(expected[:, :bounds.x], source[:, :bounds.x])
    monkeypatch.setattr(warp_ops, "_TILE_SAMPLES", 9)
    np.testing.assert_array_equal(render(doc.rect), expected)

    sampled = []
    real_sample = warp_ops.sample_warp

    def spy(source, tile, mapper, **kwargs):
        def tap(x, y):
            sampled.extend(product(x[0], y[:, 0]))
            return mapper(x, y)
        return real_sample(source, tile, tap, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(warp_ops, "sample_warp", spy)
        for rect in (Rect(7, 9, 43, 29), Rect(19, 17, 39, 31)):
            np.testing.assert_array_equal(render(rect), expected[rect.slices()])
            sampled.clear()
            np.testing.assert_array_equal(render(rect, step=4), expected[rect.slices()][::4, ::4])
            offsets = [(0, 0)]
            if isinstance(op, DentsOperation) and not indexed:
                offsets.extend(product((-.25, .25), repeat=2))
            assert sorted(sampled) == sorted(
                (x + .5 + dx, y + .5 + dy)
                for x, y in product(range(rect.x, rect.right, 4), range(rect.y, rect.bottom, 4))
                for dx, dy in offsets)
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    assert not doc.history.undo_items()
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    assert doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.selection is selection and doc.offsets == Point(-5, 9)
    if indexed:
        assert doc.save_bit_depth == 4


def test_exact_no_op_preserves_hidden_bytes_and_history(op):
    source = np.full((3, 5, 4), [13, 41, 137, 0], dtype=np.uint8)
    doc = _document(source)
    zero = ({"radius": 0, "softness": 100} if isinstance(op, FrostedGlassOperation)
            else {"strength": 0, "sampling": "supersample"})
    np.testing.assert_array_equal(op.preview_window(zero, doc)(doc.rect), source)
    assert not op.apply(doc, zero, NULL_PROGRESS) and not doc.history.undo_items()
    flat = _document(np.zeros((3, 5), np.uint8), palette=index_palette())
    assert not op.apply(flat, {}, NULL_PROGRESS) and not flat.history.undo_items()


def test_cancel_after_first_staged_tile_preserves_pending_redo(op):
    source = np.random.default_rng(355).integers(0, 256, (9, 261, 4), dtype=np.uint8)
    doc = _document(source)
    assert commands.set_offsets(doc, Point(5, -19))
    pending = doc.history.undo(doc)
    revision = doc.active_layer.revision
    progress = CancelAfter(2)
    quality = (
        {"softness": 100} if isinstance(op, FrostedGlassOperation) else {"sampling": "supersample"}
    )
    with pytest.raises(Cancelled):
        op.apply(doc, quality, progress)
    assert [(done, total) for done, total, _ in progress.calls] == [(0, 3), (1, 3)]
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    assert doc.active_layer.revision == revision and not doc.history.undo_items()
    assert pending is not None and doc.history.redo(doc) is pending


def test_grouped_layers_keep_requested_values_and_read_each_layers_own_pixels(op):
    lower = np.random.default_rng(355).integers(0, 16, (19, 23), dtype=np.uint8)
    upper = 15 - lower
    palette = index_palette(clear=False)
    doc = _document(lower, palette=palette, depth=4)
    doc.layers[0].frame = FrameInfo(100)
    doc.layers.append(Layer(pixels=upper.copy(), name="Upper", frame=FrameInfo(125)))
    values = {"edge": "transparent", "seed": 17}
    key, request, fallback = (("softness", 100, 0) if isinstance(op, FrostedGlassOperation)
                              else ("sampling", "supersample", "nearest"))
    values[key] = request
    edge = op.option_state_at("edge", values, doc)
    quality = op.option_state_at(key, values, doc)
    assert edge.value == "clamp" and edge.disabled_choices
    assert not quality.enabled and quality.value == fallback and quality.reason
    assert op.option_state_at(key, values, _document(palette.entries[lower])).value == request
    originals = [lower, upper]
    expected = [
        op.preview_window(dict(values, edge="clamp"), _document(p, palette=palette))(doc.rect)
        for p in originals
    ]
    assert all(not np.array_equal(want, orig) for want, orig in zip(expected, originals))
    group = op.title[:-3] + " (2 layers)"
    assert apply_over_layers(op, doc, [0, 1], values, describe=lambda _: group).changed == 2
    assert [item.description for item in doc.history.undo_items()] == [group]
    for layer, want in zip(doc.layers, expected):
        np.testing.assert_array_equal(layer.pixels, want)
    assert doc.history.undo(doc)
    for layer, orig in zip(doc.layers, originals):
        np.testing.assert_array_equal(layer.pixels, orig)
    assert doc.history.redo(doc)
    for layer, want in zip(doc.layers, expected):
        np.testing.assert_array_equal(layer.pixels, want)
    assert [layer.frame.delay_ms for layer in doc.layers] == [100, 125]
    assert doc.palette is palette and doc.save_bit_depth == 4


def test_seed_preset_macro_and_omitted_headless_value(op, tmp_path):
    source = np.random.default_rng(355).integers(0, 256, (13, 15, 4), dtype=np.uint8)
    doc = _document(source)
    settings = {"seed": 549, "edge": "mirror"}
    preset_store.save("Distortion", op.name, settings, tmp_path)
    presets, failures = preset_store.load_all(tmp_path, op.name)
    assert not failures and presets[0].values == settings
    macro_store.save(
        Macro("distort", "Distort", (MacroStep(op.name, presets[0].values),)), tmp_path
    )
    macros, failures = macro_store.load_all(tmp_path)
    assert not failures and macros[0].steps[0].values == settings
    expected = op.preview_window(settings, doc)(doc.rect)
    default = op.preview_window({"seed": 1}, doc)(doc.rect)
    op.set_option("seed", 549)
    np.testing.assert_array_equal(op.preview_window({}, doc)(doc.rect), default)
    assert not np.array_equal(expected, op.preview_window(dict(settings, seed=1), doc)(doc.rect))
    assert replay(macros[0], doc).applied == 1
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
