"""Scalar geometry, exact indexed reads, and Jitter / Displacement integration."""

from itertools import product
from math import cos, floor, radians, sin, sqrt, tau

import numpy as np
import pytest

from daubed.core.geometry import Point, Rect
from daubed.core.history import commands
from daubed.core.layer import FrameInfo, Layer
from daubed.core.noise import hash32
from daubed.core.palette import Palette
from daubed.core.preview import preview_for
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.ops import warp as warp_ops
from daubed.ops.distort import JitterOperation
from daubed.ops.over_layers import apply_over_layers
from tests.test_warp import _document, _grey_palette, _index_pattern, _rgba_pattern, _scalar_sample


def _oracle(mode, spacing, angle=90, amount=12, seed=17):
    # Stream assignments are part of the seeded result, not taken from the implementation.
    def draw(i, j, stream):
        return hash32(i, j, seed, stream) / 2**32

    def disk(i, j):
        phase = tau * draw(i, j, 2049)
        return sqrt(draw(i, j, 2048)) * complex(cos(phase), sin(phase))

    def weights(t):
        base = floor(t)
        f = t % 1
        return ((base, (1-f)**2 * (1+2*f)), (base+1, f**2 * (3-2*f)))

    def inverse(x, y):
        if mode == "melt":
            d = {0: 1, 90: 1j, 180: -1, 270: -1j}.get(
                angle % 360, complex(cos(radians(angle)), sin(radians(angle))))
            q = ((x-.5)*d.imag - (y-.5)*d.real) / spacing
            shift = d * sum(w * draw(i, 0, 2304) for i, w in weights(q))
        elif spacing == 1:
            shift = disk(floor(x), floor(y))
        else:
            shift = sum(wx * wy * disk(i, j)
                        for (i, wx), (j, wy) in product(weights((x-.5)/spacing),
                                                       weights((y-.5)/spacing)))
        return x - amount*shift.real, y - amount*shift.imag

    return inverse


def _mapper(values):
    op = JitterOperation()
    return op._warp(values, _document(_rgba_pattern(3, 5))).mapper


@pytest.mark.parametrize("spacing, expected", [
    (1, (-.1557432097545757, .540611847861839)),
    (4, (-.138430526952782, -.338724287126208)),
])
def test_jitter_disk_and_off_node_scalar_oracle(spacing, expected):
    actual = _mapper({"seed": 17, "spacing": spacing, "amount": 1})
    np.testing.assert_allclose(np.array([5.5, 7.5]) - actual(5.5, 7.5), expected, atol=1e-14)
    oracle = _oracle("jitter", spacing, amount=1)
    # Sparse axes exercise the tile fast path, including the four quarter samples.
    x = np.array([-.75, .5, 5.25, 5.5, 5.75, 19.5])[None, :]
    y = np.array([-7.75, 7.25, 7.5, 7.75, 14.5])[:, None]
    u, v = actual(x, y)
    expected = np.array([[oracle(cx, cy) for cx in x[0]] for cy in y[:, 0]])
    np.testing.assert_allclose(np.stack((u, v), axis=-1), expected, atol=3e-14, rtol=0)
    assert np.hypot(x-u, y-v).max() <= 1
    if spacing == 1:
        for dx, dy in product((-.25, .25), repeat=2):
            centre = np.array([5.5+dx, 7.5+dy])
            np.testing.assert_allclose(centre - actual(*centre),
                                       np.array([5.5, 7.5]) - actual(5.5, 7.5), atol=1e-14)


@pytest.mark.parametrize("angle", [0, 90, 131, 180, 225, 270, 360])
def test_melt_scalar_oracle_and_constant_displacement_along_a_ray(angle):
    actual = _mapper({"mode": "melt", "seed": 17, "angle": angle})
    oracle = _oracle("melt", 4, angle=angle)
    points = np.array([[-1.75, .25], [5.5, 15.5], [8.5, 7.5], [21.25, 3.75]])
    np.testing.assert_allclose(np.column_stack(actual(*points.T)),
                               [oracle(*p) for p in points], atol=3e-14, rtol=0)
    d = np.array([cos(radians(angle)), sin(radians(angle))])
    p = points[1]
    shift = p - actual(*p)
    next_p = p + 11.5*d
    np.testing.assert_allclose(shift, next_p - actual(*next_p), atol=1e-13, rtol=0)
    assert 0 < shift @ d < 12
    assert shift @ np.array([d[1], -d[0]]) == pytest.approx(0, abs=1e-14)
    if angle == 90:
        assert shift[1] == pytest.approx(7.558638788497774, abs=1e-14, rel=0)


@pytest.mark.parametrize("angle, columns, expected", [
    (90, [0], [12]), (270, [0], [18]), (90, [4, 8], [7, 8]),
], ids=["down", "up", "across-columns"])
def test_melt_row_landmarks(angle, columns, expected):
    original = np.broadcast_to(np.arange(32, dtype=np.uint8)[:, None], (32, 32)).copy()
    doc = _document(original, palette=_grey_palette())
    values = {"mode": "melt", "seed": 17, "angle": angle}
    out = JitterOperation().preview_window(values, doc)(doc.rect)
    assert out[15, columns].tolist() == expected


def test_melt_exact_index_reads_outside_selected_destinations():
    entries = np.array([[i, i, i, 255] for i in range(16)], np.uint8)
    entries[7] = entries[2]      # same RGB and alpha, different IDs
    entries[5, 3] = entries[6, 3] = 0
    entries[8, 3] = 128
    palette = Palette(entries, trns_length=9)
    original = np.broadcast_to(np.arange(32, dtype=np.uint8)[:, None] % 16, (32, 32)).copy()
    original[8, 8] = 7
    original[7, 4] = 6
    doc = _document(original, palette=palette, depth=4)
    op = JitterOperation()
    values = {"mode": "melt", "seed": 17, "edge": "transparent"}
    down = op.preview_window(values, doc)(doc.rect)
    assert palette.transparent_index == 5
    assert down[0, 8] == 5
    assert (down[15, 4], down[15, 8], down[15, 9]) == (6, 7, 8)
    selected = Selection.from_rect(Rect(4, 15, 6, 1))
    doc.selection = selected
    expected = original.copy()
    expected[selected.bounds.slices()] = down[selected.bounds.slices()]
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.save_bit_depth == 4 and doc.palette is palette and doc.selection is selected


def test_melt_full_turn_and_jitter_angle_invariance_but_seed_changes_jitter():
    doc = _document(_index_pattern(23, 29), palette=_grey_palette())
    op = JitterOperation()

    def render(mode, angle, seed=17):
        return op.preview_window({"mode": mode, "angle": angle, "seed": seed}, doc)(doc.rect)

    np.testing.assert_array_equal(render("melt", 0), render("melt", 360))
    expected = render("jitter", 0)
    np.testing.assert_array_equal(expected, render("jitter", 90))
    assert not np.array_equal(expected, render("jitter", 0, 53))


@pytest.mark.parametrize("mode", ["jitter", "melt"])
@pytest.mark.parametrize("quality", ["bilinear", "2x2"])
def test_rgba_sample_matches_scalar_oracle(mode, quality):
    source = _rgba_pattern(9, 16)
    doc = _document(source)
    rect = Rect(3, 1, 13, 8)
    values = {"mode": mode, "amount": 8.7, "spacing": 4, "angle": 131, "seed": 39}
    oracle = _oracle(**values)
    expected = [[_scalar_sample(source, x+.5, y+.5, oracle, "transparent", quality)
                 for x in range(rect.x, rect.right)] for y in range(rect.y, rect.bottom)]
    render = JitterOperation().preview_window(
        {
            **values,
            "edge": "transparent",
            "sampling": "supersample" if quality == "2x2" else "bilinear",
        },
        doc,
    )
    np.testing.assert_array_equal(render(rect), expected)


@pytest.mark.parametrize("mode", ["jitter", "melt"])
@pytest.mark.parametrize("indexed", [True, False], ids=["packed", "feather"])
def test_cropped_multitile_and_stepped_bytes_match_whole_and_apply(monkeypatch, mode, indexed):
    bounds = Rect(2, 3, 95, 67)
    y, x = np.indices((bounds.h, bounds.w))
    if indexed:
        original = _index_pattern(73, 104)
        selection = Selection.from_mask(bounds, (x + 2*y) % 5 != 0)
        doc = _document(original, selection=selection, palette=_grey_palette())
    else:
        original = _rgba_pattern(73, 104)
        selection = Selection.from_coverage(bounds, ((5*x + 7*y) % 256).astype(np.uint8))
        doc = _document(original, selection=selection)
    op = JitterOperation()
    values = {"mode": mode, "spacing": 6, "angle": 131, "seed": 53, "edge": "wrap",
              "sampling": "supersample"}
    render = preview_for(op, values, doc).render
    whole = render(doc.rect)
    assert not np.array_equal(whole, original)
    monkeypatch.setattr(warp_ops, "_TILE_SAMPLES", 9)
    np.testing.assert_array_equal(render(doc.rect), whole)

    sampled = []
    real_sample = warp_ops.sample_warp

    def spy(source, tile, mapper, *, step, **kwargs):
        def tap(x, y):
            if np.all(x % 1 == .5) and np.all(y % 1 == .5):
                sampled.extend(product(x[0], y[:, 0]))
            return mapper(x, y)
        return real_sample(source, tile, tap, step=step, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(warp_ops, "sample_warp", spy)
        for rect in (Rect(5, 7, 87, 59), Rect(11, 9, 89, 62)):
            np.testing.assert_array_equal(render(rect), whole[rect.slices()])
            sampled.clear()
            np.testing.assert_array_equal(render(rect, step=4), whole[rect.slices()][::4, ::4])
            assert sorted(sampled) == list(
                (x+.5, y+.5) for x, y in product(range(rect.x, rect.right, 4),
                                                 range(rect.y, rect.bottom, 4))
                if x < bounds.right and y < bounds.bottom)
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, whole)
    assert [item.description for item in doc.history.undo_items()] == ["Jitter / Displacement"]
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, whole)


@pytest.mark.parametrize("mode", ["jitter", "melt"])
def test_zero_strength_keeps_hidden_rgb_and_equal_output_has_no_history(mode):
    rgba = np.full((3, 5, 4), [13, 41, 137, 0], dtype=np.uint8)
    doc = _document(rgba, selection=Selection.from_coverage(Rect(0, 0, 5, 3),
                                                            np.full((3, 5), 88, np.uint8)))
    op = JitterOperation()
    values = {"mode": mode, "amount": 0, "sampling": "supersample"}
    np.testing.assert_array_equal(op.preview_window(values, doc)(doc.rect), rgba)
    assert not op.apply(doc, values, NULL_PROGRESS)
    assert not doc.history.undo_items()
    flat = _document(np.zeros((2, 3), np.uint8), palette=_grey_palette())
    assert not op.apply(flat, {"mode": mode}, NULL_PROGRESS)
    assert not flat.history.undo_items()


@pytest.mark.parametrize("mode", ["jitter", "melt"])
def test_cancel_after_one_tile_leaves_original_bytes_and_pending_redo(mode):
    original = _rgba_pattern(9, 261)
    doc = _document(original)
    assert commands.set_offsets(doc, Point(5, -19))
    pending = doc.history.undo(doc)
    assert pending is not None
    layer = doc.active_layer
    revision = layer.revision
    progress = CancelAfter(2)
    with pytest.raises(Cancelled):
        JitterOperation().apply(doc, {"mode": mode, "sampling": "supersample"}, progress)
    assert [(done, total) for done, total, _ in progress.calls] == [(0, 3), (1, 3)]
    np.testing.assert_array_equal(layer.pixels, original)
    assert layer.revision == revision and not doc.history.undo_items()
    assert doc.history.redo(doc) is pending and doc.offsets == Point(5, -19)


def test_opaque_palette_fallback_and_grouped_layer_undo():
    lower = _index_pattern(21, 27)
    upper = 250 - lower
    doc = _document(lower, palette=_grey_palette())
    doc.layers.append(Layer(pixels=upper.copy(), name="Upper", frame=FrameInfo(125)))
    doc.layers[0].frame = FrameInfo(100)
    op = JitterOperation()
    values = {
        "mode": "melt",
        "angle": 0,
        "edge": "transparent",
        "sampling": "supersample",
        "seed": 17,
    }
    edge = op.option_state_at("edge", values, doc)
    assert edge.value == "clamp" and edge.disabled_choices
    assert not op.option_state_at("sampling", values, doc).enabled
    assert op._warp(values, doc).sampling == "nearest"
    for field, refused, reason in [("locked", True, "locked"), ("visible", False, "hidden")]:
        setattr(doc.layers[1], field, refused)
        with pytest.raises(ValueError, match=reason):
            apply_over_layers(op, doc, [0, 1], values, describe=str)
        setattr(doc.layers[1], field, not refused)
    assert not doc.history.undo_items()
    result = apply_over_layers(op, doc, [0, 1], values, describe=lambda n: f"Melt ({n} layers)")
    assert result.changed == 2 and doc.active_index == 0
    assert [item.description for item in doc.history.undo_items()] == ["Melt (2 layers)"]
    expected = [
        op.preview_window({**values, "edge": "clamp"}, _document(p, palette=doc.palette))(doc.rect)
        for p in (lower, upper)
    ]
    for layer, pixels in zip(doc.layers, expected, strict=True):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert doc.history.undo(doc)
    for layer, pixels in zip(doc.layers, (lower, upper), strict=True):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert doc.history.redo(doc)
    assert [(layer.name, layer.frame.delay_ms) for layer in doc.layers] == [
        ("Target", 100),
        ("Upper", 125),
    ]
    assert doc.offsets == Point(-5, 9)
