"""Independent fold landmarks, palette fidelity and warp lifecycle."""

from itertools import product
from math import atan2, cos, hypot, radians, sin, tau

import numpy as np
import pytest

from daubed import macro_store, preset_store
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history import commands
from daubed.core.layer import FrameInfo, Layer
from daubed.core.preview import preview_for
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.core.stamp import blend_through
from daubed.ops import warp as warp_ops
from daubed.ops.distort import KaleidoscopeOperation
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers
from tests.test_frosted_glass import index_palette
from tests.test_warp import _document


def _settings(**values):
    return dict(segments=4, rotation=0, centre_x=0, centre_y=0) | values


def _polar(x, y, cx, cy, segments, rotation):
    dx, dy = x - cx, y - cy
    period = tau / segments
    t = (atan2(dy, dx) - radians(rotation)) % period
    phi = min(t, period - t)
    radius = hypot(dx, dy)
    return cx + radius*cos(phi), cy + radius*sin(phi)


@pytest.mark.parametrize("size, offsets, centre", [
    (Size(19, 13), (-35, 42), (6.35, 9.02)),
    (Size(12, 20), (34, -18), (7.87, 8.29)),
])
@pytest.mark.parametrize("segments, rotation", [(2, 21), (7, -69), (16, 183)])
def test_cartesian_map_agrees_with_scalar_polar_and_preserves_radius(size, offsets, centre,
                                                                   segments, rotation):
    cx, cy = centre
    mapper = KaleidoscopeOperation._map(_settings(segments=segments, rotation=rotation,
                                                 centre_x=offsets[0], centre_y=offsets[1]), size)
    points = [(0.5, 0.5), (8.25, 6.77), (2.75, 12.39), (11.5, 7.5), (9.33, 10.57), centre]
    x, y = np.array(points).T
    u, v = mapper(x, y)
    np.testing.assert_allclose(np.column_stack((u, v)),
                               [_polar(a, b, cx, cy, segments, rotation) for a, b in points],
                               rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.hypot(u - cx, v - cy), np.hypot(x - cx, y - cy), atol=1e-13)
    assert (u[-1], v[-1]) == centre


@pytest.mark.parametrize("ray", [radians(17), radians(17) + tau/10], ids=["repeating", "bisector"])
def test_fold_is_continuous_on_both_sides_of_each_seam(ray):
    mapper = KaleidoscopeOperation._map(_settings(segments=5, rotation=17), Size(19, 13))
    angles = ray + np.array([-1e-6, 0, 1e-6])
    x, y = 9.5 + 3*np.cos(angles), 6.5 + 3*np.sin(angles)
    mapped = np.array(mapper(x, y)).T
    expected = [_polar(a, b, 9.5, 6.5, 5, 17) for a, b in zip(x, y, strict=True)]
    np.testing.assert_allclose(mapped, expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(mapped[0], mapped[2], rtol=0, atol=1e-13)


@pytest.mark.parametrize("size, values, dest, source", [
    ((9, 9), dict(segments=2), (2, 1), (6, 7)),
    ((9, 9), dict(segments=2), (6, 7), (6, 7)),
    ((13, 13), dict(segments=2, rotation=30), (10, 8), (10, 6)),
    ((13, 13), dict(segments=2, rotation=-30), (10, 8), (8, 10)),
    ((13, 13), dict(segments=3), (10, 3), (10, 9)),
    ((6, 7), dict(segments=2, centre_x=10), (1, 4), (5, 4)),
    ((3, 3), dict(segments=6), (1, 2), (2, 2)),
    ((3, 3), dict(segments=4, rotation=45), (2, 2), (2, 1)),
], ids=["mirrored", "fixed", "clockwise", "counterclockwise", "third-turn",
        "axis-tie", "120-degree-tie", "diagonal"])
def test_indexed_landmark_reads_exact_named_donor(size, values, dest, source):
    w, h = size
    xx, yy = np.meshgrid(np.arange(w, dtype=np.uint8), np.arange(h, dtype=np.uint8))
    for plane, want in zip((xx, yy), source, strict=True):
        doc = _document(plane, palette=index_palette(), depth=4)
        actual = KaleidoscopeOperation().preview_window(values, doc)(Rect(*dest, 1, 1))
        assert actual.item() == want


def test_omitted_and_clamped_values_and_equivalent_rotations():
    doc = _document(np.random.default_rng(356).integers(0, 256, (10, 13, 4), dtype=np.uint8))
    op = KaleidoscopeOperation()
    op.set_option("segments", 7)

    def render(**values):
        return op.preview_window(values, doc)(doc.rect)

    default = render()
    assert not np.array_equal(default, doc.active_layer.pixels)
    assert not np.array_equal(default, render(segments=7))
    for angle in (-90, 0, 90, 360):
        np.testing.assert_array_equal(render(segments=4, rotation=angle), default)
    np.testing.assert_array_equal(render(segments=5, rotation=-15), render(segments=5, rotation=57))
    low, high = render(segments=2), render(segments=16)
    np.testing.assert_array_equal(render(segments=1), low)
    np.testing.assert_array_equal(render(segments=17), high)
    assert not np.array_equal(low, high)


@pytest.mark.parametrize("donor", [7, 6], ids=["duplicate", "other-clear"])
def test_one_pixel_selection_and_request_read_full_source_without_canonicalizing(donor):
    source = np.full((9, 9), 2, np.uint8)
    source[7, 6] = donor
    bounds = Rect(1, 1, 4, 3)
    mask = np.zeros((3, 4), bool)
    mask[0, 1] = True
    doc = _document(source, palette=index_palette(), depth=4,
                    selection=Selection.from_mask(bounds, mask))
    render = KaleidoscopeOperation().preview_window(dict(segments=2), doc)
    assert render(Rect(2, 1, 1, 1)).item() == donor
    expected = source.copy()
    expected[1, 2] = donor
    np.testing.assert_array_equal(render(doc.rect), expected)


@pytest.mark.parametrize(
    "edge, expected", [("clamp", 11), ("wrap", 12), ("mirror", 13), ("transparent", 5)]
)
def test_edge_addresses_each_source_read(edge, expected):
    source = np.zeros((17, 5), np.uint8)
    source[9, [4, 2, 1]] = [11, 12, 13]
    doc = _document(source, palette=index_palette(), depth=4)
    render = KaleidoscopeOperation().preview_window(dict(centre_x=-100, edge=edge), doc)
    assert render(Rect(1, 1, 1, 1)).item() == expected


@pytest.mark.parametrize("shape, dest", [((1, 9), (1, 0)), ((9, 1), (0, 7))])
def test_thin_canvases_are_not_bypassed(shape, dest):
    source = np.full(shape, 8, np.uint8)
    doc = _document(source, palette=index_palette(), depth=4)
    op = KaleidoscopeOperation()
    tile = Rect(*dest, 1, 1)
    assert op.preview_window(dict(rotation=30, edge="transparent"), doc)(tile).item() == 5
    assert op.preview_window(dict(rotation=30, edge="clamp"), doc)(tile).item() == 8


def test_rgba_interpolation_does_not_mix_hidden_blue_into_red():
    source = np.zeros((13, 13, 4), np.uint8)
    source[6:8, 10] = (255, 0, 0, 255)
    source[6:8, 11] = (0, 0, 255, 0)
    render = KaleidoscopeOperation().preview_window(
        dict(segments=2, rotation=30, sampling="bilinear"), _document(source))
    np.testing.assert_array_equal(render(Rect(10, 8, 1, 1))[0, 0], (255, 0, 0, 137))


def test_supersample_softens_a_reflection_but_keeps_fixed_donor():
    source = np.zeros((9, 9, 4), np.uint8)
    source[..., 3] = 255
    source[7, 6] = 255
    doc = _document(source)
    for sampling, value in (("bilinear", 255), ("supersample", 143)):
        render = KaleidoscopeOperation().preview_window(dict(segments=2, sampling=sampling), doc)
        out = render(doc.rect)
        np.testing.assert_array_equal(out[1, 2], (value, value, value, 255))
        np.testing.assert_array_equal(out[7, 6], (255, 255, 255, 255))


def test_unturned_donor_with_fractional_centre_preserves_hidden_rgb_in_both_qualities():
    source = np.zeros((7, 6, 4), np.uint8)
    source[4, 4] = (45, 73, 19, 0)
    doc = _document(source)
    for sampling in ("bilinear", "supersample"):
        render = KaleidoscopeOperation().preview_window(dict(segments=2, centre_x=10, centre_y=-14,
                                                              sampling=sampling), doc)
        np.testing.assert_array_equal(render(Rect(4, 4, 1, 1))[0, 0], source[4, 4])


@pytest.mark.parametrize("seam, dest, expected", [("bisector", (2, 6), 48), ("ray", (1, 4), 64)])
def test_quarter_samples_refold_at_seams(seam, dest, expected):
    source = np.zeros((9, 9, 4), np.uint8)
    source[..., 3] = 255
    if seam == "bisector":
        source[:, 7] = 255
    else:
        source[5, :] = 255
    render = KaleidoscopeOperation().preview_window(dict(sampling="supersample"), _document(source))
    np.testing.assert_array_equal(
        render(Rect(*dest, 1, 1))[0, 0], (expected, expected, expected, 255)
    )


@pytest.mark.parametrize("kind", ["indexed", "bilinear", "supersample"])
def test_multitile_crops_and_stepped_windows_are_absolute_and_only_visit_grid(kind, monkeypatch):
    indexed = kind == "indexed"
    values = dict(segments=7, rotation=-74, centre_x=-21, centre_y=17, edge="mirror",
                  sampling="supersample" if indexed else kind)
    rng = np.random.default_rng(356)
    source = (rng.integers(0, 16, (559, 541), dtype=np.uint8) if indexed
              else rng.integers(0, 256, (559, 541, 4), dtype=np.uint8))
    doc = _document(source, palette=index_palette() if indexed else None, depth=4 if indexed else 8)
    render = preview_for(KaleidoscopeOperation(), values, doc).render
    full = render(doc.rect)
    assert not np.array_equal(full, source)
    values.update(segments=2, rotation=0, edge="wrap")
    original_sampler = warp_ops.sample_warp
    calls = []

    def spy(source, tile, mapper, **kwargs):
        def tapped(x, y):
            calls[-1].append((x.copy(), y.copy()))
            return mapper(x, y)
        calls.append([])
        return original_sampler(source, tile, tapped, **kwargs)

    for crop in (Rect(3, 7, 529, 539), Rect(13, 17, 523, 537)):
        np.testing.assert_array_equal(render(crop), full[crop.slices()])
        with monkeypatch.context() as m:
            m.setattr(warp_ops, "sample_warp", spy)
            np.testing.assert_array_equal(render(crop, step=4), full[crop.slices()][::4, ::4])
        assert len(calls) == 4
        centres = []
        for centre, *other in calls:
            x, y = centre
            assert x.shape[0] == y.shape[1] == 1 and max(x.size, y.size) <= 128
            centres.extend(product(x[0], y[:, 0]))
            if kind == "supersample":
                offsets = sorted(((qx-x).item(0), (qy-y).item(0)) for qx, qy in other)
                assert offsets == list(product((-.25, .25), repeat=2))
            else:
                assert not other
        assert sorted(centres) == sorted(product(np.arange(crop.x, crop.right, 4) + .5,
                                                 np.arange(crop.y, crop.bottom, 4) + .5))
        calls.clear()


def test_rgba_feather_blends_unmasked_result_against_original():
    source = np.random.default_rng(356).integers(0, 256, (11, 13, 4), dtype=np.uint8)
    doc = _document(source)
    op = KaleidoscopeOperation()
    settings = dict(segments=3, rotation=-36, edge="transparent", sampling="supersample")
    unmasked = op.preview_window(settings, doc)(doc.rect)
    coverage = np.tile(np.arange(13, dtype=np.uint8) * 17, (11, 1))
    doc.selection = Selection.from_coverage(doc.rect, coverage)
    expected = blend_through(source, unmasked, coverage)
    assert not np.array_equal(expected, source) and not np.array_equal(expected, unmasked)
    np.testing.assert_array_equal(op.preview_window(settings, doc)(doc.rect), expected)
    assert op.apply(doc, settings, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_grouped_layers_read_own_sources_and_preserve_metadata_through_undo():
    lower = np.zeros((9, 9), np.uint8)
    upper = lower.copy()
    lower[7, 6], upper[7, 6] = 7, 8
    palette = index_palette()
    selection = Selection.from_rect(Rect(2, 1, 1, 1))
    doc = _document(lower, palette=palette, depth=4, selection=selection)
    doc.offsets = Point(-14, 27)
    doc.layers[0].frame = FrameInfo(80)
    doc.layers.append(Layer(pixels=upper.copy(), name="Upper", frame=FrameInfo(130)))
    op = KaleidoscopeOperation()
    values = dict(segments=2)
    previews = preview_for(op, values, doc, layers=[0, 1]).parts
    expected = [lower.copy(), upper.copy()]
    for plane, marker in zip(expected, (7, 8), strict=True):
        plane[1, 2] = marker
    for part, plane in zip(previews, expected, strict=True):
        np.testing.assert_array_equal(part.render(doc.rect), plane)
    assert (
        apply_over_layers(
            op, doc, [0, 1], values, describe=lambda n: f"Kaleidoscope ({n} layers)"
        ).changed
        == 2
    )
    assert [item.description for item in doc.history.undo_items()] == ["Kaleidoscope (2 layers)"]
    for layer, plane in zip(doc.layers, expected, strict=True):
        np.testing.assert_array_equal(layer.pixels, plane)
    assert doc.history.undo(doc)
    for layer, plane in zip(doc.layers, (lower, upper), strict=True):
        np.testing.assert_array_equal(layer.pixels, plane)
    assert doc.history.redo(doc)
    for layer, plane in zip(doc.layers, expected, strict=True):
        np.testing.assert_array_equal(layer.pixels, plane)
    assert [layer.frame.delay_ms for layer in doc.layers] == [80, 130]
    assert doc.active_index == 0 and doc.layers[1].name == "Upper"
    assert (doc.save_bit_depth, doc.size, doc.offsets) == (4, Size(9, 9), Point(-14, 27))
    assert doc.palette is palette and doc.selection is selection


def test_single_pixel_and_equal_output_leave_revision_and_history_unchanged():
    op = KaleidoscopeOperation()
    for source in (np.array([[[33, 67, 131, 0]]], np.uint8), np.full((11, 17, 4), 255, np.uint8)):
        doc = _document(source)
        before = doc.active_layer.revision
        settings = dict(rotation=51, segments=16, centre_x=83, centre_y=-99, sampling="supersample",
                        edge="transparent" if source.shape[0] == 1 else "clamp")
        np.testing.assert_array_equal(op.preview_window(settings, doc)(doc.rect), source)
        assert not op.apply(doc, settings, NULL_PROGRESS)
        assert doc.active_layer.revision == before and not doc.history.undo_items()


def test_cancel_after_one_tile_keeps_pending_redo_and_pixels():
    source = np.random.default_rng(356).integers(0, 256, (9, 261, 4), dtype=np.uint8)
    doc = _document(source)
    assert commands.set_offsets(doc, Point(5, -19))
    pending = doc.history.undo(doc)
    revision = doc.active_layer.revision
    progress = CancelAfter(2)
    with pytest.raises(Cancelled):
        KaleidoscopeOperation().apply(doc, dict(sampling="supersample", edge="wrap"), progress)
    assert [(done, total) for done, total, _ in progress.calls] == [(0, 3), (1, 3)]
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    assert doc.active_layer.revision == revision and not doc.history.undo_items()
    assert pending is not None and doc.history.redo(doc) is pending


@pytest.mark.parametrize("mode", ["preview", "replay"])
def test_opaque_palette_uses_clamp_when_transparent_requested(mode):
    op = KaleidoscopeOperation()
    source = np.zeros((17, 5), np.uint8)
    source[9, 4] = 11
    doc = _document(source, palette=index_palette(clear=False), depth=4)
    values = dict(centre_x=-100, edge="transparent")
    if mode == "preview":
        assert op.preview_window(values, doc)(Rect(1, 1, 1, 1)).item() == 11
    else:
        macro = Macro("fan", "Fan", (MacroStep(op.name, values),))
        assert replay(macro, doc).applied == 1
        assert doc.active_layer.pixels[1, 1] == 11


def test_preset_and_macro_keep_requested_quality_and_edge_across_kinds_and_sizes(tmp_path):
    op = KaleidoscopeOperation()
    values = dict(segments=4, centre_x=-100, rotation=0, edge="transparent", sampling="supersample")
    preset_store.save("Mirrored Fan", op.name, values, tmp_path)
    presets, errors = preset_store.load_all(tmp_path, op.name)
    assert not errors and presets[0].name == "Mirrored Fan" and presets[0].values == values
    macro_store.save(Macro("fan", "Fan", (MacroStep(op.name, presets[0].values),)), tmp_path)
    macros, errors = macro_store.load_all(tmp_path)
    assert not errors and macros[0].steps[0].values == values

    source = np.zeros((17, 5), np.uint8)
    source[9, 4] = 11
    for clear, expected in [(True, 5), (False, 11)]:
        doc = _document(source, palette=index_palette(clear=clear), depth=4)
        edge = op.option_state_at("edge", values, doc)
        quality = op.option_state_at("sampling", values, doc)
        assert edge.value == ("transparent" if clear else "clamp")
        assert bool(edge.disabled_choices) != clear
        assert not quality.enabled and quality.value == "nearest"
        assert op.preview_window(values, doc)(Rect(1, 1, 1, 1)).item() == expected
        assert replay(macros[0], doc).applied == 1
        assert doc.active_layer.pixels[1, 1] == expected

    rgba = _document(np.random.default_rng(356).integers(0, 256, (15, 11, 4), dtype=np.uint8))
    expected = op.preview_window(values, rgba)(rgba.rect)
    assert not np.array_equal(
        expected, op.preview_window(dict(values, sampling="bilinear"), rgba)(rgba.rect)
    )
    assert not np.array_equal(
        expected, op.preview_window(dict(values, edge="clamp"), rgba)(rgba.rect)
    )
    assert replay(macros[0], rgba).applied == 1
    np.testing.assert_array_equal(rgba.active_layer.pixels, expected)
    assert macros[0].steps[0].values == values
