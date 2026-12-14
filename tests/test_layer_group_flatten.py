"""Pixel and merge checks for grouped stacks, independent of display code."""

from dataclasses import replace

import numpy as np
import pytest

from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Rect
from daubed.core.history import commands
from daubed.core.layer import BlendMode, Layer, PixelKind, next_uid
from daubed.core.layer_merge import MergeRefused
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.core.preview import TransformPreview, previewed_indices, previewed_window


def _group(**kwargs):
    return LayerGroup(next_uid(), "Shading", **kwargs)


def _layer(*pixels, group=None, **kwargs):
    return Layer(np.array([pixels], np.uint8), group_uid=group, **kwargs)


def _doc(layers, *groups, palette=None):
    kind = PixelKind.RGBA8 if palette is None else PixelKind.INDEX8
    doc = Document(layers[0].size, kind, layers, palette=palette, layer_groups=groups)
    doc.validate()
    return doc


@pytest.mark.parametrize("mode", BlendMode)
def test_full_pass_through_is_byte_identical_to_an_ungrouped_stack(mode):
    rng = np.random.default_rng(301)
    pixels = rng.integers(0, 256, (4, 7, 9, 4), dtype=np.uint8)
    pixels[0, ..., 3] = 255
    flat = [
        Layer(pixels[0]),
        Layer(pixels[1], blend_mode=mode, opacity=0.47),
        Layer(pixels[2], blend_mode=BlendMode.MULTIPLY, opacity=0.62),
        Layer(pixels[3], blend_mode=mode, opacity=0.71),
    ]
    outer = _group()
    inner = _group(parent=outer.uid)
    grouped = _doc([
        flat[0], replace(flat[1], group_uid=outer.uid),
        replace(flat[2], group_uid=inner.uid), flat[3],
    ], outer, inner)
    np.testing.assert_array_equal(save_flatten(grouped), save_flatten(_doc(flat)))


def test_isolated_multiply_member_ignores_the_backdrop_but_pass_through_does_not():
    group = _group(blend_mode=BlendMode.NORMAL)
    doc = _doc([
        _layer((200, 100, 80, 255)),
        _layer((64, 192, 128, 128), group=group.uid, blend_mode=BlendMode.MULTIPLY),
    ], group)
    cb, cs, a = np.array([200, 100, 80]), np.array([64, 192, 128]), 128 / 255
    # Inside an isolated group the backdrop alpha is zero, so W3C source-over
    # uses Cs rather than B(Cb, Cs). Pass Through sees the opaque Cb instead.
    normal = np.rint(a * cs + (1 - a) * cb).astype(int).tolist()
    multiply = np.rint(a * (cb * cs / 255) + (1 - a) * cb).astype(int).tolist()
    assert normal != multiply
    assert save_flatten(doc).tolist() == [[normal + [255]]]
    doc.layer_groups = (replace(group, blend_mode=None),)
    assert save_flatten(doc).tolist() == [[multiply + [255]]]


def test_isolated_group_blends_its_straight_colour_with_group_opacity_as_coverage():
    group = _group(blend_mode=BlendMode.SCREEN, opacity=0.4)
    doc = _doc([
        _layer((51, 102, 153, 153)),
        _layer((204, 153, 102, 170), group=group.uid),
    ], group)
    cb, cs = np.array([0.2, 0.4, 0.6]), np.array([0.8, 0.6, 0.4])
    ab, a = 0.6, (170 / 255) * 0.4
    screen = 1 - (1 - cb) * (1 - cs)
    alpha = a + (1 - a) * ab
    rgb = (a * ((1 - ab) * cs + ab * screen) + (1 - a) * ab * cb) / alpha
    expected = np.rint(rgb * 255).astype(int).tolist() + [round(alpha * 255)]
    assert save_flatten(doc).tolist() == [[expected]]


def test_faded_pass_through_cross_fades_colour_and_coverage_of_the_whole_group():
    group = _group(opacity=0.25)
    doc = _doc([
        _layer((200, 100, 80, 255), (0, 0, 0, 0)),
        _layer((0, 0, 0, 0), (0, 255, 0, 255), group=group.uid),
        _layer((64, 128, 192, 128), (255, 0, 0, 255), group=group.uid,
               blend_mode=BlendMode.MULTIPLY),
    ], group)
    cb, cs = np.array([200, 100, 80]), np.array([64, 128, 192])
    # First pixel: Multiply over an opaque backdrop, then fade the result.
    mixed = cb + (0.25 * 128 / 255) * (cb * cs / 255 - cb)
    # Second pixel: opaque red * green is black; the fade restores 3/4 of
    # the original zero coverage, rather than fading both children separately.
    expected = [[np.rint(mixed).astype(int).tolist() + [255], [0, 0, 0, 64]]]
    assert save_flatten(doc).tolist() == expected
    rect = Rect(1, 0, 1, 1)
    out = np.empty((1, 1, 4), np.uint8)
    assert save_flatten(doc, rect=rect, out=out) is out
    assert out.tolist() == [[expected[0][1]]]


@pytest.mark.parametrize("visible,opacity,expected", [
    (True, 0.5, (92, 71, 239, 50)),
    (False, 1.0, (0, 0, 0, 0)),
    (True, 0.0, (0, 0, 0, 0)),
])
def test_lone_layer_does_not_bypass_its_group(visible, opacity, expected):
    group = _group(visible=visible, opacity=opacity)
    doc = _doc([_layer((92, 71, 239, 100), group=group.uid)], group)
    assert save_flatten(doc).tolist() == [[list(expected)]]


def test_nested_group_opacity_does_not_round_an_intermediate_alpha():
    outer = _group(opacity=0.68, blend_mode=BlendMode.NORMAL)
    inner = _group(parent=outer.uid, opacity=0.5)
    doc = _doc([_layer((91, 53, 231, 5), group=inner.uid)], outer, inner)
    assert round(5 * 0.5 * 0.68) == 2
    assert round(round(5 * 0.5) * 0.68) == 1
    assert save_flatten(doc).tolist() == [[[91, 53, 231, 2]]]


def test_indexed_groups_keep_indices_and_inherit_visibility():
    palette = Palette(np.array([(11, 22, 33, 255), (11, 22, 33, 255), (0, 0, 0, 0)],
                               np.uint8), trns_length=3)
    outer = _group(visible=False)
    inner = _group(parent=outer.uid, locked=True)
    doc = _doc([_layer(0, 2), _layer(1, 0, group=inner.uid)], outer, inner, palette=palette)
    assert save_flatten(doc).tolist() == [[0, 2]]
    doc.layer_groups = (replace(outer, visible=True), inner)
    assert save_flatten(doc).tolist() == [[1, 0]]


def test_rgba_preview_uses_groups_except_when_showing_one_frame():
    group = _group(opacity=0.5)
    layer = _layer((92, 71, 239, 100), group=group.uid)
    doc = _doc([layer], group)
    spec = TransformPreview(layer.uid, transform=lambda rgb: 255 - rgb)
    assert previewed_window(doc, spec, doc.rect).tolist() == [[[163, 184, 16, 50]]]
    assert previewed_window(doc, spec, doc.rect, frame=layer.uid).tolist() == [
        [[163, 184, 16, 100]]
    ]


def test_indexed_preview_of_hidden_group_uses_transparent_index_except_in_frame_view():
    group = _group(visible=False)
    palette = Palette(np.array([(11, 22, 33, 255), (0, 0, 0, 0)], np.uint8), trns_length=2)
    layer = _layer(0, group=group.uid)
    doc = _doc([layer], group, palette=palette)
    spec = TransformPreview(layer.uid, transform=lambda rgb: 255 - rgb)
    assert previewed_indices(doc, spec, doc.rect)[0].tolist() == [[1]]
    assert previewed_indices(doc, spec, doc.rect, frame=layer.uid)[0].tolist() == [[0]]


@pytest.mark.parametrize("merge", [commands.merge_down, commands.merge_layers])
def test_merge_refuses_when_the_layers_are_in_different_groups(merge):
    group = _group()
    doc = _doc([_layer((1, 2, 3, 255)), _layer((4, 5, 6, 255), group=group.uid)], group)
    with pytest.raises(ValueError, match="different layer group"):
        merge(doc, 1 if merge is commands.merge_down else [0, 1])


def test_merge_selected_refuses_a_group_between_two_root_layers():
    group = _group()
    layer = _layer((0, 0, 0, 0), group=group.uid)
    doc = _doc([_layer((1, 2, 3, 255)), layer, _layer((4, 5, 6, 255))], group)
    with pytest.raises(MergeRefused, match="different layer groups"):
        commands.merge_layers(doc, [0, 2])


def test_merge_selected_names_the_group_context_and_the_suggested_range_works():
    group = _group(blend_mode=BlendMode.NORMAL)
    doc = _doc([
        _layer((3, 4, 5, 255)),
        _layer((128, 64, 16, 255), group=group.uid),
        _layer((0, 255, 0, 51), group=group.uid),
        _layer((255, 255, 255, 255), group=group.uid, blend_mode=BlendMode.MULTIPLY),
    ], group)
    with pytest.raises(MergeRefused, match="bottom of its compositing context"):
        commands.merge_layers(doc, [2, 3])
    assert commands.merge_layers(doc, [1, 2, 3]).group_uid == group.uid
    doc.validate()


@pytest.mark.parametrize("merge", [commands.merge_down, commands.merge_layers])
@pytest.mark.parametrize("isolation,expected", [(BlendMode.NORMAL, True), (None, False)])
def test_non_normal_merge_needs_the_bottom_of_its_compositing_context(merge, isolation, expected):
    outer = _group(blend_mode=isolation)
    inner = _group(parent=outer.uid, opacity=0.7)
    lower = _layer((0, 255, 0, 51), group=inner.uid)
    upper = _layer((255, 255, 255, 255), group=inner.uid, blend_mode=BlendMode.MULTIPLY)
    doc = _doc([_layer((220, 200, 180, 255)), lower, upper], outer, inner)
    arg = 2 if merge is commands.merge_down else [1, 2]
    if not expected:
        with pytest.raises(ValueError, match="not associative"):
            merge(doc, arg)
        return
    before = save_flatten(doc)
    merged = merge(doc, arg)
    assert merged.group_uid == inner.uid
    doc.validate()
    np.testing.assert_array_equal(save_flatten(doc), before)
    doc.history.undo(doc)
    assert doc.layers[1] is lower and doc.layers[2] is upper
    doc.validate()
    doc.history.redo(doc)
    assert doc.layers[1] is merged
    doc.validate()
