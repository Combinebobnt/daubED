"""The exact display kernel for grouped Dodge/Burn trees against the float64
reference: byte-identical, never merely within a step.

A tolerance would hide the failure this kernel exists for. Dodge and Burn
snap at half a step, so an implementation that differs from the reference in
operation order can land on the other side of the snap and be off by up to
255 steps on a pixel that every nearby pixel gets right.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import flatten as flatten_module
from daubed.core.flatten import flatten_rgba
from daubed.core.geometry import Rect, Size
from daubed.core.layer import BlendMode, Layer, next_uid
from daubed.core.layer_tree import GroupNode, LayerGroup, compile_stack
from daubed.render import exact_rgba, fast_rgba
from daubed.render.buffers import pack_premultiplied
from daubed.render.exact_rgba import composite_exact
from daubed.render.fast_rgba import composite_rgba_display

MODES = list(BlendMode)
DODGE_BURN = (BlendMode.COLOR_DODGE, BlendMode.COLOR_BURN)
OPACITIES = (1.0, 0.25, 0.6, 0.999)


#: Set only while `_reference` runs, so the spy below lets the test's own
#: reference through and refuses any other route into it.
_REFERENCE_ALLOWED = [False]


def _reference(layers, size: Size, rect: Rect, groups) -> np.ndarray:
    _REFERENCE_ALLOWED[0] = True
    try:
        return pack_premultiplied(flatten_rgba(layers, size, rect, groups=groups))
    finally:
        _REFERENCE_ALLOWED[0] = False


def _bands(layers, rect: Rect, groups, rows: int) -> np.ndarray:
    out = np.empty((rect.h, rect.w), dtype=np.uint32)
    for top in range(0, rect.h, rows):
        band = Rect(rect.x, rect.y + top, rect.w, min(rows, rect.h - top))
        out[top : top + band.h] = composite_rgba_display(layers, band, groups=groups)
    return out


@pytest.fixture
def no_reference_in_display(monkeypatch):
    """The display must not reach the reference, or every comparison below
    would compare the reference with itself. Patched at `_flatten_nodes`, the
    reference's body, so no route through `flatten_rgba` escapes."""
    real = flatten_module._flatten_nodes

    def guarded(*args, **kwargs):
        if not _REFERENCE_ALLOWED[0]:
            raise AssertionError("the display reached the float64 reference")
        return real(*args, **kwargs)

    monkeypatch.setattr(flatten_module, "_flatten_nodes", guarded)


def test_the_spy_catches_the_display_reaching_the_reference(monkeypatch, no_reference_in_display):
    """Positive control for the fixture: a display routed through the
    reference, as grouped Dodge/Burn once was, trips it."""
    uid = next_uid()
    groups = (LayerGroup(uid, "Dodge", blend_mode=BlendMode.COLOR_DODGE),)
    layers = [
        Layer(np.full((2, 2, 4), 90, dtype=np.uint8), "bottom"),
        Layer(np.full((2, 2, 4), 200, dtype=np.uint8), "top", group_uid=uid),
    ]

    def via_reference(nodes, rect):
        return pack_premultiplied(flatten_rgba(layers, Size(2, 2), rect, groups=groups))

    monkeypatch.setattr(fast_rgba, "composite_exact", via_reference)
    with pytest.raises(AssertionError, match="reached the float64 reference"):
        composite_rgba_display(layers, Rect(0, 0, 2, 2), groups=groups)


def _random_tree(rng, size: Size, opaque_bottom: bool):
    """Up to three levels of groups over random layers, with Dodge or Burn on
    at least one group or leaf, faded and hidden groups, and sparse layers."""
    h, w = size.h, size.w
    groups: list[LayerGroup] = []
    layers: list[Layer] = []

    def leaf(parent):
        px = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
        kind = rng.integers(4)
        if kind == 1:
            px[: rng.integers(0, h + 1), :, 3] = 0
        elif kind == 2:
            px[..., 3] = rng.choice(np.array([0, 255], dtype=np.uint8), size=(h, w))
        layers.append(Layer(
            px, f"L{len(layers)}", group_uid=parent,
            opacity=float(rng.choice(OPACITIES)), visible=bool(rng.random() > 0.1),
            blend_mode=MODES[int(rng.integers(len(MODES)))],
        ))

    def fill(parent, depth):
        for _ in range(int(rng.integers(1, 4))):
            if depth < 3 and rng.random() < 0.4:
                mode = None if rng.random() < 0.4 else MODES[int(rng.integers(len(MODES)))]
                group = LayerGroup(
                    next_uid(), f"G{len(groups)}", parent=parent,
                    visible=bool(rng.random() > 0.1), blend_mode=mode,
                    opacity=float(rng.choice((1.0, 0.25, 0.6, 0.999, 0.37))),
                )
                groups.append(group)
                fill(group.uid, depth + 1)
                if not any(layer.group_uid == group.uid for layer in layers):
                    leaf(group.uid)
            else:
                leaf(parent)

    leaf(None)
    if opaque_bottom:
        layers[0].pixels[..., 3] = 255
    fill(None, 0)
    if not groups:
        groups.append(LayerGroup(next_uid(), "Top", opacity=0.6))
        layers[-1].set_group(groups[0].uid)
    # Dodge or Burn on a visible group, so the display takes the exact path.
    mode = DODGE_BURN[int(rng.integers(2))]
    at = int(rng.integers(len(groups)))
    groups[at] = groups[at].with_field("blend_mode", mode).with_field("visible", True)
    parent = groups[at].parent
    while parent is not None:
        index = next(i for i, group in enumerate(groups) if group.uid == parent)
        groups[index] = groups[index].with_field("visible", True)
        parent = groups[index].parent
    return layers, tuple(groups)


def _takes_exact_path(layers, groups) -> bool:
    nodes = compile_stack(layers, groups)
    grouped = any(isinstance(node, GroupNode) for node in nodes)
    return grouped and fast_rgba._contains_dodge_or_burn(nodes)


@pytest.mark.parametrize("opaque_bottom", [True, False])
@pytest.mark.parametrize("seed", range(40))
def test_random_grouped_dodge_burn_trees_are_byte_identical(
    no_reference_in_display, seed, opaque_bottom
):
    rng = np.random.default_rng(39400 + seed)
    size = Size(int(rng.integers(1, 24)), int(rng.integers(1, 24)))
    layers, groups = _random_tree(rng, size, opaque_bottom)
    rect = Rect.from_size(size)
    expected = _reference(layers, size, rect, groups)

    np.testing.assert_array_equal(composite_exact(compile_stack(layers, groups), rect), expected)
    # A Dodge leaf at opacity 0 leaves a tree the float32 path keeps.
    if _takes_exact_path(layers, groups):
        np.testing.assert_array_equal(composite_rgba_display(layers, rect, groups=groups), expected)
        np.testing.assert_array_equal(_bands(layers, rect, groups, rows=3), expected)


def test_the_random_trees_mostly_reach_the_display_path():
    """Guards the test above against a generator change that quietly sends
    its trees down the float32 path, where only the direct call is checked."""
    reached = 0
    for seed in range(40):
        rng = np.random.default_rng(39400 + seed)
        size = Size(int(rng.integers(1, 24)), int(rng.integers(1, 24)))
        reached += _takes_exact_path(*_random_tree(rng, size, True))
    assert reached >= 35


@pytest.mark.parametrize("mode,backdrop", [(BlendMode.COLOR_DODGE, 0), (BlendMode.COLOR_BURN, 255)])
def test_a_fade_landing_exactly_on_the_snap_edge_is_exact(no_reference_in_display, mode, backdrop):
    """A child `distance` steps from the backdrop, faded by 0.5 / distance,
    puts the backdrop on or a hair off the half-step edge for every distance.
    Reordering the reference's arithmetic turned black white at 131."""
    size, rect = Size(2, 2), Rect(1, 1, 1, 1)
    uid = next_uid()

    def solid(value, **fields):
        px = np.zeros((size.h, size.w, 4), dtype=np.uint8)
        px[1, 1] = (value, value, value, 255)
        return Layer(px, "solid", **fields)

    for distance in range(1, 256):
        layers = [
            solid(backdrop), solid(abs(backdrop - distance), group_uid=uid),
            solid(255 - backdrop, blend_mode=mode),
        ]
        groups = (LayerGroup(uid, "Fade", opacity=0.5 / distance),)
        actual = composite_rgba_display(layers, rect, groups=groups)
        np.testing.assert_array_equal(actual, _reference(layers, size, rect, groups), str(distance))


@pytest.mark.parametrize("fade", ["faded pass through", "isolated"])
@pytest.mark.parametrize("mode", DODGE_BURN, ids=lambda m: m.value)
def test_every_backdrop_value_under_a_grouped_dodge_or_burn_is_exact(
    no_reference_in_display, mode, fade
):
    """Every backdrop grey 0..255 along x against every grey along y.

    Faded, the y greys are a Pass Through child at 0.25 under a Dodge or
    Burn leaf: quarter steps land near rounding ties, where the fade written
    as `dst * (1 - op) + children * op` instead of the reference's
    `dst + op * (children - dst)` changes 5 to 11 of these pixels; a faded
    child that held one grey changed none. Isolated, they are the group's
    source, over backdrops an edge-coloured layer at 0.5 has halved toward
    the edge: that puts grey 1 exactly on Dodge's snap edge and grey 254
    exactly on Burn's."""
    size = Size(256, 256)
    c = np.arange(256, dtype=np.uint8)
    backdrop = np.empty((256, 256, 4), dtype=np.uint8)
    backdrop[..., :3] = c[None, :, None]
    backdrop[..., 3] = 255
    source = np.empty_like(backdrop)
    source[..., :3] = c[:, None, None]
    source[..., 3] = 255
    near_edge = np.full_like(backdrop, 0 if mode is BlendMode.COLOR_DODGE else 255)
    near_edge[..., 3] = 255

    uid = next_uid()
    if fade == "faded pass through":
        groups = (LayerGroup(uid, "Fade", opacity=0.25),)
        top = np.full_like(backdrop, 128)
        top[..., 3] = 255
        layers = [
            Layer(backdrop, "backdrop"), Layer(source, "source", group_uid=uid),
            Layer(top, "top", blend_mode=mode),
        ]
    else:
        groups = (LayerGroup(uid, "Blend", opacity=0.6, blend_mode=mode),)
        layers = [
            Layer(backdrop, "backdrop"), Layer(near_edge, "edge", opacity=0.5),
            Layer(source, "source", group_uid=uid),
        ]
    rect = Rect.from_size(size)
    np.testing.assert_array_equal(
        composite_rgba_display(layers, rect, groups=groups),
        _reference(layers, size, rect, groups),
    )


def test_sparse_bands_match_one_call_and_the_reference(no_reference_in_display):
    """Members that are empty across whole bands are skipped there and not
    elsewhere, which must not change a bit."""
    size = Size(9, 12)
    rng = np.random.default_rng(394)
    dodge, inner = next_uid(), next_uid()
    groups = (
        LayerGroup(dodge, "Dodge", blend_mode=BlendMode.COLOR_DODGE, opacity=0.9),
        LayerGroup(inner, "Inner", parent=dodge, opacity=0.37),
    )
    layers = []
    for index, parent in enumerate((None, None, dodge, inner, inner)):
        px = rng.integers(0, 256, size=(size.h, size.w, 4), dtype=np.uint8)
        if index:
            px[3 * index - 3 : 3 * index + 1, :, 3] = 0
        layers.append(Layer(px, f"L{index}", group_uid=parent))
    rect = Rect.from_size(size)
    expected = _reference(layers, size, rect, groups)
    one_call = composite_rgba_display(layers, rect, groups=groups)
    np.testing.assert_array_equal(one_call, expected)
    for rows in (1, 2, 3, 5):
        np.testing.assert_array_equal(_bands(layers, rect, groups, rows), expected)


@pytest.mark.parametrize("seed", range(6))
def test_rects_over_the_kept_buffer_caps_give_the_same_bytes(monkeypatch, seed):
    """Above its cap each path allocates per call instead of keeping planes
    per thread; every fixture here is under the caps, so force them to 0."""
    rng = np.random.default_rng(39500 + seed)
    size = Size(int(rng.integers(2, 20)), int(rng.integers(2, 20)))
    layers, groups = _random_tree(rng, size, bool(seed % 2))
    plain = tuple(
        group.with_field("blend_mode", None if group.blend_mode is None else BlendMode.NORMAL)
        for group in groups
    )
    rect = Rect.from_size(size)
    kept = [composite_rgba_display(layers, rect, groups=tree) for tree in (groups, plain)]

    monkeypatch.setattr(exact_rgba, "_WORKSPACE_MAX_PIXELS", 0)
    monkeypatch.setattr(fast_rgba, "_POOL_MAX_PIXELS", 0)
    fresh = [composite_rgba_display(layers, rect, groups=tree) for tree in (groups, plain)]
    np.testing.assert_array_equal(fresh[0], kept[0])
    np.testing.assert_array_equal(fresh[1], kept[1])
    np.testing.assert_array_equal(
        composite_exact(compile_stack(layers, groups), rect),
        _reference(layers, size, rect, groups),
    )
