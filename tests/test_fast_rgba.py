"""The float32 display flatten against the float64 reference: within one step
per channel, over random stacks and over every (colour, alpha) pair.

The tolerance is a decision, not slack (2026-09-24): see
`tests/display_oracle.py`. A case over 1 means float32 is not enough
somewhere, and the fix is in `render/fast_rgba.py`, never a wider tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from daubed.core.flatten import flatten_rgba
from daubed.core.geometry import Rect, Size
from daubed.core.layer import BlendMode, Layer, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.render.buffers import pack_premultiplied
from daubed.render.fast_rgba import (
    accumulate,
    composite_rgba_display,
    finalise,
    tie_filter,
)
from tests.display_oracle import DISPLAY_TOLERANCE, channel_diff

MODES = list(BlendMode)
FILLS = ("random", "blank", "alpha0-colour", "opaque", "binary-alpha", "one-pixel")


def _pixels(rng, h: int, w: int, fill: str) -> np.ndarray:
    pixels = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    if fill == "blank":
        pixels[...] = 0
    elif fill == "alpha0-colour":
        pixels[..., 3] = 0
    elif fill == "opaque":
        pixels[..., 3] = 255
    elif fill == "binary-alpha":
        pixels[..., 3] = rng.choice(np.array([0, 255], dtype=np.uint8), size=(h, w))
    elif fill == "one-pixel":
        pixels[..., 3] = 0
        pixels[rng.integers(0, h), rng.integers(0, w), 3] = rng.integers(1, 256)
    return pixels


def _reference(layers, size: Size, rect: Rect) -> np.ndarray:
    return pack_premultiplied(flatten_rgba(layers, size, rect))


def _diff(layers, size: Size) -> int:
    rect = Rect.from_size(size)
    return channel_diff(composite_rgba_display(layers, rect), _reference(layers, size, rect))


@st.composite
def stacks(draw):
    w = draw(st.integers(1, 12))
    h = draw(st.integers(1, 12))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    layers = []
    for index in range(draw(st.integers(1, 40))):
        layer = Layer(
            pixels=_pixels(rng, h, w, draw(st.sampled_from(FILLS))),
            name=f"L{index}",
            opacity=draw(st.sampled_from([1.0, 0.5, 0.0, 0.25, 0.999, 0.6])),
            visible=draw(st.booleans()) or draw(st.booleans()),
            blend_mode=draw(st.sampled_from(MODES)),
        )
        layers.append(layer)
    x = draw(st.integers(0, w - 1))
    y = draw(st.integers(0, h - 1))
    rect = Rect(x, y, draw(st.integers(1, w - x)), draw(st.integers(1, h - y)))
    return layers, Size(w, h), rect


@settings(max_examples=400, deadline=None)
@given(stacks())
def test_random_stacks_display_within_one_step_of_the_reference(stack):
    layers, size, rect = stack
    actual, expected = composite_rgba_display(layers, rect), _reference(layers, size, rect)
    assert channel_diff(actual, expected) <= DISPLAY_TOLERANCE
    # Alpha is exact, not merely close: that is what bounds the colour to one step.
    np.testing.assert_array_equal(actual >> 24, expected >> 24)


def test_a_rounding_tie_in_alpha_and_colour_stays_within_one_step():
    """Straight alpha 62.5 and G 220.5 exactly: float32 once rounded both up
    and float64 both down, so the premultiplied G landed 55 against 53."""
    layers = [
        Layer(pixels=np.array([[(0, 123, 0, 17)]], dtype=np.uint8), name="bottom"),
        Layer(pixels=np.array([[(0, 248, 0, 195)]], dtype=np.uint8), name="top", opacity=0.25),
    ]
    assert _diff(layers, Size(1, 1)) <= DISPLAY_TOLERANCE


def test_group_alpha_tie_replays_the_cross_fade_in_float64():
    size, rect = Size(4, 3), Rect(2, 1, 2, 2)
    group = LayerGroup(next_uid(), "Fade", opacity=0.25)
    bottom = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    child = bottom.copy()
    bottom[rect.slices()] = (50, 70, 90, 170)
    child[rect.slices()] = (170, 190, 210, 6)
    layers = [Layer(bottom, "bottom"), Layer(child, "child", group_uid=group.uid)]

    actual = composite_rgba_display(layers, rect, groups=(group,))
    expected = pack_premultiplied(flatten_rgba(layers, size, rect, groups=(group,)))
    np.testing.assert_array_equal(expected >> 24, 170)
    np.testing.assert_array_equal(actual >> 24, expected >> 24)


@pytest.mark.parametrize("mode,backdrop", [(BlendMode.COLOR_DODGE, 0), (BlendMode.COLOR_BURN, 255)])
def test_group_fades_near_dodge_and_burn_cutoffs_match_the_reference(mode, backdrop):
    # Sweep the child values that a fade can put exactly on the half-step.
    # The nonzero origin also checks that the fallback addresses the band.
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
        expected = pack_premultiplied(flatten_rgba(layers, size, rect, groups=groups))
        assert channel_diff(actual, expected) <= DISPLAY_TOLERANCE, distance


def test_repeated_dodge_can_amplify_error_far_from_the_cutoff():
    uid = next_uid()
    groups = (LayerGroup(uid, "Dodge", blend_mode=BlendMode.COLOR_DODGE),)
    rows = [
        (1, BlendMode.NORMAL, None, 1.0),
        (253, BlendMode.NORMAL, uid, 1.0),
        (254, BlendMode.NORMAL, uid, 0.5),
        (171, BlendMode.DIFFERENCE, None, 1.0),
        (254, BlendMode.COLOR_DODGE, None, 1.0),
        (254, BlendMode.DIFFERENCE, None, 1.0),
        (254, BlendMode.COLOR_DODGE, None, 1.0),
    ]
    layers = [
        Layer(np.full((1, 1, 4), (grey, grey, grey, 255), dtype=np.uint8), "grey",
              blend_mode=mode, group_uid=parent, opacity=opacity)
        for grey, mode, parent, opacity in rows
    ]
    size = Size(1, 1)
    rect = Rect.from_size(size)
    expected = pack_premultiplied(flatten_rgba(layers, size, groups=groups))
    np.testing.assert_array_equal(expected, 0xFFFFFFFF)
    np.testing.assert_array_equal(composite_rgba_display(layers, rect, groups=groups), expected)


def test_sparse_group_children_do_not_change_output_across_band_boundaries():
    size = Size(2, 2)
    uid = next_uid()
    groups = (LayerGroup(uid, "Isolated", opacity=0.5, blend_mode=BlendMode.NORMAL),)
    bottom = np.full((2, 2, 4), (0, 0, 0, 255), dtype=np.uint8)
    sparse = bottom.copy()
    sparse[0, :, 3] = 0
    screen = np.full_like(bottom, (253, 253, 253, 255))
    layers = [
        Layer(bottom, "bottom"), Layer(sparse, "sparse", group_uid=uid),
        Layer(screen, "screen", blend_mode=BlendMode.SCREEN, group_uid=uid),
    ]

    full = composite_rgba_display(layers, Rect.from_size(size), groups=groups)
    for rect in (Rect(0, 0, 2, 1), Rect(1, 0, 1, 1), Rect(0, 1, 2, 1)):
        partial = composite_rgba_display(layers, rect, groups=groups)
        np.testing.assert_array_equal(partial, full[rect.slices()])


def test_a_dodge_over_a_float32_cancelled_residue_matches_the_reference():
    """Shrunk from a Hypothesis failure. Burn leaves the backdrop's G at 2.8e-8,
    which float32 cancels to 0 and float64 keeps; exact edge tests put white
    Dodge over it at 0 against 235. Dropping any one layer loses the cancel."""
    rows = [
        (BlendMode.NORMAL, 1.0, (141, 43, 152, 107)),
        (BlendMode.NORMAL, 1.0, (126, 184, 239, 62)),
        (BlendMode.NORMAL, 1.0, (203, 90, 218, 170)),
        (BlendMode.NORMAL, 0.999, (141, 26, 200, 255)),
        (BlendMode.NORMAL, 1.0, (59, 127, 240, 250)),
        (BlendMode.NORMAL, 1.0, (229, 120, 43, 104)),
        (BlendMode.NORMAL, 1.0, (108, 233, 21, 44)),
        (BlendMode.COLOR_BURN, 1.0, (94, 5, 11, 255)),
        (BlendMode.COLOR_DODGE, 1.0, (20, 255, 100, 235)),
    ]
    layers = [
        Layer(pixels=np.array([[rgba]], dtype=np.uint8), name=f"L{i}", opacity=o, blend_mode=m)
        for i, (m, o, rgba) in enumerate(rows)
    ]
    assert _diff(layers, Size(1, 1)) <= DISPLAY_TOLERANCE


def _sweep_layer(opacity: float, mode: BlendMode) -> Layer:
    """Every (c, a) pair once: grey c in every channel along x, alpha along y,
    so each channel sees every value against every alpha."""
    c = np.arange(256, dtype=np.uint8)
    pixels = np.empty((256, 256, 4), dtype=np.uint8)
    pixels[..., :3] = c[None, :, None]
    pixels[..., 3] = c[:, None]
    return Layer(pixels=pixels, name="sweep", opacity=opacity, blend_mode=mode)


def _backdrop(kind: str) -> Layer:
    pixels = np.empty((256, 256, 4), dtype=np.uint8)
    pixels[..., 0], pixels[..., 1], pixels[..., 2] = 37, 128, 251
    pixels[..., 3] = {"opaque": 255, "partial": 128, "ramp": np.arange(256)[:, None]}[kind]
    return Layer(pixels=pixels, name="backdrop")


@pytest.mark.parametrize("backdrop", ["opaque", "partial", "ramp", "none"])
@pytest.mark.parametrize("opacity", [1.0, 0.5])
@pytest.mark.parametrize("mode", MODES, ids=lambda m: m.value)
def test_every_colour_and_alpha_pair_displays_within_one_step(mode, opacity, backdrop):
    """The worst case is a semi-transparent result, where the reference rounds
    colour, alpha and then their product. A partial and a ramped backdrop
    reach it; an opaque one alone would not. `none` is the layer by itself at
    partial opacity, off the single-layer copy."""
    layers = [] if backdrop == "none" else [_backdrop(backdrop)]
    layers.append(_sweep_layer(opacity, mode))
    size, rect = Size(256, 256), Rect(0, 0, 256, 256)
    diff = channel_diff(composite_rgba_display(layers, rect), _reference(layers, size, rect))
    assert diff <= DISPLAY_TOLERANCE


def test_a_single_opaque_contributor_is_byte_identical_to_the_reference():
    """Blank and hidden layers around it are skipped exactly, so what remains
    is packed from the layer's own pixels: no float round trip at all."""
    rng = np.random.default_rng(5)
    layers = [
        Layer(pixels=_pixels(rng, 9, 7, "blank"), name="blank"),
        Layer(pixels=_pixels(rng, 9, 7, "random"), name="content", blend_mode=BlendMode.SCREEN),
        Layer(pixels=_pixels(rng, 9, 7, "random"), name="hidden", visible=False),
        Layer(pixels=_pixels(rng, 9, 7, "alpha0-colour"), name="clear"),
    ]
    rect = Rect(0, 0, 7, 9)
    np.testing.assert_array_equal(
        composite_rgba_display(layers, rect), _reference(layers, Size(7, 9), rect)
    )


@pytest.mark.parametrize("seed", range(3))
def test_opacity_is_honoured(seed):
    """**Named control.** Red if `_load` stops folding the layer's opacity
    into its coverage: a half-opaque top layer then shows at full strength."""
    rng = np.random.default_rng(seed)
    layers = [
        Layer(pixels=_pixels(rng, 16, 16, "opaque"), name="bottom"),
        Layer(pixels=_pixels(rng, 16, 16, "opaque"), name="top", opacity=0.5),
    ]
    assert _diff(layers, Size(16, 16)) <= DISPLAY_TOLERANCE


def test_a_layer_covering_one_pixel_is_not_skipped():
    """**Named control.** Red if `_contributors` decides coverage from
    anything short of every pixel's alpha (the first row, the first pixel):
    the one covered pixel, far from the origin, would vanish."""
    rng = np.random.default_rng(9)
    top = np.zeros((10, 10, 4), dtype=np.uint8)
    top[9, 9] = (255, 0, 0, 200)
    layers = [
        Layer(pixels=_pixels(rng, 10, 10, "opaque"), name="bottom"),
        Layer(pixels=top, name="dot"),
    ]
    assert _diff(layers, Size(10, 10)) <= DISPLAY_TOLERANCE


def test_the_output_is_premultiplied():
    """**Named control.** Red if the packing writes straight colour: a
    half-transparent white over nothing must come out at half intensity."""
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    pixels[...] = (255, 255, 255, 128)
    layers = [Layer(pixels=pixels, name="a", opacity=0.5)]
    assert _diff(layers, Size(2, 2)) <= DISPLAY_TOLERANCE


@settings(max_examples=300, deadline=None)
@given(stacks(), st.integers(0, 40))
def test_accumulating_in_two_halves_is_byte_identical_to_one_call(stack, split):
    """The seam a cached backdrop relies on: the stack below any split point
    accumulated on its own, the rest composited over those float planes, and
    `finalise` over the whole stack's tie layers, gives exactly the one-call
    output. The one case allowed to differ is the single opaque contributor,
    which the one-call path packs straight from its pixels."""
    layers, _size, rect = stack
    split = min(split, len(layers))
    planes = accumulate(layers[:split], rect)
    planes = accumulate(layers[split:], rect, planes) if planes is not None else (
        accumulate(layers[split:], rect)
    )
    expected = composite_rgba_display(layers, rect)
    if planes is None:
        assert not expected.any()
        return
    actual = finalise(planes, tie_filter(layers), rect)
    rows, cols = rect.slices()
    covering = [
        layer for layer in tie_filter(layers) if layer.pixels[rows, cols, 3].any()
    ]
    if len(covering) == 1 and covering[0].opacity == 1.0:
        assert channel_diff(actual, expected) <= DISPLAY_TOLERANCE
    else:
        np.testing.assert_array_equal(actual, expected)
