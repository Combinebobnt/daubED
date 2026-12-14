"""`LayerTransform`: one layer's flip, turn or wrapped offset, and its inverse.

The undo item built on this stores no pixels, so the inverse is the whole
record: a transform whose inverse is wrong loses the user's picture on the
first Undo, with nothing kept to restore it from. Every kind is therefore
checked against its own inverse on both pixel kinds and on odd sizes, where
an off-by-one in a centre line has nowhere to hide.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.geometry import Size
from daubed.core.layer_transform import QUARTER_TURNS, LayerTransform, TransformKind

ALL_KINDS_ON_A_SQUARE = [
    LayerTransform(TransformKind.FLIP_H),
    LayerTransform(TransformKind.FLIP_V),
    LayerTransform(TransformKind.ROTATE_180),
    LayerTransform(TransformKind.ROTATE_CW),
    LayerTransform(TransformKind.ROTATE_CCW),
    LayerTransform.roll(3, -2),
]


def _indexed(h: int, w: int) -> np.ndarray:
    return np.arange(h * w, dtype=np.uint32).reshape(h, w).astype(np.uint8)


def _rgba(h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(17)
    return rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)


@pytest.mark.parametrize("make", [_indexed, _rgba], ids=["indexed", "rgba"])
@pytest.mark.parametrize("shape", [(5, 5), (7, 7), (4, 4)], ids=["5x5", "7x7", "4x4"])
def test_every_kind_composed_with_its_inverse_is_the_identity(make, shape):
    """One loop over every kind, reporting every failing one rather than the
    first, on odd and even squares (a quarter turn needs a square)."""
    pixels = make(*shape)
    failures = []
    for transform in ALL_KINDS_ON_A_SQUARE:
        moved = transform.applied(pixels)
        back = transform.inverse().applied(moved)
        if not np.array_equal(back, pixels):
            failures.append(transform)
        # A transform that moves nothing would pass the round trip trivially.
        if np.array_equal(moved, pixels):
            failures.append(("moved nothing", transform))
    assert failures == []


@pytest.mark.parametrize("make", [_indexed, _rgba], ids=["indexed", "rgba"])
def test_the_non_quarter_kinds_round_trip_on_a_non_square_odd_size(make):
    pixels = make(5, 7)
    for transform in ALL_KINDS_ON_A_SQUARE:
        if transform.is_quarter_turn:
            continue
        moved = transform.applied(pixels)
        assert moved.shape == pixels.shape
        assert np.array_equal(transform.inverse().applied(moved), pixels), transform


def test_the_quarter_turns_are_each_others_inverse_and_the_rest_their_own():
    cw = LayerTransform(TransformKind.ROTATE_CW)
    ccw = LayerTransform(TransformKind.ROTATE_CCW)
    assert cw.inverse() == ccw
    assert ccw.inverse() == cw
    for kind in (TransformKind.FLIP_H, TransformKind.FLIP_V, TransformKind.ROTATE_180):
        assert LayerTransform(kind).inverse() == LayerTransform(kind)
    assert QUARTER_TURNS == {TransformKind.ROTATE_CW, TransformKind.ROTATE_CCW}


def test_clockwise_turns_the_top_row_down_the_right_edge():
    """Pins the direction, which the round trip alone cannot: a CW that
    turned anticlockwise and a CCW that turned clockwise would still be
    each other's inverse."""
    pixels = _indexed(3, 3)
    turned = LayerTransform(TransformKind.ROTATE_CW).applied(pixels)
    assert np.array_equal(turned[:, -1], pixels[0, :])
    turned = LayerTransform(TransformKind.ROTATE_CCW).applied(pixels)
    assert np.array_equal(turned[:, 0], pixels[0, ::-1])


def test_flip_h_mirrors_columns_and_flip_v_mirrors_rows():
    pixels = _indexed(3, 4)
    assert np.array_equal(LayerTransform(TransformKind.FLIP_H).applied(pixels), pixels[:, ::-1])
    assert np.array_equal(LayerTransform(TransformKind.FLIP_V).applied(pixels), pixels[::-1, :])


@pytest.mark.parametrize("make", [_indexed, _rgba], ids=["indexed", "rgba"])
def test_rotate_180_equals_flip_h_then_flip_v(make):
    """Two independent routes, `geom_ops.rotated_half`'s own argument: the
    half turn goes through one `np.rot90(k=2)`, the pair through two flips."""
    pixels = make(5, 7)
    half = LayerTransform(TransformKind.ROTATE_180).applied(pixels)
    both = LayerTransform(TransformKind.FLIP_V).applied(
        LayerTransform(TransformKind.FLIP_H).applied(pixels)
    )
    assert np.array_equal(half, both)


@pytest.mark.parametrize("make", [_indexed, _rgba], ids=["indexed", "rgba"])
def test_every_result_is_c_contiguous_and_a_new_buffer(make):
    """`np.flip` and `np.rot90` return negative-strided views of the input."""
    pixels = make(4, 4)
    for transform in ALL_KINDS_ON_A_SQUARE:
        moved = transform.applied(pixels)
        assert moved.flags.c_contiguous, transform
        assert not np.shares_memory(moved, pixels), transform
        assert moved.dtype == pixels.dtype


@pytest.mark.parametrize("kind", sorted(QUARTER_TURNS, key=lambda k: k.value))
def test_a_quarter_turn_of_a_non_square_array_raises(kind):
    with pytest.raises(ValueError, match="square"):
        LayerTransform(kind).applied(_indexed(4, 6))


def test_a_roll_wraps_what_falls_off_one_edge_onto_the_other():
    pixels = _indexed(3, 4)
    rolled = LayerTransform.roll(1, 2).applied(pixels)
    assert np.array_equal(rolled, np.roll(pixels, (2, 1), axis=(0, 1)))
    assert rolled[2, 1] == pixels[0, 0]


def test_a_rolls_inverse_negates_it():
    assert LayerTransform.roll(3, -5).inverse() == LayerTransform.roll(-3, 5)


def test_only_a_roll_by_whole_canvases_is_the_identity():
    size = Size(8, 6)
    assert LayerTransform.roll(0, 0).is_identity(size)
    assert LayerTransform.roll(8, 0).is_identity(size)
    assert LayerTransform.roll(-16, 12).is_identity(size)
    assert not LayerTransform.roll(4, 0).is_identity(size)
    assert not LayerTransform.roll(8, 3).is_identity(size)
    # A flip always moves something worth recording, even on one column.
    for kind in TransformKind:
        if kind is not TransformKind.ROLL:
            assert not LayerTransform(kind).is_identity(Size(1, 1))


def test_an_offset_on_anything_but_a_roll_is_refused():
    with pytest.raises(ValueError, match="roll"):
        LayerTransform(TransformKind.FLIP_H, dx=1)
