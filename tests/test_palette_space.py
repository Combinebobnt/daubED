"""`ops/palette_space.py`'s shared helpers, direct rather than through an
operation that happens to use one."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.ops.palette_space import lut_transform


def _ramp_plus(offset: int) -> np.ndarray:
    return np.tile(np.clip(np.arange(256) + offset, 0, 255).astype(np.uint8), (3, 1))


def test_a_lut_transform_gathers_each_channel_through_its_own_table():
    """The failure this rules out is a transposed channel, which looks like a
    colour cast rather than like an index error."""
    luts = np.zeros((3, 256), dtype=np.uint8)
    luts[0] = 1
    luts[1] = 2
    luts[2] = 3
    transform = lut_transform(luts)
    out = transform(np.array([[10, 20, 30]], dtype=np.uint8))
    assert out.tolist() == [[1, 2, 3]]


def test_a_lut_transform_handles_the_whole_layer_shape():
    """`_apply_truecolour` hands over `(H, W, 3)` when nothing is selected and
    `(N, 3)` when something is, so one gather has to serve both."""
    transform = lut_transform(_ramp_plus(5))
    block = np.full((2, 3, 3), 10, dtype=np.uint8)
    out = transform(block)
    assert out.shape == (2, 3, 3)
    assert (out == 15).all()


def test_a_lut_transform_returns_uint8_and_leaves_its_input_alone():
    transform = lut_transform(_ramp_plus(5))
    block = np.full((1, 3), 10, dtype=np.uint8)
    out = transform(block)
    assert out.dtype == np.uint8
    assert (block == 10).all()


def test_the_identity_lut_set_is_a_no_op():
    identity = np.tile(np.arange(256, dtype=np.uint8), (3, 1))
    transform = lut_transform(identity)
    block = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
    assert np.array_equal(transform(block), block)


@pytest.mark.parametrize("shape", [(256,), (3, 255), (4, 256), (2, 3, 256)])
def test_a_wrongly_shaped_lut_set_is_refused_at_build_time(shape):
    """Refused where it is built rather than where it is gathered: a `(4, 256)`
    set would index happily and quietly drop a channel."""
    with pytest.raises(ValueError, match=r"\(3, 256\)"):
        lut_transform(np.zeros(shape, dtype=np.uint8))
