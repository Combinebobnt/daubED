"""The truecolour display tolerance, stated once.

The RGBA display composites through `render/fast_rgba.py` in float32 and may
differ from `pack_premultiplied(save_flatten(doc))` by at most one step per
channel (decided 2026-09-24: the float64 reference cost seconds per
recomposite on large multi-layer images). Every RGBA display assertion goes
through here, so the tolerance cannot drift per test. Indexed displays and
the saved flatten stay byte-exact and do not use this.
"""

from __future__ import annotations

import numpy as np

from daubed.core.document import save_flatten
from daubed.render.buffers import pack_premultiplied

#: One step in 255, per channel. Anything wider is a defect.
DISPLAY_TOLERANCE = 1


def channel_diff(actual: np.ndarray, expected: np.ndarray) -> int:
    """The largest per-channel difference between two ARGB32 uint32 arrays."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.uint32
    a = np.ascontiguousarray(actual).view(np.uint8).astype(np.int16)
    b = np.ascontiguousarray(expected).view(np.uint8).astype(np.int16)
    return int(np.abs(a - b).max(initial=0))


def assert_display_close(
    actual: np.ndarray, expected: np.ndarray, tol: int = DISPLAY_TOLERANCE
) -> None:
    diff = channel_diff(actual, expected)
    assert diff <= tol, f"display differs by {diff}/255 in some channel (allowed {tol})"


def assert_display_matches(buffer: np.ndarray, doc, tol: int = DISPLAY_TOLERANCE, rect=None):
    """`buffer` (canvas-sized ARGB32) against the premultiplied saved flatten
    of `doc`, within `tol` per channel, over `rect` or the whole canvas."""
    expected = pack_premultiplied(save_flatten(doc))
    if rect is not None:
        buffer, expected = buffer[rect.slices()], expected[rect.slices()]
    assert_display_close(buffer, expected, tol)
