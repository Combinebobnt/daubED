"""Outline, Drop Shadow and Morphology on a palette with two alpha-0 entries.

`Palette.transparent_index` names only the lowest one; real sprite sets hold
files carrying two. A pixel on the *second* alpha-0 entry is still transparent, so none of
these may treat it as artwork. The background here uses that second entry
throughout, and the lowest transparent entry is not at 0 either.
"""

from __future__ import annotations

import numpy as np

from daubed.core.palette import Palette
from daubed.ops.drop_shadow import DropShadowOperation
from daubed.ops.morphology import MorphologyOperation
from daubed.ops.outline import OutlineOperation
from tests.ops_fixtures import indexed_doc

LOWER_CLEAR = 2
UPPER_CLEAR = 5
INK = 3
FILL = 6


def _palette() -> Palette:
    entries = np.array(
        [
            [10, 20, 30, 255],
            [40, 50, 60, 255],
            [0, 0, 0, 0],  # LOWER_CLEAR
            [100, 110, 120, 255],  # INK
            [130, 140, 150, 255],
            [255, 0, 255, 0],  # UPPER_CLEAR: alpha 0, hiding a loud RGB
            [190, 200, 210, 255],  # FILL
        ],
        dtype=np.uint8,
    )
    palette = Palette(entries=entries)
    assert palette.transparent_index == LOWER_CLEAR
    return palette


def _doc(*, w=11, h=11):
    doc = indexed_doc(_palette(), w=w, h=h)
    doc.layers[0].pixels[:, :] = UPPER_CLEAR
    doc.layers[0].pixels[4:7, 4:7] = INK
    return doc


def test_outline_rings_only_the_ink_not_the_second_transparent_entry():
    doc = _doc()
    assert OutlineOperation().apply(doc, {"thickness": 1, "outline_index": FILL}) is True
    pixels = doc.layers[0].pixels
    ring = np.zeros((11, 11), dtype=bool)
    ring[3:8, 3:8] = True
    ring[4:7, 4:7] = False
    np.testing.assert_array_equal(pixels[ring], FILL)
    np.testing.assert_array_equal(pixels[4:7, 4:7], INK)
    assert pixels[0, 0] == UPPER_CLEAR


def test_dilate_grows_the_ink_into_the_second_transparent_entry():
    doc = _doc()
    MorphologyOperation().apply(doc, {"mode": "dilate", "width": 3, "height": 3, "linked": False})
    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[3:8, 3:8], INK)
    assert pixels[0, 0] == UPPER_CLEAR


def test_erode_shrinks_the_ink_and_leaves_the_second_transparent_entry_alone():
    doc = _doc()
    MorphologyOperation().apply(doc, {"mode": "erode", "width": 3, "height": 3, "linked": False})
    pixels = doc.layers[0].pixels
    assert pixels[5, 5] == INK
    assert pixels[4, 4] == LOWER_CLEAR
    # The canvas edge is not an eroded shape edge: the background was never shape.
    assert pixels[0, 0] == UPPER_CLEAR


def test_drop_shadow_casts_only_the_ink():
    doc = _doc(w=20, h=20)
    DropShadowOperation().apply(
        doc,
        {"distance": 6, "angle": 0, "shadow_radius": 0, "opacity": 100, "shadow_index": FILL},
    )
    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[4:7, 10:13], FILL)
    np.testing.assert_array_equal(pixels[4:7, 4:7], INK)
    assert pixels[0, 0] == UPPER_CLEAR
    assert pixels[15, 15] == UPPER_CLEAR
