"""Selection geometry as polygon-list JSON: the mask <-> polygon round trip
Copy/Paste Selection rests on.

The primary bar, per `mask_to_polygon_json`/`polygon_json_to_mask`'s own
contract: `rasterize(trace(mask)) == mask`, exactly, pixel for pixel, for a
representative set of realistic selection shapes. A rectangle alone would not
catch a fill-rule or hole-handling defect, which is why the other three are
here rather than a synthetic minimum.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.geometry import Rect, Size
from daubed.core.selection_json import (
    SelectionJsonError,
    looks_like_polygon_json,
    mask_to_polygon_json,
    polygon_json_to_mask,
)


def _full_document_mask(mask: np.ndarray, bounds: Rect, size: Size) -> np.ndarray:
    """`mask` placed at `bounds` on a `size`-sized canvas of False, so two
    selections can be compared pixel for pixel regardless of how tightly
    each one's own bounds happen to be trimmed."""
    full = np.zeros((size.h, size.w), dtype=bool)
    if not bounds.is_empty:
        full[bounds.y : bounds.y + bounds.h, bounds.x : bounds.x + bounds.w] = mask
    return full


def _roundtrip(mask: np.ndarray, bounds: Rect, size: Size) -> np.ndarray:
    """`mask_to_polygon_json` then `polygon_json_to_mask`, back to a
    `size`-sized boolean canvas so the result can be compared directly against
    the original."""
    data = mask_to_polygon_json(mask, bounds)
    result = polygon_json_to_mask(data, size)
    if result is None:
        return np.zeros((size.h, size.w), dtype=bool)
    result_bounds, result_mask = result
    return _full_document_mask(result_mask, result_bounds, size)


SIZE = Size(20, 20)


def test_a_plain_rectangle_round_trips_exactly():
    mask = np.ones((5, 7), dtype=bool)
    bounds = Rect(2, 3, 7, 5)
    original = _full_document_mask(mask, bounds, SIZE)
    assert np.array_equal(_roundtrip(mask, bounds, SIZE), original)


def test_an_l_shape_round_trips_exactly():
    mask = np.zeros((6, 6), dtype=bool)
    mask[0:3, 0:6] = True
    mask[3:6, 0:3] = True
    bounds = Rect(1, 1, 6, 6)
    original = _full_document_mask(mask, bounds, SIZE)
    assert np.array_equal(_roundtrip(mask, bounds, SIZE), original)


def test_a_shape_with_a_hole_round_trips_exactly():
    """The one shape a nonzero-winding fill or a hole-dropping trace would
    fail: an even-odd reader has to combine the outer loop and the inner one,
    not fill each independently."""
    mask = np.ones((8, 8), dtype=bool)
    mask[3:5, 3:5] = False
    bounds = Rect(2, 2, 8, 8)
    original = _full_document_mask(mask, bounds, SIZE)
    assert np.array_equal(_roundtrip(mask, bounds, SIZE), original)


def test_two_disjoint_blobs_round_trip_exactly():
    """The one shape a tracer that assumes a single loop would fail."""
    mask = np.zeros((10, 10), dtype=bool)
    mask[1:4, 1:4] = True
    mask[6:9, 6:9] = True
    bounds = Rect(0, 0, 10, 10)
    original = _full_document_mask(mask, bounds, SIZE)
    assert np.array_equal(_roundtrip(mask, bounds, SIZE), original)


def test_a_single_pixel_round_trips():
    mask = np.ones((1, 1), dtype=bool)
    bounds = Rect(4, 4, 1, 1)
    original = _full_document_mask(mask, bounds, SIZE)
    assert np.array_equal(_roundtrip(mask, bounds, SIZE), original)


def test_the_polygon_list_names_grid_corners_not_pixel_centres():
    """A single pixel at (2, 4) is the four corners around it, not a value
    anywhere near its centre: the whole reason a pixel-aligned selection
    produces integer vertices with nothing fractional in them."""
    mask = np.ones((1, 1), dtype=bool)
    bounds = Rect(2, 4, 1, 1)
    data = mask_to_polygon_json(mask, bounds)
    (loop,) = data["polygonList"]
    points = [int(v) for v in loop.split(",")]
    assert set(zip(points[0::2], points[1::2])) == {(2, 4), (3, 4), (3, 5), (2, 5)}


def test_an_empty_mask_gives_an_empty_polygon_list():
    mask = np.zeros((4, 4), dtype=bool)
    bounds = Rect(0, 0, 4, 4)
    assert mask_to_polygon_json(mask, bounds) == {"polygonList": []}


def test_an_empty_polygon_list_reads_back_as_no_selection():
    assert polygon_json_to_mask({"polygonList": []}, SIZE) is None


def test_a_polygon_entirely_outside_the_document_reads_back_as_no_selection():
    data = {"polygonList": ["100,100,110,100,110,110,100,110"]}
    assert polygon_json_to_mask(data, SIZE) is None


def test_a_polygon_is_clipped_to_the_document():
    """Pasting a shape copied from a larger canvas onto a smaller one keeps
    only the part that still fits, the same way a selection drag already
    clips to the canvas (`SelectionToolBase._rect_between`)."""
    data = {"polygonList": ["-5,-5,5,-5,5,5,-5,5"]}
    size = Size(3, 3)
    result = polygon_json_to_mask(data, size)
    assert result is not None
    bounds, mask = result
    assert bounds == Rect(0, 0, 3, 3)
    assert mask.all()


@pytest.mark.parametrize(
    "data",
    [
        "not a dict",
        {},
        {"polygonList": "not a list"},
        {"polygonList": [123]},
        {"polygonList": ["1,2,3"]},  # odd coordinate count
        {"polygonList": ["1,2,x,4,5,6"]},  # non-integer coordinate
    ],
)
def test_malformed_polygon_json_raises_rather_than_returning_none(data):
    with pytest.raises(SelectionJsonError):
        polygon_json_to_mask(data, SIZE)


@pytest.mark.parametrize(
    "data",
    [
        "not a dict",
        {},
        {"polygonList": "not a list"},
        {"polygonList": [123]},
        {"polygonList": ["1,2,3"]},
    ],
)
def test_looks_like_polygon_json_rejects_the_same_malformed_payloads(data):
    assert looks_like_polygon_json(data) is False


def test_looks_like_polygon_json_rejects_an_empty_list():
    assert looks_like_polygon_json({"polygonList": []}) is False


def test_looks_like_polygon_json_accepts_a_real_payload():
    mask = np.ones((3, 3), dtype=bool)
    data = mask_to_polygon_json(mask, Rect(0, 0, 3, 3))
    assert looks_like_polygon_json(data) is True


def test_mask_to_polygon_json_refuses_a_non_boolean_mask():
    mask = np.ones((3, 3), dtype=np.uint8)
    with pytest.raises(TypeError):
        mask_to_polygon_json(mask, Rect(0, 0, 3, 3))


def test_mask_to_polygon_json_refuses_a_mismatched_shape():
    mask = np.ones((3, 3), dtype=bool)
    with pytest.raises(ValueError):
        mask_to_polygon_json(mask, Rect(0, 0, 4, 4))
