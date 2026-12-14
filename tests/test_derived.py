import numpy as np

from daubed.core.derived import flattened_truecolour_copy
from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection


def test_indexed_copy_keeps_partial_alpha_and_does_not_treat_index_zero_as_a_hole():
    entries = np.array([
        [23, 7, 200, 255], [190, 2, 0, 76], [0, 0, 0, 255],
        [0, 0, 0, 255], [0, 0, 0, 255], [190, 2, 0, 0],
    ], dtype=np.uint8)
    before = np.array([[0, 5, 1]], dtype=np.uint8)
    source = Document(Size(3, 1), PixelKind.INDEX8, [Layer(before.copy(), "Height")],
                      palette=Palette(entries.copy(), trns_length=6))
    result = flattened_truecolour_copy(source, layer_name="Normal map")

    assert result.kind is PixelKind.RGBA8 and result.palette is None
    np.testing.assert_array_equal(result.active_layer.pixels, entries[before])
    result.active_layer.pixels[:] = 0
    np.testing.assert_array_equal(source.active_layer.pixels, before)
    np.testing.assert_array_equal(source.palette.entries, entries)
    assert not source.history.can_undo


def test_truecolour_copy_takes_the_saved_composite_but_not_source_metadata():
    bottom = np.full((2, 3, 4), (90, 100, 110, 255), dtype=np.uint8)
    top = np.full_like(bottom, (10, 20, 30, 130))
    source = Document(Size(3, 2), PixelKind.RGBA8,
                      [Layer(bottom, "Base"), Layer(top, "Height", opacity=0.5)],
                      offsets=Point(7, -14), selection=Selection.from_rect(Rect(1, 0, 1, 1)))
    result = flattened_truecolour_copy(source, layer_name="Normal map")

    assert len(result.layers) == 1 and result.active_layer.name == "Normal map"
    assert result.size == source.size
    assert result.offsets is result.selection is result.source is None
    assert not result.history.can_undo and not source.history.can_undo
    np.testing.assert_array_equal(result.active_layer.pixels, save_flatten(source))
    assert not np.array_equal(result.active_layer.pixels, bottom)
    assert not np.shares_memory(result.active_layer.pixels, bottom)
