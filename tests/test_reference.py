import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.reference import (
    ReferenceSize,
    fitted_rect,
    pick_from_reference,
)
from daubed.io import daub_doc, gif_doc
from daubed.io.reference import load_reference


def _palette_transparent_at_5() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0] = (200, 20, 20, 255)
    entries[1] = (20, 20, 200, 255)
    entries[2] = (20, 200, 20, 255)
    entries[3] = (250, 250, 250, 255)
    entries[5] = (10, 10, 10, 0)
    return Palette(entries=entries, trns_length=6)


def test_a_layered_indexed_daub_loads_as_one_flattened_buffer(tmp_path):
    palette = _palette_transparent_at_5()
    bottom = np.full((2, 3), 0, dtype=np.uint8)
    top = np.full((2, 3), 5, dtype=np.uint8)
    top[0, 0] = 1
    doc = Document(Size(3, 2), PixelKind.INDEX8,
                   [Layer(bottom, "Base"), Layer(top, "Top")], palette=palette)
    path = tmp_path / "two.daub"
    daub_doc.save(doc, path)

    pixels = load_reference(path)

    assert pixels.shape == (2, 3, 4) and pixels.dtype == np.uint8
    assert tuple(pixels[0, 0]) == (20, 20, 200, 255)
    assert tuple(pixels[1, 2]) == (200, 20, 20, 255)


def test_an_animated_gif_gives_its_first_frame_not_every_frame_stacked(tmp_path):
    palette = _palette_transparent_at_5()
    first = np.full((4, 4), 5, dtype=np.uint8)
    first[1, 1] = 0
    second = np.full((4, 4), 2, dtype=np.uint8)
    doc = Document(Size(4, 4), PixelKind.INDEX8, [
        Layer(first, "Frame 1", frame=FrameInfo(delay_ms=100)),
        Layer(second, "Frame 2", frame=FrameInfo(delay_ms=100)),
    ], palette=palette, loop_count=0)
    path = tmp_path / "anim.gif"
    gif_doc.save(doc, path)

    pixels = load_reference(path)

    assert tuple(pixels[1, 1, :3]) == (200, 20, 20)
    assert pixels[0, 0, 3] == 0


def test_fit_centres_a_wide_reference_on_a_square_document():
    x, y, w, h = fitted_rect((200, 100), (64, 64), ReferenceSize.FIT)
    assert (x, y, w, h) == pytest.approx((0.0, 16.0, 64.0, 32.0))


def test_fit_and_actual_both_take_the_offset():
    assert fitted_rect((200, 100), (64, 64), ReferenceSize.FIT, (3, -2)) == \
        pytest.approx((3.0, 14.0, 64.0, 32.0))
    assert fitted_rect((200, 100), (64, 64), ReferenceSize.ACTUAL, (3, -2)) == \
        pytest.approx((3.0, -2.0, 200.0, 100.0))


def test_an_indexed_pick_never_lands_on_the_transparent_index_even_on_its_exact_rgb():
    palette = _palette_transparent_at_5()
    result = pick_from_reference((10, 10, 10, 255), PixelKind.INDEX8, palette)
    assert result.value != 5
    assert result.value in palette.eligible_indices()
    assert "nearest to #0a0a0a" in result.message


def test_an_exact_indexed_pick_says_so_without_the_nearest_clause():
    result = pick_from_reference((20, 200, 20, 255), PixelKind.INDEX8,
                                 _palette_transparent_at_5())
    assert result.value == 2
    assert result.message == "Picked index 2 from the reference."


def test_an_indexed_pick_ignores_the_reference_alpha():
    result = pick_from_reference((200, 20, 20, 40), PixelKind.INDEX8,
                                 _palette_transparent_at_5())
    assert result.value == 0


def test_a_truecolour_pick_gives_the_reference_rgba_exactly():
    result = pick_from_reference((1, 2, 3, 77), PixelKind.RGBA8)
    assert result.value == (1, 2, 3, 77)


@pytest.mark.parametrize("kind", [PixelKind.INDEX8, PixelKind.RGBA8])
def test_a_transparent_reference_pixel_picks_nothing(kind):
    result = pick_from_reference((9, 9, 9, 0), kind, _palette_transparent_at_5())
    assert result.value is None
    assert result.message == "Nothing picked: that reference pixel is transparent."
