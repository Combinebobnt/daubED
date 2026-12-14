"""ArgbBuffer and pack_premultiplied.

No `qapp` fixture anywhere in this file, deliberately: QImage is a QtGui type
that works without a QApplication, and depending on one here would hide the
fact that the buffer layer needs no running application.
"""

import numpy as np
import pytest
from PyQt5.QtGui import QImage

from daubed.core.geometry import Size
from daubed.core.palette import Palette, _premultiply
from daubed.render.buffers import QIMAGE_FORMAT, ArgbBuffer, pack_premultiplied


def read_back(image: QImage, x: int, y: int) -> int:
    """The uint32 Qt actually sees at (x, y), read through Qt's own accessor
    rather than through the numpy array, otherwise the test only proves
    numpy agrees with itself."""
    return image.pixel(x, y) & 0xFFFFFFFF


# ----------------------------------------------------------------------
# Allocation and lifetime
# ----------------------------------------------------------------------


def test_buffer_allocates_requested_size_and_format():
    buf = ArgbBuffer(Size(7, 3))
    assert buf.size == Size(7, 3)
    assert buf.array.shape == (3, 7)
    assert buf.array.dtype == np.uint32
    assert buf.image.width() == 7
    assert buf.image.height() == 3
    assert buf.image.format() == QIMAGE_FORMAT


def test_image_views_the_same_memory_as_the_array():
    buf = ArgbBuffer(Size(4, 4))
    buf.array[2, 3] = 0xFF804020
    assert read_back(buf.image, 3, 2) == 0xFF804020


@pytest.mark.parametrize("width", [1, 3, 5, 7, 9, 13, 17, 31, 33])
def test_stride_is_correct_at_odd_widths(width):
    """The stride-less QImage constructor infers a stride from the width and
    gets it wrong for layouts Qt would pad. An off-by-one stride shears the
    image diagonally, which is why every row is checked, not just one."""
    height = 5
    buf = ArgbBuffer(Size(width, height))
    assert buf.image.bytesPerLine() == 4 * width

    # A value that differs per row and per column, so a sheared read cannot
    # coincidentally match.
    for y in range(height):
        for x in range(width):
            buf.array[y, x] = 0xFF000000 | (y << 8) | x

    for y in range(height):
        for x in range(width):
            assert read_back(buf.image, x, y) == 0xFF000000 | (y << 8) | x


def test_resize_reallocates_and_reports_change():
    buf = ArgbBuffer(Size(4, 4))
    first = buf.array
    assert buf.resize(Size(8, 2)) is True
    assert buf.array is not first
    assert buf.size == Size(8, 2)
    assert buf.array.shape == (2, 8)
    assert buf.image.width() == 8


def test_resize_to_the_same_size_is_a_no_op():
    """A caller that resizes every paint must not reallocate every paint:
    each reallocation invalidates every outstanding QImage."""
    buf = ArgbBuffer(Size(4, 4))
    first_array, first_image = buf.array, buf.image
    assert buf.resize(Size(4, 4)) is False
    assert buf.array is first_array
    assert buf.image is first_image


def test_resize_leaves_a_usable_image_that_reads_back():
    """The lifetime rule says an image must not outlive a resize. The
    guarantee in the other direction is that the image obtained *after* a
    resize is immediately valid: this is the use-after-resize sequence, not
    just 'resize drops the image'."""
    buf = ArgbBuffer(Size(4, 4))
    buf.array[0, 0] = 0xFF112233
    buf.resize(Size(6, 6))
    assert buf.array[0, 0] == 0  # fresh allocation, zeroed
    buf.array[5, 5] = 0xFFAABBCC
    assert read_back(buf.image, 5, 5) == 0xFFAABBCC


def test_zero_extent_gives_a_null_image_rather_than_raising():
    """QImage refuses zero extents. A null image is the honest representation
    of 'nothing to draw', and drawImage on it is a documented no-op, so
    callers need no special case."""
    buf = ArgbBuffer(Size(0, 0))
    assert buf.is_empty
    assert buf.image.isNull()
    assert buf.array.size == 0


# ----------------------------------------------------------------------
# Premultiplication
# ----------------------------------------------------------------------


def test_pack_premultiplied_matches_hand_computed_values():
    """Hand-computed, not derived from the implementation, otherwise this
    asserts the code equals itself."""
    rgba = np.array([[[200, 100, 50, 128]]], dtype=np.uint8)
    packed = pack_premultiplied(rgba)
    # (200*128 + 127)//255 = 100, (100*128 + 127)//255 = 50,
    # (50*128 + 127)//255 = 25
    assert packed[0, 0] == (128 << 24) | (100 << 16) | (50 << 8) | 25


def test_pack_premultiplied_matches_the_uint32_formula_on_every_pair():
    """Every `(c, a)` pair, against the formula evaluated in uint32 where it
    cannot overflow. Each channel gets a different permutation of `c`, so a
    channel swap or a wrong shift fails too."""
    c, a = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    rgba = np.stack([c, np.roll(c, 1, axis=0), np.roll(c, 7, axis=1), a], axis=-1)
    rgba = rgba.astype(np.uint8)

    wide = rgba.astype(np.uint32)
    alpha = wide[:, :, 3]
    expected = alpha << 24
    for channel, shift in ((0, 16), (1, 8), (2, 0)):
        expected |= ((wide[:, :, channel] * alpha + 127) // 255) << shift

    packed = pack_premultiplied(rgba)
    assert packed.dtype == np.uint32
    np.testing.assert_array_equal(packed, expected)


def test_pack_premultiplied_opaque_is_the_identity_on_colour():
    rgba = np.array([[[10, 20, 30, 255]]], dtype=np.uint8)
    assert pack_premultiplied(rgba)[0, 0] == 0xFF0A141E


def test_pack_premultiplied_zero_alpha_is_fully_transparent():
    rgba = np.array([[[200, 100, 50, 0]]], dtype=np.uint8)
    assert pack_premultiplied(rgba)[0, 0] == 0


def test_pack_premultiplied_agrees_with_the_palette_lut():
    """The load-bearing cross-check: an indexed document expands through
    `Palette.lut_premul`, an RGBA one through `pack_premultiplied`. If the two
    round differently, the same picture looks different depending on which
    kind of document it is stored as."""
    rng = np.random.default_rng(20260814)
    entries = rng.integers(0, 256, size=(256, 4), dtype=np.uint8)
    palette = Palette(entries=entries, trns_length=256)

    from_lut = palette.lut_premul[np.arange(256, dtype=np.uint8)]
    from_pack = pack_premultiplied(entries.reshape(1, 256, 4))[0]
    np.testing.assert_array_equal(from_lut, from_pack)
    # And both against the palette module's own helper, so a change to either
    # rounding rule breaks here rather than on screen.
    np.testing.assert_array_equal(from_pack, _premultiply(entries))


def test_packed_values_read_back_through_qt_unchanged():
    """End to end: straight RGBA -> pack -> buffer -> what Qt reports."""
    rgba = np.array([[[200, 100, 50, 128], [0, 0, 0, 255]]], dtype=np.uint8)
    buf = ArgbBuffer(Size(2, 1))
    buf.array[:] = pack_premultiplied(rgba)
    assert read_back(buf.image, 0, 0) == (128 << 24) | (100 << 16) | (50 << 8) | 25
    assert read_back(buf.image, 1, 0) == 0xFF000000


@pytest.mark.parametrize(
    "bad, message",
    [
        (np.zeros((4, 4), dtype=np.uint8), "h, w, 4"),
        (np.zeros((4, 4, 3), dtype=np.uint8), "h, w, 4"),
    ],
)
def test_pack_premultiplied_rejects_wrong_shapes(bad, message):
    with pytest.raises(ValueError, match=message):
        pack_premultiplied(bad)


def test_pack_premultiplied_rejects_wrong_dtype():
    with pytest.raises(TypeError, match="uint8"):
        pack_premultiplied(np.zeros((2, 2, 4), dtype=np.uint16))
