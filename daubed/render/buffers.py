"""The one thing in the program that allocates display pixels.

Ownership chain, stated once here because every other module in `render/`
assumes it:

    MainWindow      -> Document, DocumentCompositor
    DocumentCompositor -> ArgbBuffer (+ the Document by reference)
    ArgbBuffer      -> the numpy uint32 array AND the QImage over it
    CanvasItem      -> the DocumentCompositor only

`ArgbBuffer` is the only allocation point and `resize()` is the only
reallocation point. Nothing else in `render/` creates a QImage over a numpy
array, so there is exactly one place where the lifetime rule below has to hold.

**Reconciling this with AGENTS.md's hard rule.** That rule says anything Qt
paints *into* must be Qt-allocated and wrapped once via `bits()`. This module
does the reverse (numpy allocates, QImage wraps) and that is safe only
because this buffer is **never a paint target**. Qt merely reads it as a
`drawImage` source. The moment someone makes it a target the safety collapses
silently: Qt detaches and copies on the first write, after which the numpy view
and the QImage disagree with no error anywhere. So: never a QPainter target,
never `fill()`, never `convertToFormat()`, never `setPixel()`. The
checkerboard, the extent outline and the pixel grid are painted onto the
*painter* in `CanvasItem.paint()`, on top of the drawn image, not into this
buffer.

**Lifetime rule, the one that bites.** `ArgbBuffer.image` (and so
`DocumentCompositor.composite()`'s return value) is valid only within the call
that asked for it. Call it inside `paint()` and use it there; never cache it on
a widget. A QImage that outlives a `resize()` points at a numpy array that has
been freed, and reading it is a use-after-free that usually renders garbage
rather than crashing, which is worse, because it looks like a rendering bug.
"""

from __future__ import annotations

import sys

import numpy as np
from PyQt5.QtGui import QImage

from daubed.core.geometry import Size

if sys.byteorder != "little":
    # Not a crash: a big-endian host would silently render every image with
    # its channels reversed, because the (a<<24)|(r<<16)|(g<<8)|b packing this
    # module and core/palette.py share assumes a little-endian reading of the
    # uint32. Fixing it means byte-swapping on the way into the QImage; until
    # someone has such a machine to test on, refusing to start is honest.
    raise ImportError(
        "daubed's display path assumes a little-endian host: ARGB32 pixels are "
        "packed as a uint32 and handed to Qt without a byte swap. Running here "
        "would render every image with its colour channels reversed."
    )

#: The one Qt image format the program displays. Both document kinds composite
#: to this same layout (indexed via the palette's premultiplied LUT, RGBA via
#: pack_premultiplied), so there is one buffer type and one format, and the
#: two backends cannot drift apart in how their output is interpreted.
QIMAGE_FORMAT = QImage.Format_ARGB32_Premultiplied

BYTES_PER_PIXEL = 4


class ArgbBuffer:
    """A (h, w) uint32 numpy array and a QImage viewing the same memory.

    The array is the writable side: compositor backends write into
    `.array`. The QImage is the read-only side handed to Qt.
    """

    def __init__(self, size: Size) -> None:
        self._size = Size(0, 0)
        self._array: np.ndarray | None = None
        self._image: QImage | None = None
        self.resize(size)

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    @property
    def size(self) -> Size:
        return self._size

    @property
    def array(self) -> np.ndarray:
        """The (h, w) uint32 buffer. Empty at zero extent, never None."""
        assert self._array is not None  # resize() always assigns
        return self._array

    @property
    def image(self) -> QImage:
        """The QImage over `array`. **Valid only until the next resize()**,
        see the module docstring."""
        assert self._image is not None  # resize() always assigns
        return self._image

    @property
    def is_empty(self) -> bool:
        return self._size.is_empty

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def resize(self, size: Size) -> bool:
        """Reallocate to `size`. Returns whether anything actually changed.

        The no-op return matters: a resize that reallocates invalidates every
        outstanding QImage, so a caller that resizes on every paint would be
        handing Qt a fresh buffer each frame for no reason.
        """
        if size == self._size and self._array is not None:
            return False

        # Drop the QImage *before* releasing the array it views. Python's
        # ordering here is not incidental: rebinding _array first would leave
        # _image referencing freed memory for the moment in between, and a
        # garbage collection or a paint event in that window reads it.
        self._image = None
        self._array = None

        array = np.zeros((size.h, size.w), dtype=np.uint32)
        self._array = array
        self._image = self._wrap(array, size)
        self._size = size
        return True

    @staticmethod
    def _wrap(array: np.ndarray, size: Size) -> QImage:
        """Build the QImage over `array`.

        The explicit stride is not optional. QImage's stride-less constructor
        infers a stride from the width, and infers it wrong for any layout Qt
        would have padded differently. Passing `4 * w` from the array we
        actually allocated is what makes odd widths correct.
        """
        if size.is_empty:
            # QImage refuses zero extents, and a null QImage is the honest
            # representation of "there is nothing to draw". drawImage on a
            # null image is a documented no-op, so callers need no special case.
            return QImage()

        # ascontiguousarray is a no-op on the array we allocated, and a real
        # copy on anything else, which is exactly the guarantee QImage needs,
        # since it indexes by raw stride and cannot see a non-contiguous view.
        contiguous = np.ascontiguousarray(array)
        assert contiguous is array, "the buffer must not be silently copied"
        return QImage(
            contiguous.data,
            size.w,
            size.h,
            BYTES_PER_PIXEL * size.w,
            QIMAGE_FORMAT,
        )

    def __repr__(self) -> str:
        return f"ArgbBuffer({self._size.w}x{self._size.h})"


def pack_premultiplied(rgba: np.ndarray) -> np.ndarray:
    """Pack (h, w, 4) uint8 **straight** RGBA into (h, w) uint32 ARGB32
    premultiplied.

    daubED stores straight alpha throughout, by design; Qt's only
    fast blend format is premultiplied. Wrapping straight bytes as
    premultiplied without this step does not error: it haloes every soft
    edge, which is easy to mistake for an anti-aliasing artifact.

    Rounds `(c * a + 127) // 255`, matching `core/palette.py`'s `_premultiply`
    exactly. That is what makes an indexed document and its RGBA equivalent
    display identically, which the tests assert rather than assume.

    The products are taken in uint16, since `c * a + 127` peaks at 65152:
    about 4x faster than widening all four channels to uint32 first, and
    pinned against that formula over every one of the 65536 `(c, a)` pairs.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"expected (h, w, 4) straight RGBA, got {rgba.shape}")
    if rgba.dtype != np.uint8:
        raise TypeError(f"expected uint8, got {rgba.dtype}")

    a = rgba[:, :, 3].astype(np.uint16)
    out = a.astype(np.uint32)
    out <<= 24
    for channel, shift in ((0, 16), (1, 8), (2, 0)):
        premul = rgba[:, :, channel] * a
        premul += 127
        premul //= 255
        out |= premul.astype(np.uint32) << shift
    return out
