"""One layer's own content as a small image, and the cache that keeps it.

**A layer's content, not a composite.** `core.flatten` is the wrong path for a
thumbnail: it skips hidden layers, scales by opacity and applies blend modes,
so a hidden layer would thumbnail blank. A thumbnail shows what the layer
holds, whatever the stack does with it.

**Subsample first, then expand.** The layer is sampled with a stride chosen so
the sampled image is at most twice the box on its long side, and only those
samples are expanded to colour. Cost is therefore O(box^2) whatever the canvas
size, with no canvas-sized transient: expanding a 5000x5000 layer and then
scaling it down would allocate 100 MB to show 32x32 pixels. Sampling is
nearest, never averaged, because indices are authoritative: averaging two
indices names a third colour that appears nowhere in the layer, and the
transparent index renders transparent through its palette entry rather than
by colour, so an opaque entry duplicating its RGB stays opaque.

**The cache key is `(revision, palette hash, kind, box, ratio)`.** `revision`
moves on every pixel write and every scalar field change, so a rename or
visibility toggle re-renders its one layer too; that over-invalidation is
accepted since a render is cheap. The palette hash is the part that is easy to
leave out: a palette edit bumps no layer's revision, so without it every
indexed thumbnail would keep showing the old colours. Undoing a structural edit
re-inserts the same `Layer` objects, so every entry still hits; a pixel undo
touches its one layer, so exactly one misses.

**The cache renders at the device pixel ratio.** `box` is logical pixels; the
image is `device_box(box, ratio)` device pixels tagged with `ratio`, so a
HiDPI screen shows one image pixel per screen pixel instead of a 1x image
scaled up soft. The render itself only ever sees the device box, so it is
still subsample-first and its cost is the device box's area. The ratio is in
the key because the same box at another ratio is a different image: a window
moved to another screen must not keep showing the previous screen's entry.

**A sync can be held to a time budget.** `sync_within` renders misses in the
order it is handed them until the budget is spent and returns the rest as
pending, so a caller can spread a cold rebuild (a document switch, a size
change) over several event-loop turns instead of stalling one. It always
renders at least one miss whatever the clock says, so a path that misses a
single layer (a stroke, a pixel undo) is synchronous by construction, and a
caller re-syncing until nothing is pending always makes progress. A pending
layer carries its entry's previous image where there is one, so the caller
can keep showing that rather than a blank.
"""

from __future__ import annotations

import time
from math import ceil, floor, inf

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QImage

from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.render.buffers import ArgbBuffer, pack_premultiplied


def sample_step(width: int, height: int, box: int) -> int:
    """The stride that leaves the long side at most `2 * box` samples."""
    return max(1, ceil(max(width, height) / (2 * box)))


def device_box(box: int, ratio: float) -> int:
    """`box` logical pixels at `ratio`, in device pixels.

    Rounded half up as `qRound` does, because that is how Qt sizes the pixmap
    it asks an icon for (`QSize * qreal`): at 1.5 a 35px box is 53, where
    Python's `round` would say 52 and the icon would be rescaled by one pixel.
    """
    return max(1, floor(box * ratio + 0.5))


def thumbnail_size(width: int, height: int, box: int) -> tuple[int, int]:
    """The size `render_layer_thumbnail` returns for a `width` x `height`
    layer at `box`, without rendering it; `(0, 0)` for an empty layer.

    The same arithmetic as the render: the sampled size, then the fit
    `QImage.scaled` makes of it, which never lets a side reach 0.
    """
    if width == 0 or height == 0:
        return (0, 0)
    step = sample_step(width, height, box)
    fitted = QSize(ceil(width / step), ceil(height / step)).scaled(
        box, box, Qt.KeepAspectRatio
    )
    return (max(1, fitted.width()), max(1, fitted.height()))


def render_layer_thumbnail(layer: Layer, palette: Palette | None, box: int) -> QImage:
    """`layer`'s pixels fitted to a `box`-square, ARGB32 premultiplied.

    Transparent where the layer is; painting a backdrop behind it is the
    caller's decision. A layer smaller than the box is scaled up without
    filtering so pixel art stays crisp; a larger one is shrunk smoothly.
    """
    if box < 1:
        raise ValueError(f"thumbnail box must be at least 1, got {box}")
    height, width = layer.pixels.shape[:2]
    if width == 0 or height == 0:
        return QImage()

    step = sample_step(width, height, box)
    sampled = layer.pixels[::step, ::step]
    if layer.kind is PixelKind.INDEX8:
        if palette is None:
            raise ValueError("an indexed layer needs its document's palette")
        packed = palette.lut_premul[sampled]
    else:
        packed = pack_premultiplied(sampled)

    buffer = ArgbBuffer(Size(packed.shape[1], packed.shape[0]))
    buffer.array[...] = packed
    mode = (
        Qt.FastTransformation
        if width <= box and height <= box
        else Qt.SmoothTransformation
    )
    scaled = buffer.image.scaled(box, box, Qt.KeepAspectRatio, mode)
    # The copy is what makes returning this safe. `buffer` dies with this call
    # and its QImage views numpy memory, and `scaled` returns a shallow share
    # of that same memory when the target size equals the source's exactly.
    return scaled.copy()


class LayerThumbnailCache:
    """`layer.uid -> (key, QImage)`, rendering only on a key miss.

    Keyed by uid rather than held on whatever widget shows the image, because
    a list rebuilt on every undo would otherwise throw every thumbnail away.
    """

    def __init__(self) -> None:
        self._entries: dict[int, tuple[tuple, QImage]] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, uid: object) -> bool:
        return uid in self._entries

    @staticmethod
    def key(
        layer: Layer, palette_hash: int | None, box: int, ratio: float = 1.0
    ) -> tuple:
        # An RGBA layer never reads the palette, so its key must not move
        # when the palette does.
        kind = layer.kind
        return (
            layer.revision,
            palette_hash if kind is PixelKind.INDEX8 else None,
            kind,
            box,
            float(ratio),
        )

    def thumbnail(
        self,
        layer: Layer,
        palette: Palette | None,
        box: int,
        palette_hash: int | None = None,
        ratio: float = 1.0,
    ) -> QImage:
        """The cached thumbnail for `layer`, rendering it on a miss.

        `box` is logical; the image is `device_box(box, ratio)` device pixels
        with its `devicePixelRatio` set to `ratio`. `palette_hash` lets a
        caller walking many layers hash the palette once; it defaults to
        hashing `palette` here.
        """
        if palette_hash is None and palette is not None:
            palette_hash = hash(palette)
        key = self.key(layer, palette_hash, box, ratio)
        entry = self._entries.get(layer.uid)
        if entry is not None and entry[0] == key:
            return entry[1]
        return self._render(layer, palette, box, ratio, key)

    def _render(
        self, layer: Layer, palette: Palette | None, box: int, ratio: float, key: tuple
    ) -> QImage:
        image = render_layer_thumbnail(layer, palette, device_box(box, ratio))
        image.setDevicePixelRatio(ratio)
        self._entries[layer.uid] = (key, image)
        return image

    def sync(
        self, layers, palette: Palette | None, box: int, ratio: float = 1.0
    ) -> dict[int, QImage]:
        """Thumbnails for every layer in `layers`, by uid, and prune the rest.

        Pruning to exactly the layers passed is what keeps the cache bounded
        by one document: switching documents drops the previous one's entries
        instead of accumulating every layer ever shown.
        """
        return self.sync_within(layers, palette, box, ratio)[0]

    def sync_within(
        self,
        layers,
        palette: Palette | None,
        box: int,
        ratio: float = 1.0,
        budget_s: float = inf,
        clock=time.perf_counter,
        min_renders: int = 1,
    ) -> tuple[dict[int, QImage], dict[int, QImage | None]]:
        """`sync`, rendering misses only until `budget_s` seconds have passed.

        `layers` is in priority order: hits are returned whatever the budget,
        and misses render in that order, always at least `min_renders` of
        them (one by default, so a single miss is never deferred). Returns
        `(images, pending)`: `images` by uid for every layer that has a
        current thumbnail, and `pending` the misses left unrendered, in the
        order passed, each mapped to the entry's previous image or to None
        where the cache has none. Prunes to the layers passed, pending ones
        included, so a pending layer keeps its previous image.
        """
        palette_hash = None if palette is None else hash(palette)
        start = clock()
        images: dict[int, QImage] = {}
        pending: dict[int, QImage | None] = {}
        rendered = 0
        for layer in layers:
            key = self.key(layer, palette_hash, box, ratio)
            entry = self._entries.get(layer.uid)
            if entry is not None and entry[0] == key:
                images[layer.uid] = entry[1]
            elif pending or (rendered >= min_renders and clock() - start >= budget_s):
                pending[layer.uid] = None if entry is None else entry[1]
            else:
                images[layer.uid] = self._render(layer, palette, box, ratio, key)
                rendered += 1
        for uid in [
            uid for uid in self._entries if uid not in images and uid not in pending
        ]:
            del self._entries[uid]
        return images, pending

    def clear(self) -> None:
        self._entries.clear()
