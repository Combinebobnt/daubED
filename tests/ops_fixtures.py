"""Shared document fixtures for the operations tests, the same convention as
`tests/png_fixtures.py` and `tests/bmp_fixtures.py`: not a `test_*` module
itself, so it is never collected, only imported.

Split out of `test_ops.py` so `test_json_op.py` can build the same adversarial
document `InvertOperation`'s own tests use: the LUT-vs-builtin control is
only a real cross-check if both sides run on the identical fixture rather
than two documents that merely look similar.
"""

from __future__ import annotations

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.ops.base import MENU_EFFECTS, Operation


def adversarial_palette() -> Palette:
    """Short (not 256), `trns_length` different from both `len(palette)` and
    what deriving it from the data would produce, a transparent index away
    from 0, and a real partial-alpha ramp rather than one value.

    Every indexed fixture elsewhere in this suite puts the transparent index
    at 0, which makes "wrote to column 0" and "wrote to the transparent
    index" indistinguishable. This one keeps them apart on purpose.
    """
    entries = np.array(
        [
            [10, 20, 30, 255],  # 0: opaque
            [40, 50, 60, 64],  # 1: partial
            [70, 80, 90, 128],  # 2: partial
            [100, 110, 120, 192],  # 3: partial
            [0, 0, 0, 0],  # 4: fully transparent (not index 0)
            [130, 140, 150, 255],  # 5: opaque
            [160, 170, 180, 255],  # 6: opaque
            [190, 200, 210, 255],  # 7: opaque
        ],
        dtype=np.uint8,
    )
    # The last non-255 alpha is at index 4, so trimming trailing 255s would
    # derive 5. 6 is neither that nor len(palette) (8), so preserving,
    # deriving and padding-to-256 all disagree.
    return Palette(entries=entries, trns_length=6)


def indexed_doc(palette: Palette | None = None, *, w: int = 8, h: int = 6) -> Document:
    palette = palette if palette is not None else adversarial_palette()
    n = len(palette)
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, n, size=(h, w), dtype=np.uint8)
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=palette,
    )


def rgba_doc(*, w: int = 6, h: int = 4) -> Document:
    rng = np.random.default_rng(3)
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :, :3] = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    pixels[:, :, 3] = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def opaque_rgba_doc(*, w: int = 6, h: int = 4) -> Document:
    """`rgba_doc`'s random colours at alpha 255 throughout.

    For a feather control: at equal opaque alphas the premultiplied blend is a
    plain lerp, so "halfway between the original and the full edit" is exact.
    """
    document = rgba_doc(w=w, h=h)
    document.layers[0].pixels[:, :, 3] = 255
    return document


def half_feathered_selection(bounds: Rect) -> Selection:
    """A feathered selection over `bounds`: its left half at coverage 128,
    its right half at 255, and its bottom row at 64.

    The 64 row puts a False in the 50% shape, so `packed` is a real mask
    rather than None and the blend is not the only thing a revert can reach.
    """
    coverage = np.full((bounds.h, bounds.w), 255, dtype=np.uint8)
    coverage[:, : bounds.w // 2] = 128
    coverage[-1, :] = 64
    selection = Selection.from_coverage(bounds, coverage)
    assert selection.bounds == bounds and selection.packed is not None
    return selection


def assert_blended_through(
    after: np.ndarray, before: np.ndarray, full: np.ndarray, selection: Selection
) -> None:
    """`after` is `before` moved toward `full` (the unselected edit) by each
    pixel's coverage / 255, within one level, on opaque `(h, w, 4)` pixels.

    Also requires the partial pixels to be ones the edit moved by more than
    two levels, or a hard-gated result would pass there too.
    """
    height, width = before.shape[:2]
    coverage = selection.filled_coverage_window(Rect(0, 0, width, height))
    t = (coverage.astype(np.float64) / 255.0)[:, :, None]
    expected = before.astype(np.float64) + (full.astype(np.float64) - before) * t
    partial = (coverage > 0) & (coverage < 255)
    moved = (np.abs(full.astype(np.int64) - before).max(axis=2) > 2) & partial
    assert moved.sum() >= 4, "fixture has too few partial pixels the edit moves"
    np.testing.assert_allclose(after[partial], expected[partial], atol=1.0)
    np.testing.assert_array_equal(after[coverage == 255], full[coverage == 255])
    np.testing.assert_array_equal(after[coverage == 0], before[coverage == 0])


def multi_layer_rgba_doc(*, w: int = 6, h: int = 4) -> Document:
    """Two visible RGBA layers with partial alpha, so a composite of this
    document goes through the real blend rather than `flatten_rgba`'s
    single-plain-layer short-circuit.

    Needed because every other RGBA fixture here has exactly one layer, so a
    test written against one of those silently never exercises the blend at
    all and reports as covering it.
    """
    rng = np.random.default_rng(11)
    layers = []
    for index in range(2):
        pixels = np.zeros((h, w, 4), dtype=np.uint8)
        pixels[:, :, :3] = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        # Partial alpha throughout, with 0 and 255 present so the edges of the
        # blend are covered too.
        pixels[:, :, 3] = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        pixels[0, 0, 3] = 0
        pixels[0, 1, 3] = 255
        layers.append(Layer(pixels=pixels, name=f"L{index}"))
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=layers, active_index=1)


def multi_layer_indexed_doc(*, w: int = 8, h: int = 6) -> Document:
    """Two indexed layers over `adversarial_palette`, whose transparent index
    is 4 rather than 0, with the top one active."""
    palette = adversarial_palette()
    rng = np.random.default_rng(19)
    layers = [
        Layer(pixels=rng.integers(0, len(palette), size=(h, w), dtype=np.uint8), name=f"L{i}")
        for i in range(2)
    ]
    return Document(
        size=Size(w, h), kind=PixelKind.INDEX8, layers=layers, palette=palette, active_index=1
    )


class RowFillOperation(Operation):
    """A throwaway long-running operation: paints the active layer one row
    per step, reporting after each, and exists only to exercise the
    progress and cancellation seam without a real slow effect.

    It keeps the discipline a real one must: build into a working copy and
    assign back only once the loop has finished, so a `Cancelled` raised
    from `report` unwinds past the assign-back and the layer is untouched.
    Never registered; a test hands an instance straight to a window.
    """

    name = "row_fill"
    title = "Row Fill"
    menu = MENU_EFFECTS
    status_tip = "Paints the active layer one row at a time."
    long_running = True

    #: Written into every channel of every pixel.
    VALUE = 77

    def apply(self, document, values, progress) -> bool:
        index = document.active_index
        layer = document.layers[index]
        working = layer.pixels.copy()
        rows = working.shape[0]
        for row in range(rows):
            working[row] = self.VALUE
            progress.report(row + 1, rows)
        if np.array_equal(working, layer.pixels):
            return False
        before = layer.clone_content()
        layer.pixels[...] = working
        layer.touch()
        commands.record_snapshot(document, before, index, description=self.title)
        return True


class FakeAlphaThresholdOperation(Operation):
    """A test-only alpha op: every alpha below `threshold` becomes 0. Never
    registered. Its preview and its `apply` share `_build`."""

    name = "fake_alpha_threshold"
    title = "Fake Alpha Threshold"
    menu = MENU_EFFECTS
    status_tip = "Zeroes every alpha below a threshold."

    @staticmethod
    def _build(values):
        threshold = int(values.get("threshold", 128))

        def transform(alpha: np.ndarray) -> np.ndarray:
            return np.where(alpha < threshold, 0, alpha).astype(np.uint8)

        return transform

    def preview_alpha_transform(self, values, document):
        return self._build(values)

    def apply(self, document, values) -> bool:
        from daubed.ops.alpha_space import apply_alpha_transform

        return apply_alpha_transform(document, self._build(values), description=self.title)


def _shift_gather(pixels: np.ndarray, rect: Rect, dx: int) -> np.ndarray:
    """`pixels` over `rect`, each pixel taken from `dx` columns to its left,
    clamped at the canvas edge. Reads outside `rect`, which is the point."""
    w = pixels.shape[1]
    xs = np.clip(np.arange(rect.x, rect.x + rect.w) - dx, 0, w - 1)
    ys = np.arange(rect.y, rect.y + rect.h)
    return pixels[ys[:, None], xs[None, :]]


class FakeShiftOperation(Operation):
    """A test-only spatial op for `preview_window`: shifts the active layer
    `dx` columns right, inside the selection only. Works on either kind.

    `apply` masks through `Selection.to_mask` and `render` through
    `Selection.window`, two separate routes on purpose: a `render` that
    skipped its mask would otherwise be matched by an `apply` sharing the
    skip, and the preview-equals-commit check could not go red.
    """

    name = "fake_shift"
    title = "Fake Shift"
    menu = MENU_EFFECTS
    status_tip = "Shifts the active layer right."

    #: Set by a positive-control test to drop the selection mask in `render`.
    skip_render_mask = False

    def preview_window(self, values, document):
        dx = int(values.get("dx", 1))
        layer = document.layers[document.active_index]
        selection = document.selection
        skip = self.skip_render_mask

        def render(rect: Rect) -> np.ndarray:
            shifted = _shift_gather(layer.pixels, rect, dx)
            mask = None if selection is None or skip else selection.window(rect)
            if mask is None:
                return shifted
            original = layer.pixels[rect.slices()]
            if shifted.ndim == 3:
                mask = mask[:, :, None]
            return np.where(mask, shifted, original)

        return render

    def apply(self, document, values) -> bool:
        dx = int(values.get("dx", 1))
        index = document.active_index
        layer = document.layers[index]
        shifted = _shift_gather(layer.pixels, Rect.from_size(document.size), dx)
        if document.selection is not None:
            mask = document.selection.to_mask(document.size)
            if shifted.ndim == 3:
                mask = mask[:, :, None]
            shifted = np.where(mask, shifted, layer.pixels)
        if np.array_equal(shifted, layer.pixels):
            return False
        before = layer.clone_content()
        layer.pixels[...] = shifted
        layer.touch()
        commands.record_snapshot(document, before, index, description=self.title)
        return True


__all__ = [
    "FakeAlphaThresholdOperation",
    "FakeShiftOperation",
    "RowFillOperation",
    "adversarial_palette",
    "indexed_doc",
    "multi_layer_rgba_doc",
    "rgba_doc",
]
