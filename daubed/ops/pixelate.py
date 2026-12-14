"""Pixelate: block-replacement mosaic, Nearest or Average.

Every `Cell Size` x `Cell Size` block becomes one solid colour. **Nearest is
index-safe by construction**: each block's fill is the value of one pixel
already inside it (its own top-left corner, in absolute document
coordinates), never a blend, so an indexed document never gets a value the
block did not already contain. **Average** is the block's alpha-weighted
mean, truecolour only: averaging palette indices is arithmetic on labels
rather than colour, so an indexed document always runs Nearest and the
option greys there.

**Grid anchored to the document's own origin, `(0, 0)`, not to the write
region.** A selection that only covers part of a block must not shift which
pixels that block's neighbours are, the same reasoning `ops/drop_shadow.py`
already states for its own dither phase: an anchor that moved with the write
region would make the block grid crawl as a selection was resized or moved.

**Bypasses `core/transform.py`'s `resample_pixels` rather than composing two
calls through it.** Two `Resample.NEAREST` legs (shrink, then grow) would
sample each block's representative at the *nominal* full-cell centre, under
the pixel-centre convention that module documents, and a block truncated by
the canvas edge (the document's width or height is not a multiple of Cell
Size) has no pixel there: `resample_pixels` would answer with its zero fill,
which is exactly the invented, not-actually-in-the-block value this operation
exists to rule out. A direct gather instead picks each block's own top-left
pixel, which is always inside that block however the canvas divides, whether
the block is a full square or a clipped edge remainder. Average likewise sums
only the pixels a clipped block really has, rather than zero padding.

Same read/write geometry the other windowed effects use: a
selection narrows the *write*, never the read, since a block straddling the
selection edge still needs its whole neighbourhood to pick the same
representative an unselected pixelate of that block would. **Runs in index
space and does not refuse under a selection**, the same reasoning as
Morphology, Outline and Drop Shadow: this writes an existing index or alpha
value rather than inventing a colour between palette entries, so a selection
narrows it exactly as it narrows a brush stroke.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.history import commands
from daubed.core.layer import PixelKind
from daubed.core.options import ChoiceOption, IntOption, OptionState
from daubed.ops.base import CATEGORY_STYLIZE, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import masked_candidate

#: 8 is a visible mosaic on a typical 128x128 sprite without erasing it into
#: a handful of blocks. The range floors at 2 (1 would be a no-op, every
#: block a single pixel already) and caps at 64 (a block wider than most
#: sprites this program edits, past which the option stops doing anything a
#: user would call pixelation).
DEFAULT_CELL_SIZE = 8
CELL_SIZE_RANGE = (2, 64)

NEAREST = "nearest"
AVERAGE = "average"
DEFAULT_DOWNSAMPLE = NEAREST

#: Two, not the resize filters: a bilinear or bicubic sample at a block's
#: centre reads only its middle 4 or 16 pixels, so it is not a block colour.
DOWNSAMPLE_CHOICES = ((NEAREST, "Nearest"), (AVERAGE, "Average"))

AVERAGE_INDEXED_REASON = (
    "An indexed image keeps Nearest: an average of palette indices is "
    "arithmetic on labels, not on colours."
)


def _write_rect(document):
    """The write rect: the canvas, clipped to any selection's bounds."""
    doc_rect = document.rect
    selection = document.selection
    return doc_rect if selection is None else selection.bounds.intersect(doc_rect)


def _block_values(pixels: np.ndarray, write_rect, cell: int) -> np.ndarray:
    """Each cell in `write_rect`'s block-replacement value: the pixel at its
    own block's top-left corner, in `pixels`'s absolute coordinates.

    Reads from the whole `pixels` array, not a window cropped to
    `write_rect`, since a block's top-left corner can lie outside the write
    region when a selection cuts through the middle of a block: the same
    "read outside the write region, write only inside it" shape the other
    windowed effects use. A block's top-left corner is always
    a valid index into `pixels`: `(row // cell) * cell <= row` for every
    `row` inside the canvas, so it can never fall past the edge the way a
    block's nominal centre can for a canvas-truncated block.
    """
    rows = (np.arange(write_rect.y, write_rect.y + write_rect.h) // cell) * cell
    cols = (np.arange(write_rect.x, write_rect.x + write_rect.w) // cell) * cell
    return pixels[np.ix_(rows, cols)]


def _block_means(pixels: np.ndarray, write_rect, cell: int) -> np.ndarray:
    """Each cell in `write_rect`'s block average, over straight RGBA `pixels`.

    Alpha-weighted: colour is the premultiplied sum over the alpha sum, alpha
    the plain mean, so a transparent pixel's hidden RGB adds nothing. Read
    over whole blocks, `write_rect` expanded outward to the grid and clipped
    to the canvas, so a block cut by the rect or a selection averages the
    same pixels it would whole, and a canvas-truncated block only its own.
    """
    height, width = pixels.shape[:2]
    first_row, first_col = write_rect.y // cell, write_rect.x // cell
    top, left = first_row * cell, first_col * cell
    bottom = min(height, -(-write_rect.bottom // cell) * cell)
    right = min(width, -(-write_rect.right // cell) * cell)
    block = pixels[top:bottom, left:right].astype(np.float64)
    alpha = block[..., 3]
    weighted = np.concatenate((block[..., :3] * alpha[..., None], alpha[..., None]), axis=-1)
    row_starts = np.arange(0, bottom - top, cell)
    col_starts = np.arange(0, right - left, cell)
    sums = np.add.reduceat(np.add.reduceat(weighted, row_starts, axis=0), col_starts, axis=1)
    counts = np.outer(
        np.diff(np.append(row_starts, bottom - top)), np.diff(np.append(col_starts, right - left))
    )
    alpha_sum = sums[..., 3]
    means = np.zeros(sums.shape, dtype=np.float64)
    seen = alpha_sum[..., None] > 0
    np.divide(sums[..., :3], alpha_sum[..., None], out=means[..., :3], where=seen)
    means[..., 3] = alpha_sum / counts
    means = np.clip(np.rint(means), 0, 255).astype(np.uint8)
    means[means[..., 3] == 0, :3] = 0
    rows = np.arange(write_rect.y, write_rect.bottom) // cell - first_row
    cols = np.arange(write_rect.x, write_rect.right) // cell - first_col
    return means[np.ix_(rows, cols)]


def effective_downsample(value, document) -> str:
    """The downsample that actually runs: always Nearest on an indexed
    document, whatever is stored, since averaging indices means nothing."""
    if document is not None and document.kind is PixelKind.INDEX8:
        return NEAREST
    return str(value)


def pixelate_render(document, *, cell: int, downsample: str = NEAREST):
    """A `render(rect)`: the active layer's final pixels over `rect`, after
    selection masking, `(h, w, 4)` on truecolour or `(h, w)` indices.

    `apply` commits this over the whole write rect and the preview asks it
    for whatever the canvas exposes, so the two share one computation. Any
    `rect` gives the matching crop of the whole, since every block is read
    by its absolute position rather than by its place in `rect`.
    """
    gather = _block_means if downsample == AVERAGE else _block_values
    pixels = document.layers[document.active_index].pixels
    write_rect = _write_rect(document)
    selection = document.selection

    def render(rect: Rect) -> np.ndarray:
        final = pixels[rect.slices()].copy()
        region = rect.intersect(write_rect)
        if region.is_empty:
            return final
        original = pixels[region.slices()]
        candidate = gather(pixels, region, cell)
        candidate = masked_candidate(original, candidate, selection, region)
        final[Rect(region.x - rect.x, region.y - rect.y, region.w, region.h).slices()] = candidate
        return final

    return render


class PixelateOperation(Operation):
    name = "pixelate"
    title = "Pixelate..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_STYLIZE
    icon = "effect-pixelate"
    presets = True
    status_tip = (
        "Replace each block of pixels with one representative colour. "
        "An indexed image keeps its palette and its length."
    )

    def options_schema(self):
        minimum, maximum = CELL_SIZE_RANGE
        return (
            IntOption(
                name="cell_size",
                label="Cell Size",
                minimum=minimum,
                maximum=maximum,
                default=DEFAULT_CELL_SIZE,
                suffix=" px",
                tip="Block width and height; each block becomes one solid colour.",
                slider=True,
            ),
            ChoiceOption(
                name="downsample",
                label="Downsample",
                choices=DOWNSAMPLE_CHOICES,
                default=DEFAULT_DOWNSAMPLE,
                tip=(
                    "Nearest: the colour at each block's top-left corner. "
                    "Average: the block's mean colour (truecolour only). "
                    "A feathered selection on truecolour blends either "
                    "with the original at its edge."
                ),
            ),
        )

    def availability(self, document) -> Availability:
        # A pixel edit a selection genuinely narrows, exactly like Morphology,
        # Outline and Drop Shadow: this must not call refuse_indexed_selection.
        return Availability(True)

    def option_state(self, name: str, document=None) -> OptionState:
        """Downsample greys on an indexed document and shows Nearest, the one
        that runs there, whatever is stored."""
        if name == "downsample" and document is not None and document.kind is PixelKind.INDEX8:
            return OptionState(False, NEAREST, reason=AVERAGE_INDEXED_REASON)
        return super().option_state(name, document)

    def _build(self, values, document):
        """The one `render` both `apply` and the preview run.

        A value that is not a choice is refused rather than run as something
        else: the window and a macro both clamp or refuse before this, so
        only a direct caller can reach it.
        """
        cell = int(values.get("cell_size", DEFAULT_CELL_SIZE))
        downsample = str(values.get("downsample", DEFAULT_DOWNSAMPLE))
        if downsample not in dict(DOWNSAMPLE_CHOICES):
            raise ValueError(f"Pixelate has no {downsample!r} downsample")
        return pixelate_render(
            document, cell=cell, downsample=effective_downsample(downsample, document)
        )

    def preview_window(self, values, document):
        return self._build(values, document)

    def apply(self, document, values) -> bool:
        render = self._build(values, document)
        write_rect = _write_rect(document)
        if write_rect.is_empty:
            return False
        index = document.active_index
        layer = document.layers[index]
        new_values = render(write_rect)
        if np.array_equal(new_values, layer.pixels[write_rect.slices()]):
            return False

        before = layer.clone_content()
        layer.pixels[write_rect.slices()] = new_values
        # touch() before record_snapshot, which itself does not touch: the
        # compositor's ordering rule (touch, then let the caller invalidate).
        layer.touch()
        commands.record_snapshot(document, before, index, description="Pixelate")
        return True


__all__ = ["PixelateOperation"]
