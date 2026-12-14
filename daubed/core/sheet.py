"""Sprite sheet slicing: cut cells out of one image, one cell per layer.

The result has the same shape a multi-frame APNG or GIF loads as: one layer per
frame, the first frame at the bottom of the stack. So nothing downstream needs
a new destination. Importing it into an open document is the ordinary
multi-layer import, and opening it as a new document is the ordinary adopt.

The rules, stated once here and relied on by the dialog and both entry points:

- **Whole cells only, in the grid modes.** A strip too narrow for another cell
  at the right or bottom edge is left out and reported by `unused_extent`,
  never padded into a partial cell. Padding would need a fill value, and an
  indexed sheet with no transparent index has none to offer. Detection (below)
  pads instead, because it always has one: the background it detected.
- **Reading order, bottom-up.** Cells are taken left to right, then top to
  bottom, and the first cell becomes `layers[0]`, the bottom of the stack,
  which is where a loaded animation puts frame 0.
- **Skipping an empty cell keeps its number.** Layers are named
  `"{name} {n}"` with `n` the 1-based position in reading order whether or not
  earlier cells were skipped, so "sheet 7" is always the seventh cell of the
  grid and the names stay addressable against the sheet itself.
- **A sheet with more than one layer is refused, never flattened.** A
  multi-layer source is typically an animation already, and flattening it
  would composite every frame into one picture before slicing.

Empty means: on an indexed sheet, every pixel is one of the palette's
fully transparent indices (a palette with none makes no cell empty); on a
truecolour sheet, every alpha is 0.

Each cell layer carries the sheet layer's opacity and blend mode, the two
fields an import keeps, so a cell looks as it did on the sheet; visibility and
the lock are the sheet layer's own state and do not carry.

The sliced document carries the sheet's kind, palette, save bit depth,
resolution and colour profile, and nothing else. The sheet's `grAb` offsets
describe the sheet as a whole, not any one cell, so carrying them would put
every cell's anchor in the wrong place. The palette is shared rather than
copied: `Palette` is frozen and value-immutable, and a colour conversion or
geometry edit hands it on by reference the same way.

Every refusal is raised before any pixel is copied, and the cell count is
worked out arithmetically before any list of cells is built, so a 1x1 cell
over a large sheet is refused without first allocating millions of rects.

Packing is the reverse: a document's frames laid out as a grid on one new
image, with rules chosen so that slicing the result with the same cell,
margin and spacing gives the frames back:

- **The frames are the frame sequence**: visible layers, bottom-up, so a
  hidden layer is a skipped frame here as in every animated save.
- **Uniform cells at the canvas size.** Trimming each frame to its own
  content would need a record of where each cell sits, which a grid cannot
  hold; Auto-Crop first trims every frame to their shared bounds instead.
- **Margin on all four sides, spacing between cells only**, so a sheet is
  `2 * margin + columns * cell + (columns - 1) * spacing` wide. That is the
  shape `grid_from_count` inverts.
- **Reading order**, frame 0 at the top left. Cells after the last frame are
  fill, as are the margin and the gutters: the transparent index on an
  indexed document, transparent black on truecolour. An indexed palette with
  no transparent index has no fill, so only a layout needing none packs.
- **Each cell is the layer's own pixels.** Opacity and blend mode are dropped,
  as an animated save drops them from a frame.
- The sheet carries the kind, palette, save bit depth, resolution and colour
  profile. Not the sprite offsets (an engine would read them as the whole
  sheet's anchor), the loop count or the frame delays.

Detection is the third way to cut a sheet, for sprites at irregular positions
or of differing sizes, where no grid fits:

- **The background is read off the border.** Every fully transparent pixel
  (any transparent palette index, or alpha 0 whatever the RGB) is one class,
  "transparent"; every other pixel's class is its exact value. If the four
  corners share a class, that is the background; otherwise the class covering
  at least half the border is; otherwise the sheet is refused, so a photo does
  not turn into hundreds of boxes. A palette's transparent entry is therefore
  the background only when the border actually uses it. Nothing is keyed out:
  a magenta background stays magenta in the cells.
- **A sprite is an 8-connected group of foreground pixels, joined across a
  gap of at most `merge` empty pixels** (Chebyshev), so a detached muzzle
  flash stays with its gun. The mask is dilated by an asymmetric box covering
  offsets `0..merge` on both axes, after padding it by `merge` on the right
  and bottom so the edge cannot clip the growth. Squares at p and
  p+(merge+1, merge+1) touch diagonally, so that joins at exactly gap <= merge,
  and it grows each bbox by exactly `merge` on those two sides, which is taken
  back off after labelling.
- **Frame order is rows, then left to right.** A box joins the current row when
  it overlaps the row's span so far by at least half the shorter of the two
  heights, so a short crouch frame beside tall walk frames stays in the row a
  sort by top edge would scramble, whichever of them starts higher.
- **Every box is padded into one uniform cell**, the largest box width by the
  largest box height, because every layer of a document is document-sized. The
  padding is the background value, and the box sits at an `Align` (bottom
  centre by default, so frames standing on one ground line share one sprite
  offset). Where centring leaves an odd pixel, the extra padding pixel goes to
  the right or bottom.
- **Leaving a box out keeps the others' numbers**, as a skipped empty grid cell
  does.

Each step that could run long or allocate a lot is capped before it starts:
the run count before the labelling loop (`MAX_DETECT_RUNS`), the box count
(`MAX_CELLS`), and the bytes of the padded cells before any is allocated
(`MAX_SLICE_BYTES`). Padded cells can add up to far more than the sheet: one
wide title strip makes every cell sheet-wide.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from daubed.core.document import Document
from daubed.core.frames import TOO_FEW_FRAMES_REASON, frame_sequence, is_animation
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history.stack import MAX_BYTES
from daubed.core.layer import BlendMode, Layer, PixelKind

#: The most cells one slice or pack may produce. Each cell becomes a layer, and an
#: import allocates a document-sized canvas per layer on top of that.
MAX_CELLS = 1024

#: The most foreground runs (horizontal stretches of sprite pixels) detection
#: labels. Bounds the one Python loop, so a busy sheet is refused quickly.
MAX_DETECT_RUNS = 100000

#: The most bytes a detected slice's padded cells may add up to, the same
#: budget one undo history gets.
MAX_SLICE_BYTES = MAX_BYTES

#: Rows per band when scanning a mask, to bound the temporaries.
_BAND_ROWS = 512

#: The longest side a packed sheet may have: the largest image the program
#: lets the user make anywhere else.
MAX_SHEET_SIDE = 10000


class SliceRefused(ValueError):
    """A slice that cannot be made, with a message worded for the user."""


@dataclass(frozen=True)
class SheetGrid:
    """Where the cells sit on a sheet.

    `margin` is the offset of the first cell from the top-left corner and
    `spacing` the gutter between neighbouring cells. `columns` and `rows`, when
    set, cap how many cells are taken on that axis; `None` takes as many whole
    cells as fit. A grid derived from a count sets them, because a floored cell
    size can leave room for one more cell than was asked for.
    """

    cell: Size
    margin: Point = Point(0, 0)
    spacing: Point = Point(0, 0)
    columns: int | None = None
    rows: int | None = None


def _fit(extent: int, margin: int, cell: int, gap: int) -> int:
    """How many whole cells of `cell` fit along one axis."""
    room = extent - margin
    if room < cell:
        return 0
    return (room - cell) // (cell + gap) + 1


def grid_shape(sheet_size: Size, grid: SheetGrid) -> tuple[int, int]:
    """`(columns, rows)` of whole cells `grid` takes from a sheet, either of
    which may be 0. Arithmetic only, so it is safe for any grid.

    Raises `SliceRefused` for a grid that is not a grid at all: a zero cell
    size, a negative margin or spacing, or a column or row cap below 1. A
    negative margin would address pixels from the far edge (numpy wraps a
    negative slice start silently), and negative spacing overlaps cells.
    """
    cell = grid.cell
    if cell.is_empty:
        raise SliceRefused(
            f"A cell must be at least 1x1 pixel, not {cell.w}x{cell.h}."
        )
    if min(grid.margin.x, grid.margin.y, grid.spacing.x, grid.spacing.y) < 0:
        raise SliceRefused("Margin and spacing cannot be negative.")
    for cap in (grid.columns, grid.rows):
        if cap is not None and cap < 1:
            raise SliceRefused("Columns and rows must each be at least 1.")

    columns = _fit(sheet_size.w, grid.margin.x, cell.w, grid.spacing.x)
    rows = _fit(sheet_size.h, grid.margin.y, cell.h, grid.spacing.y)
    if grid.columns is not None:
        columns = min(columns, grid.columns)
    if grid.rows is not None:
        rows = min(rows, grid.rows)
    return columns, rows


def grid_cells(sheet_size: Size, grid: SheetGrid) -> list[Rect]:
    """Every whole cell of `grid` on a sheet of `sheet_size`, in reading
    order: left to right, then top to bottom.

    Raises `SliceRefused` (a `ValueError`) when the grid is invalid, when no
    whole cell fits, or when there would be more than `MAX_CELLS`. The count is
    checked before the list is built.
    """
    columns, rows = grid_shape(sheet_size, grid)
    count = columns * rows
    if count == 0:
        raise SliceRefused(
            f"No whole {grid.cell.w}x{grid.cell.h} cell fits in this "
            f"{sheet_size.w}x{sheet_size.h} image."
        )
    if count > MAX_CELLS:
        raise SliceRefused(
            f"This grid makes {count} cells, more than the {MAX_CELLS} one "
            "slice allows. Use a larger cell size."
        )
    step_x = grid.cell.w + grid.spacing.x
    step_y = grid.cell.h + grid.spacing.y
    return [
        Rect(
            grid.margin.x + column * step_x,
            grid.margin.y + row * step_y,
            grid.cell.w,
            grid.cell.h,
        )
        for row in range(rows)
        for column in range(columns)
    ]


def grid_from_count(
    sheet_size: Size,
    columns: int,
    rows: int,
    margin: Point = Point(0, 0),
    spacing: Point = Point(0, 0),
) -> SheetGrid:
    """The grid splitting a sheet into `columns` x `rows` cells.

    The cell size is `floor((extent - 2 * margin - (n - 1) * spacing) / n)` on
    each axis: the margin is taken on both sides, and any leftover pixels go
    unused at the right and bottom. The result carries `columns` and `rows` as
    caps, since the floored size can leave room for an extra cell (a sheet 10
    wide split into 4 columns gets cells 2 wide, and five of those fit).
    """
    if columns < 1 or rows < 1:
        raise SliceRefused("Columns and rows must each be at least 1.")
    cell_w = (sheet_size.w - 2 * margin.x - (columns - 1) * spacing.x) // columns
    cell_h = (sheet_size.h - 2 * margin.y - (rows - 1) * spacing.y) // rows
    if cell_w < 1 or cell_h < 1:
        raise SliceRefused(
            f"{columns} columns by {rows} rows do not fit in this "
            f"{sheet_size.w}x{sheet_size.h} image with this margin and spacing."
        )
    return SheetGrid(
        cell=Size(cell_w, cell_h),
        margin=margin,
        spacing=spacing,
        columns=columns,
        rows=rows,
    )


def unused_extent(sheet_size: Size, grid: SheetGrid) -> Size:
    """How many pixels at the right and bottom no cell covers, as a Size of
    (unused width, unused height). A trailing gutter counts as unused."""
    columns, rows = grid_shape(sheet_size, grid)
    reach_x = grid.margin.x + columns * grid.cell.w + max(columns - 1, 0) * grid.spacing.x
    reach_y = grid.margin.y + rows * grid.cell.h + max(rows - 1, 0) * grid.spacing.y
    return Size(max(0, sheet_size.w - reach_x), max(0, sheet_size.h - reach_y))


def _empty_test(sheet: Document):
    """A predicate saying whether a cell's pixels are empty, or None when no
    cell of this sheet can be."""
    if sheet.kind is PixelKind.INDEX8:
        transparent = sheet.palette.transparent_indices if sheet.palette else ()
        if not transparent:
            return None
        is_transparent = np.zeros(256, dtype=bool)
        is_transparent[list(transparent)] = True
        return lambda cell: bool(is_transparent[cell].all())
    return lambda cell: int(cell[:, :, 3].max()) == 0


def sheet_layer(sheet: Document) -> Layer:
    """The one layer a sheet is sliced from. Raises `SliceRefused` for any
    other layer count, before anything opens a dialog on it."""
    if len(sheet.layers) != 1:
        raise SliceRefused(
            f"This image has {len(sheet.layers)} layers; flatten it before slicing."
        )
    return sheet.layers[0]


def empty_cells(sheet: Document, grid: SheetGrid) -> tuple[bool, ...]:
    """Whether each cell of `grid_cells(sheet.size, grid)` is empty, in the
    same reading order. Reads the sheet through views and copies nothing.

    Refuses exactly as `slice_sheet` does before it looks at any pixel.
    """
    pixels = sheet_layer(sheet).pixels
    rects = grid_cells(sheet.size, grid)
    is_empty = _empty_test(sheet)
    if is_empty is None:
        return (False,) * len(rects)
    return tuple(is_empty(pixels[rect.slices()]) for rect in rects)


def slice_sheet(
    sheet: Document, grid: SheetGrid, *, name: str, skip_empty: bool = True
) -> Document:
    """A new document with one layer per kept cell of `sheet`, the first cell
    at the bottom. `sheet` is not modified.

    Layers are named `"{name} {n}"`, `n` counting every cell in reading order
    including skipped ones. Raises `SliceRefused` for a sheet of more than one
    layer, for any refusal `grid_cells` makes, and when `skip_empty` leaves no
    cell at all. All of those are decided before a single pixel is copied.
    """
    source = sheet_layer(sheet)
    pixels = source.pixels
    rects = grid_cells(sheet.size, grid)
    empty = empty_cells(sheet, grid) if skip_empty else (False,) * len(rects)
    kept = [
        (number, rect)
        for number, (rect, is_empty) in enumerate(zip(rects, empty), start=1)
        if not is_empty
    ]
    if not kept:
        raise SliceRefused(
            f"All {len(rects)} cells are empty, so there is nothing to slice."
        )

    # A copy, never a view: a view would let an edit to a cell rewrite the sheet.
    # Opacity and blend carry so a cell looks as it did on the sheet, as an import does.
    layers = [
        Layer(
            pixels=pixels[rect.slices()].copy(),
            name=f"{name} {number}",
            opacity=source.opacity,
            blend_mode=source.blend_mode,
        )
        for number, rect in kept
    ]
    sliced = Document(
        size=grid.cell,
        kind=sheet.kind,
        layers=layers,
        palette=sheet.palette,
        save_bit_depth=sheet.save_bit_depth,
        resolution=sheet.resolution,
        color_profile=sheet.color_profile,
    )
    sliced.validate()
    return sliced


#: The class key every fully transparent pixel shares. Indices are 0..255 and
#: RGBA values are compared as uint32, so a negative key collides with neither.
_TRANSPARENT = -1


@dataclass(frozen=True)
class Background:
    """A detected sheet background: `fill` is what padding is written with (an
    index, or an RGBA tuple) and `label` names it for the readout. `key` is the
    class: `_TRANSPARENT`, an index, or an RGBA value read as uint32."""

    fill: int | tuple[int, int, int, int]
    label: str
    key: int


def _rgba_u32(pixels: np.ndarray) -> np.ndarray:
    """An (h, w) uint32 view of (h, w, 4) uint8 pixels, copying only when the
    array is not contiguous."""
    return np.ascontiguousarray(pixels).view(np.uint32).reshape(pixels.shape[:2])


def _transparent_lut(sheet: Document) -> np.ndarray:
    lut = np.zeros(256, dtype=bool)
    if sheet.palette is not None:
        lut[list(sheet.palette.transparent_indices)] = True
    return lut


def _ring(pixels: np.ndarray) -> np.ndarray:
    """Every border pixel of `pixels`, each once, as a flat run of pixels."""
    h, w = pixels.shape[:2]
    if h == 1 or w == 1:
        return pixels.reshape(h * w, *pixels.shape[2:])
    return np.concatenate([pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]])


def _border_keys(sheet: Document, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(border keys, corner keys)`: the class of every border pixel, each
    counted once, and of the four corners."""
    border = _ring(pixels)
    corners = np.stack(
        [pixels[0, 0], pixels[0, -1], pixels[-1, 0], pixels[-1, -1]]
    )

    def keys(values: np.ndarray) -> np.ndarray:
        if sheet.kind is PixelKind.INDEX8:
            out = values.astype(np.int64)
            out[_transparent_lut(sheet)[values]] = _TRANSPARENT
            return out
        out = _rgba_u32(values.reshape(1, -1, 4))[0].astype(np.int64)
        out[values[:, 3] == 0] = _TRANSPARENT
        return out

    return keys(border), keys(corners)


def detect_background(sheet: Document) -> Background:
    """The sheet's background, read off its border (see the module docstring).
    Raises `SliceRefused` for a sheet of more than one layer, and for a border
    with no class covering at least half of it."""
    pixels = sheet_layer(sheet).pixels
    border, corners = _border_keys(sheet, pixels)
    if (corners == corners[0]).all():
        key = int(corners[0])
    else:
        values, counts = np.unique(border, return_counts=True)
        best = int(np.argmax(counts))
        if 2 * int(counts[best]) < border.size:
            raise SliceRefused(
                "No plain background was found around the edge of this sheet; "
                "slice it by grid instead."
            )
        key = int(values[best])

    indexed = sheet.kind is PixelKind.INDEX8
    if key == _TRANSPARENT:
        if not indexed:
            return Background(fill=(0, 0, 0, 0), label="transparent", key=key)
        # The transparent index the border uses most, lowest on a tie.
        lut = _transparent_lut(sheet)
        ring = _ring(pixels)
        counts = np.bincount(ring[lut[ring]], minlength=256)
        return Background(fill=int(np.argmax(counts)), label="transparent", key=key)
    if indexed:
        return Background(fill=key, label=f"index {key}", key=key)
    rgba = tuple(int(c) for c in np.array([key], dtype=np.uint32).view(np.uint8))
    text = "#" + "".join(f"{c:02x}" for c in (rgba if rgba[3] != 255 else rgba[:3]))
    return Background(fill=rgba, label=text, key=key)


def foreground_mask(sheet: Document, background: Background) -> np.ndarray:
    """A bool array the shape of the sheet, True wherever a pixel is not in
    the background class. On the transparent class, partial alpha counts as
    foreground."""
    pixels = sheet_layer(sheet).pixels
    if sheet.kind is PixelKind.INDEX8:
        if background.key == _TRANSPARENT:
            return ~_transparent_lut(sheet)[pixels]
        return pixels != background.key
    if background.key == _TRANSPARENT:
        return pixels[:, :, 3] != 0
    return _rgba_u32(pixels) != np.uint32(background.key)


def _dilate(mask: np.ndarray, merge: int) -> np.ndarray:
    """`mask` padded by `merge` on the right and bottom, then grown by a box
    covering offsets 0..merge on both axes. Shifts double, clamped so the
    total reach is exactly `merge`."""
    h, w = mask.shape
    grown = np.zeros((h + merge, w + merge), dtype=bool)
    grown[:h, :w] = mask
    for axis in (1, 0):
        reach = 0
        while reach < merge:
            step = min(reach + 1, merge - reach)
            if axis == 1:
                grown[:, step:] |= grown[:, :-step]
            else:
                grown[step:, :] |= grown[:-step, :]
            reach += step
    return grown


def _count_runs(mask: np.ndarray) -> int:
    """How many horizontal runs of True `mask` holds: its rising edges,
    counted band by band so no full-size temporary is made."""
    total = 0
    for top in range(0, mask.shape[0], _BAND_ROWS):
        band = mask[top : top + _BAND_ROWS]
        total += int(np.count_nonzero(band[:, 0]))
        total += int(np.count_nonzero(band[:, 1:] & ~band[:, :-1]))
    return total


def _band_runs(band: np.ndarray, top: int):
    """`(rows, starts, ends)` of every run in `band`, ends exclusive."""
    edges = np.zeros((band.shape[0], band.shape[1] + 2), dtype=np.int8)
    edges[:, 1:-1] = band
    diff = np.diff(edges, axis=1)
    rows, starts = np.nonzero(diff == 1)
    _rows, ends = np.nonzero(diff == -1)
    return rows + top, starts, ends


def _component_boxes(mask: np.ndarray) -> list[Rect]:
    """The bounding box of every 8-connected component of `mask`, unordered.

    A union-find over runs: runs in adjacent rows join when their column
    ranges, widened by one, overlap. Raises `SliceRefused` above
    `MAX_DETECT_RUNS`, counted before any run is listed."""
    if _count_runs(mask) > MAX_DETECT_RUNS:
        raise SliceRefused(
            "This sheet is too busy to detect sprites on; slice it by grid instead."
        )
    parts = [
        _band_runs(mask[top : top + _BAND_ROWS], top)
        for top in range(0, mask.shape[0], _BAND_ROWS)
    ]
    rows = np.concatenate([p[0] for p in parts]).tolist()
    starts = np.concatenate([p[1] for p in parts]).tolist()
    ends = np.concatenate([p[2] for p in parts]).tolist()
    count = len(rows)
    parent = list(range(count))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Runs are in row order, then column order. `prev` is the previous row's
    # run span, walked alongside the current row with two pointers.
    prev_lo = prev_hi = cur_lo = 0
    for i in range(count):
        if i == 0 or rows[i] != rows[i - 1]:
            if i and rows[i] == rows[i - 1] + 1:
                prev_lo, prev_hi = cur_lo, i
            else:
                prev_lo = prev_hi = i
            cur_lo = i
        j = prev_lo
        start, end = starts[i], ends[i]
        while j < prev_hi and ends[j] < start:
            j += 1
        prev_lo = j
        while j < prev_hi and starts[j] <= end:
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
            j += 1

    boxes: dict[int, list[int]] = {}
    for i in range(count):
        root = find(i)
        box = boxes.get(root)
        if box is None:
            boxes[root] = [starts[i], rows[i], ends[i], rows[i] + 1]
        else:
            box[0] = min(box[0], starts[i])
            box[2] = max(box[2], ends[i])
            box[3] = rows[i] + 1
    return [Rect.from_bounds(*box) for box in boxes.values()]


def _reading_order(boxes: list[Rect]) -> list[Rect]:
    """Rows top to bottom, each left to right. A box joins the current row
    when it overlaps the row's span so far by at least half the shorter of
    the two heights."""
    rows: list[list[Rect]] = []
    top = bottom = 0
    for box in sorted(boxes, key=lambda r: (r.y, r.x)):
        overlap = min(bottom, box.bottom) - max(top, box.y)
        if rows and 2 * overlap >= min(bottom - top, box.h):
            rows[-1].append(box)
            bottom = max(bottom, box.bottom)
        else:
            rows.append([box])
            top, bottom = box.y, box.bottom
    return [box for row in rows for box in sorted(row, key=lambda r: r.x)]


def detect_boxes(sheet: Document, merge: int = 2) -> list[Rect]:
    """Every sprite's bounding box on `sheet`, in frame order.

    Raises `SliceRefused` for a negative merge, for any refusal
    `detect_background` makes, for a sheet too busy to label, for a sheet
    with no foreground at all, and for more than `MAX_CELLS` boxes."""
    if merge < 0:
        raise SliceRefused("The merge distance cannot be negative.")
    background = detect_background(sheet)
    mask = foreground_mask(sheet, background)
    if not mask.any():
        raise SliceRefused("No sprites were found on this sheet.")
    if merge:
        mask = _dilate(mask, merge)
    boxes = _component_boxes(mask)
    del mask
    if len(boxes) > MAX_CELLS:
        raise SliceRefused(
            f"This sheet has {len(boxes)} separate parts, more than the "
            f"{MAX_CELLS} one slice allows. Raise the merge distance, or slice "
            "it by grid instead."
        )
    shrunk = [Rect(b.x, b.y, b.w - merge, b.h - merge) for b in boxes]
    return _reading_order(shrunk)


def box_at(boxes: list[Rect], point: tuple[float, float], tolerance: float) -> int | None:
    """The index of the box at `point` (sheet pixels): the smallest box
    containing it, since boxes can overlap where their sprites do not; else
    the nearest within `tolerance`; else None."""
    x, y = point
    inside = [
        (box.w * box.h, i)
        for i, box in enumerate(boxes)
        if box.x <= x < box.right and box.y <= y < box.bottom
    ]
    if inside:
        return min(inside)[1]
    best = None
    for i, box in enumerate(boxes):
        dx = max(box.x - x, 0.0, x - box.right)
        dy = max(box.y - y, 0.0, y - box.bottom)
        distance = (dx * dx + dy * dy) ** 0.5
        if distance <= tolerance and (best is None or distance < best[0]):
            best = (distance, i)
    return None if best is None else best[1]


class Align(Enum):
    """Where a detected box sits inside the uniform cell."""

    BOTTOM = "bottom"
    CENTRE = "centre"
    TOP_LEFT = "top_left"


def _kept(boxes: list[Rect], keep) -> list[int]:
    return [i for i in range(len(boxes)) if keep is None or i in keep]


def boxes_cell(boxes: list[Rect], keep=None) -> Size:
    """The uniform cell the kept boxes pad into: the largest width by the
    largest height. `Size(0, 0)` with nothing kept."""
    kept = [boxes[i] for i in _kept(boxes, keep)]
    if not kept:
        return Size(0, 0)
    return Size(max(b.w for b in kept), max(b.h for b in kept))


def slice_boxes_refusal(sheet: Document, boxes: list[Rect], keep=None) -> str | None:
    """Why `slice_boxes` would refuse, or None. Arithmetic only."""
    kept = _kept(boxes, keep)
    if not kept:
        return "Every sprite is left out, so there is nothing to slice."
    cell = boxes_cell(boxes, keep)
    pixels = sheet_layer(sheet).pixels
    bpp = pixels.itemsize * (pixels.shape[2] if pixels.ndim == 3 else 1)
    total = len(kept) * cell.w * cell.h * bpp
    if total > MAX_SLICE_BYTES:
        return (
            f"{len(kept)} cells of {cell.w}x{cell.h} need "
            f"{total // (1024 * 1024)} MiB, more than the "
            f"{MAX_SLICE_BYTES // (1024 * 1024)} MiB one slice allows. Leave "
            "out the largest sprites, or slice by grid instead."
        )
    return None


def _offset(space: int, extent: int, align: Align, vertical: bool) -> int:
    if align is Align.TOP_LEFT:
        return 0
    if align is Align.BOTTOM and vertical:
        return space - extent
    return (space - extent) // 2


def slice_boxes(
    sheet: Document,
    boxes: list[Rect],
    *,
    name: str,
    align: Align = Align.BOTTOM,
    keep=None,
) -> Document:
    """A new document with one layer per kept box of `sheet`, each padded
    with the detected background into the uniform cell, the first box at the
    bottom. `keep` is a set of 0-based box indices, None keeping all.
    `sheet` is not modified.

    Layers are named `"{name} {n}"`, `n` 1-based over every box, left-out
    ones included. Every refusal comes before any cell is allocated."""
    source = sheet_layer(sheet)
    refusal = slice_boxes_refusal(sheet, boxes, keep)
    if refusal is not None:
        raise SliceRefused(refusal)
    background = detect_background(sheet)
    cell = boxes_cell(boxes, keep)
    pixels = source.pixels
    layers = []
    for i in _kept(boxes, keep):
        box = boxes[i]
        canvas = np.empty((cell.h, cell.w, *pixels.shape[2:]), dtype=pixels.dtype)
        canvas[...] = background.fill
        x = _offset(cell.w, box.w, align, vertical=False)
        y = _offset(cell.h, box.h, align, vertical=True)
        canvas[y : y + box.h, x : x + box.w] = pixels[box.slices()]
        layers.append(
            Layer(
                pixels=canvas,
                name=f"{name} {i + 1}",
                opacity=source.opacity,
                blend_mode=source.blend_mode,
            )
        )
    sliced = Document(
        size=cell,
        kind=sheet.kind,
        layers=layers,
        palette=sheet.palette,
        save_bit_depth=sheet.save_bit_depth,
        resolution=sheet.resolution,
        color_profile=sheet.color_profile,
    )
    sliced.validate()
    return sliced


class PackRefused(ValueError):
    """A pack that cannot be made, with a message worded for the user."""


@dataclass(frozen=True)
class PackLayout:
    """How frames are laid out on a packed sheet: `columns` cells across,
    `margin` around all four sides, `spacing` between neighbouring cells."""

    columns: int
    margin: Point = Point(0, 0)
    spacing: Point = Point(0, 0)


def pack_shape(
    frame_count: int, cell: Size, layout: PackLayout
) -> tuple[int, int, Size]:
    """`(columns, rows, sheet size)` for packing `frame_count` cells of `cell`.
    Arithmetic only, so it is safe for any layout.

    Columns above the frame count are clamped to it, since a wider sheet would
    only add empty columns. Raises `PackRefused` for fewer than two frames,
    columns below 1, a negative margin or spacing, more than `MAX_CELLS` cells
    (trailing fill included) or a side longer than `MAX_SHEET_SIDE`.
    """
    if frame_count < 2:
        raise PackRefused(TOO_FEW_FRAMES_REASON)
    if layout.columns < 1:
        raise PackRefused("Columns must be at least 1.")
    margin, spacing = layout.margin, layout.spacing
    if min(margin.x, margin.y, spacing.x, spacing.y) < 0:
        raise PackRefused("Margin and spacing cannot be negative.")
    columns = min(layout.columns, frame_count)
    rows = -(-frame_count // columns)
    if columns * rows > MAX_CELLS:
        raise PackRefused(
            f"This layout makes {columns * rows} cells, more than the "
            f"{MAX_CELLS} one sheet allows."
        )
    width = 2 * margin.x + columns * cell.w + (columns - 1) * spacing.x
    height = 2 * margin.y + rows * cell.h + (rows - 1) * spacing.y
    if max(width, height) > MAX_SHEET_SIDE:
        raise PackRefused(
            f"The sheet would be {width}x{height}, past the {MAX_SHEET_SIDE} "
            "pixel limit on a side. Use fewer columns, less margin or spacing, "
            "or Auto-Crop the frames first."
        )
    return columns, rows, Size(width, height)


def pack_cells(frame_count: int, cell: Size, layout: PackLayout) -> list[Rect]:
    """Where each of `frame_count` frames lands on the sheet, in reading
    order. Refuses exactly as `pack_shape` does."""
    columns, _rows, _size = pack_shape(frame_count, cell, layout)
    step_x = cell.w + layout.spacing.x
    step_y = cell.h + layout.spacing.y
    return [
        Rect(
            layout.margin.x + (k % columns) * step_x,
            layout.margin.y + (k // columns) * step_y,
            cell.w,
            cell.h,
        )
        for k in range(frame_count)
    ]


def _pack_fill(doc: Document) -> int | None:
    """The indexed fill value, 0 for truecolour, None when there is none."""
    if doc.kind is not PixelKind.INDEX8:
        return 0
    return doc.palette.transparent_index if doc.palette is not None else None


def pack_notes(doc: Document) -> tuple[str, ...]:
    """What a pack of `doc` leaves behind, for the dialog's readout. Reads
    fields only, never pixels."""
    notes = []
    frames = frame_sequence(doc)
    hidden = len(doc.layers) - len(frames)
    if hidden:
        notes.append(
            f"{hidden} hidden layer{'' if hidden == 1 else 's'} skipped."
        )
    packed = [doc.layers[i] for i in frames]
    if any(
        layer.opacity != 1.0 or layer.blend_mode is not BlendMode.NORMAL
        for layer in packed
    ):
        notes.append("Layer opacity and blend mode are not carried.")
    if doc.offsets is not None:
        notes.append("Sprite offsets are not carried.")
    if is_animation(doc):
        notes.append("Frame delays and the loop count are not carried.")
    return tuple(notes)


def check_pack(doc: Document, layout: PackLayout) -> tuple[int, int, Size]:
    """`pack_shape` for `doc`'s frames, plus the refusal only the document
    can raise: fill needed with no transparent index to fill with."""
    count = len(frame_sequence(doc))
    columns, rows, size = pack_shape(count, doc.size, layout)
    needs_fill = size.w * size.h != count * doc.size.w * doc.size.h
    if needs_fill and _pack_fill(doc) is None:
        raise PackRefused(
            "This palette has no transparent colour to fill the margin, "
            "spacing or empty cells with. Use no margin or spacing and a "
            "column count that divides the frames evenly."
        )
    return columns, rows, size


def pack_sheet(doc: Document, layout: PackLayout) -> Document:
    """A new one-layer document holding `doc`'s frames as a grid. `doc` is
    not modified.

    Raises `PackRefused` for anything `pack_shape` refuses, and for an
    indexed palette with no transparent index when the layout needs fill.
    All of those are decided before the sheet is allocated.
    """
    sequence = frame_sequence(doc)
    _columns, _rows, size = check_pack(doc, layout)
    rects = pack_cells(len(sequence), doc.size, layout)
    fill = _pack_fill(doc)

    if doc.kind is PixelKind.INDEX8:
        pixels = np.full((size.h, size.w), fill or 0, dtype=np.uint8)
    else:
        pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    for index, rect in zip(sequence, rects):
        pixels[rect.slices()] = doc.layers[index].pixels

    packed = Document(
        size=size,
        kind=doc.kind,
        layers=[Layer(pixels=pixels, name="Sheet")],
        palette=doc.palette,
        save_bit_depth=doc.save_bit_depth,
        resolution=doc.resolution,
        color_profile=doc.color_profile,
    )
    packed.validate()
    return packed
