"""Tracing a selection's boundary into a path, for the marching-ants overlay.

Moved out of `ui/canvas_widget.py` when it grew a window parameter. Two reasons
it belongs here rather than there: the file it came from is well past two
thousand lines, and a tracer in `render/` is testable without a widget, which
the ants have needed since they stopped being a rectangle.

`render/` may import Qt, unlike `core/` and `tools/`; a `QPainterPath` is the
output, so there is no Qt-free version of this to write.

**The trace is windowed, and the window is not the visible rectangle.** Tracing
the whole mask costs what the mask costs: 25 million cells for a 5000x5000
selection, whatever fraction of it is on screen. Tracing only what is exposed
bounds that by the viewport instead. But a clip seam is not free, because a
dash pattern restarts at every subpath, so a run cut at the edge of the visible
area would restart its dash there and read as a stutter in a line of ants that
should be continuous. The window is therefore grown by one full dash period
before use, which puts every seam off screen, and then rounded outward to a
tile grid so that an ordinary pan reuses the same window and the same cached
path. `render/viewport.cell_window` does both.

**Neighbours come from the mask, not from padding.** The boundary of a *window*
is not a boundary of the *selection*: zero-padding the window would draw an
edge along the clip line, which is the visible-seam failure in its most obvious
form. The window is read one cell oversized straight out of
`Selection.window()`, so the cells just outside it are the real ones.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from PyQt5.QtCore import QRectF
from PyQt5.QtGui import QPainterPath

from daubed.core.geometry import Rect
from daubed.core.selection import unpack_mask
from daubed.render.viewport import align_to_grid


def edge_runs(flags: np.ndarray):
    """Every maximal run of True in each row of `flags`, as (row, start, end).

    `end` is exclusive. Merging a row's cells into runs rather than emitting
    one segment per cell is not only cheaper: a dash pattern restarts at every
    subpath, so unit segments would give a straight edge a visible stutter
    instead of one continuous line of ants.
    """
    rows, cols = flags.shape
    # A False column at each end of every row, so no run can span two rows and
    # the first and last cells still start and end one.
    padded = np.zeros((rows, cols + 2), dtype=bool)
    padded[:, 1:-1] = flags
    steps = np.diff(padded.ravel().astype(np.int8))
    starts = np.flatnonzero(steps == 1) + 1
    ends = np.flatnonzero(steps == -1) + 1
    stride = cols + 2
    rows_of = starts // stride
    return zip(
        rows_of.tolist(),
        (starts - rows_of * stride - 1).tolist(),
        (ends - rows_of * stride - 1).tolist(),
    )


def reduce_any(flags: np.ndarray, step: int) -> np.ndarray:
    """`flags` collapsed by `step` in both axes, a block counting as True if
    any cell in it is.

    **Any, not an area average.** An averaged reduction looks softer and puts
    the wash and the outline into disagreement: the wash would fade a block
    the ants still enclose, which is the one thing the wash design exists to
    prevent. Deriving both from this same reduced mask makes them agree by
    construction, and the visible consequence, that a sparse mask washes solid
    below 1:1, is exactly what the ants around it are already saying.

    `flags` must already be a multiple of `step` in both axes; `align_to_grid`
    is what arranges that. The tracer aligns in the selection's own frame, so
    the blocks move with the selection and do not re-phase as the view
    scrolls or as a drag moves it.
    """
    if step <= 1:
        return flags
    rows, cols = flags.shape
    return flags.reshape(rows // step, step, cols // step, step).any(axis=(1, 3))


def reduce_max(values: np.ndarray, step: int) -> np.ndarray:
    """`values` collapsed by `step` in both axes, a block taking its largest.

    `reduce_any`'s partner for a feathered selection's coverage, and for the
    same reason it is not an average: `reduce_max(c) >= 128` is exactly
    `reduce_any(c >= 128)`, so a block the ants enclose never washes fainter
    than 50%. Same alignment precondition as `reduce_any`.
    """
    if step <= 1:
        return values
    rows, cols = values.shape
    return values.reshape(rows // step, step, cols // step, step).max(axis=(1, 3))


def run_rect_path(selection) -> QPainterPath:
    """The selected cells themselves, one rectangle per run. Fills correctly;
    do not stroke it.

    **Not what the canvas paints, and kept deliberately.** It is obviously
    correct and unbearably slow, which is exactly the pair this project keeps a
    reference implementation for: one rect per run is 524,288 rectangles on a
    1024x1024 dithered mask, and filling that costs 420 ms per repaint against
    about 1 ms for the raster that replaced it.
    """
    bounds = selection.bounds
    path = QPainterPath()
    if selection.packed is None:
        path.addRect(
            QRectF(float(bounds.x), float(bounds.y), float(bounds.w), float(bounds.h))
        )
        return path
    for row, start, end in edge_runs(unpack_mask(selection.packed, bounds.w)):
        path.addRect(
            QRectF(
                float(bounds.x + start),
                float(bounds.y + row),
                float(end - start),
                1.0,
            )
        )
    return path


class BandTrace(NamedTuple):
    """What one trace produces, kept together so the wash can reuse it.

    All in the selection's own frame, with `(0, 0)` at its bounds' top-left.
    `region` is the traced part of the selection, grid-aligned; `padded` is
    the reduced mask over it with one traced cell of real neighbours on every
    side (None for a selection with no mask); `path` is the boundary.
    `padded[1:-1, 1:-1]` is exactly the reduced mask over `region`, which is
    what lets the wash tint the very blocks the ants enclose rather than a
    second reduction that has to be kept in step with this one.
    """

    region: Rect
    padded: np.ndarray | None
    path: QPainterPath


def trace_selection(
    selection, window: Rect | None = None, reduction: int = 1
) -> QPainterPath:
    """A selection's boundary, in scene coordinates.

    **The boundary only.** This used to return the area path beside it, as a
    pair, from when the wash was painted by filling one rectangle per run of
    selected cells. The wash is a raster now and nothing reads that slot, but
    it was still being built on every cache miss: a 5000x5000 noise mask is
    twelve and a half million rectangles, constructed and thrown away each time
    a pan crossed a tile line. `run_rect_path` is still here, as the reference
    the raster is checked against; it is just no longer computed for a caller
    that does not want it.

    `window` narrows the trace to a region of the document; `None` traces the
    whole selection, which is what the tests and the reference path want.

    `reduction` collapses blocks of mask into single traced cells, which is
    what bounds the cost below 1:1 where clipping cannot: the whole document is
    exposed at zoom-to-fit however big it is, so the grid itself has to get
    coarser. At `reduction == 1` nothing here behaves differently, which is
    what keeps this incapable of affecting the 400-800% zooms sprite work lives
    at. The blocks sit on the selection's own grid, not the document's: see
    `trace_local`, of which this is the document-coordinate wrapper.

    A rectangle is added as a rectangle rather than traced, so the common case
    keeps exactly the single continuous subpath it had before masks existed. It
    is also not worth windowing: it is four lines however big it is.
    """
    bounds = selection.bounds
    local = None if window is None else window.translated(-bounds.x, -bounds.y)
    return trace_local(selection, local, reduction).path.translated(
        float(bounds.x), float(bounds.y)
    )


def trace_local(selection, window: Rect | None, reduction: int) -> BandTrace:
    """`trace_selection` in the selection's own frame, keeping the reduced
    mask the path was traced from.

    `window` is relative to the selection's bounds, as is everything returned,
    so the caller draws the path translated to `bounds.x, bounds.y`.

    **The reduction grid is the selection's, not the document's.** Blocks
    counted from the bounds' corner go wherever the selection goes, so a
    translated selection reduces to the very same mask and the same path,
    and a cache keyed on the mask survives a drag. On a grid fixed to the
    document, a move by anything but a multiple of `reduction` re-phases every
    block, so each mouse-move is a new mask to trace and the shape shimmers as
    it goes. A pan moves neither the bounds nor the blocks, so it cannot
    re-phase them either. At `reduction == 1` there are no blocks and the two
    grids are the same one, which is why this cannot change the 1:1 and zoomed
    ants.

    A selection with no mask (`packed` None, a rectangle or a feathered
    rectangle) still reports its aligned region, since a feather's wash needs
    one, but has no mask to keep and traces as its bounds.
    """
    bounds = selection.bounds
    path = QPainterPath()
    step = max(1, int(reduction))
    whole = Rect(0, 0, bounds.w, bounds.h)
    region = whole if window is None else whole.intersect(window)
    if not region.is_empty:
        region = align_to_grid(region, step)
    if selection.packed is None:
        path.addRect(QRectF(0.0, 0.0, float(bounds.w), float(bounds.h)))
        return BandTrace(region, None, path)
    if region.is_empty:
        return BandTrace(region, None, path)

    # One traced cell oversized on every side, so the outermost cells of the
    # region have their *real* neighbours to differ from. Read through
    # `Selection.window`, which answers False outside the selection, so the
    # document edge still reads as a boundary while a clip line does not.
    # Shifted to document coordinates arithmetically: a translated `Selection`
    # would re-run its coverage check, about 2 ms on a 5000x5000 feather.
    grown = Rect(
        bounds.x + region.x - step,
        bounds.y + region.y - step,
        region.w + 2 * step,
        region.h + 2 * step,
    )
    # Never None here: `window()` answers None only for a *rectangular*
    # selection, and that case returned above.
    padded = reduce_any(selection.window(grown), step)

    # A horizontal edge sits above a cell that differs from the one over it;
    # a vertical edge sits left of one that differs from the one beside it.
    horizontal = padded[1:, 1:-1] != padded[:-1, 1:-1]
    vertical = padded[1:-1, 1:] != padded[1:-1, :-1]

    for row, start, end in edge_runs(horizontal):
        y = float(region.y + row * step)
        path.moveTo(float(region.x + start * step), y)
        path.lineTo(float(region.x + end * step), y)
    # Transposed, so the same row-wise run finder walks columns.
    for col, start, end in edge_runs(vertical.T):
        x = float(region.x + col * step)
        path.moveTo(x, float(region.y + start * step))
        path.lineTo(x, float(region.y + end * step))
    return BandTrace(region, padded, path)
