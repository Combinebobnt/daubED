"""The per-dab reference for the Brush family, and the harness that drives a
tool and its reference through the same gesture in lockstep.

Not a `test_*` module itself, so it is never collected, only imported, the same
convention as `tests/ops_fixtures.py`. Shared because `test_brush_tool.py`,
`test_eraser_tool.py` and `test_recolour_tool.py` each hold a bit-identity
matrix against the same reference, and three copies of it could drift apart.

**The reference is kept permanently**, the same arrangement as the
compositor's numpy reference. `BrushTool` writes once per tile per segment;
`PerDabCoverage._stamp` is the body it replaced, which recomputes and writes
each dab's whole square from the stroke's `before` as the dab lands. The
batched write is only correct because each pixel's final value depends on
nothing but `before` and its final accumulated coverage, and a matrix against
the code that never relied on that is what checks it. A dab placed between
pixels gets the same treatment from `PerDabCoverage._stamp_fine`.

**The reference is a mixin placed after the tool in the bases.** `EraserTool`
and `RecolourTool` each substitute an argument in their own `_stamp` (the
transparent value, the match clip) and then call `super()._stamp`. Placed
after them, `PerDabCoverage` is what that `super()` reaches, so the reference
sees the same substituted arguments the real tool does, and each tool's own
`_write` still wins.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.history import scratch as scratch_module
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.selection import Selection, clip_coverage
from daubed.core.stamp import TIP_ROUND, dab_coverage
from daubed.core.transform import PointF
from daubed.tools import brush as brush_module
from daubed.tools.brush import BrushTool
from daubed.tools.eraser import EraserTool
from daubed.tools.recolour import RecolourTool
from daubed.tools.stroke import StrokeTool


class PerDabCoverage(BrushTool):
    """`BrushTool._stamp` as it was before the per-tile flush: every dab
    writes its whole square as it lands, and nothing is left for the end of
    the segment."""

    def _stamp(self, layer, x, y, size, value, selection=None, *, side):
        if self._coverage is None or self._scratch is None:
            return StrokeTool._stamp(self, layer, x, y, size, value, selection, side=side)

        hardness = self._hardness()
        antialias = self._antialias()
        tip = TIP_ROUND if antialias else self._tip()
        kernel = dab_coverage(side, hardness, antialias, tip)
        clipped = self._clipped_rect(kernel.shape[0], x, y, size)
        return self._write_now(layer, kernel, clipped, value, selection)

    def _stamp_fine(self, layer, kernel, left, top, size, value, selection):
        """A between-pixels dab, its whole box written as it lands."""
        height, width = kernel.shape
        clipped = self._clipped_box(left, top, width, height, size)
        return self._write_now(layer, kernel, clipped, value, selection)

    def _write_now(self, layer, kernel, clipped, value, selection):
        if clipped is None:
            return None
        left, top, c_left, c_top, c_right, c_bottom = clipped
        window = kernel[
            c_top - top : c_bottom - top + 1,
            c_left - left : c_right - left + 1,
        ]
        if not window.any():
            return None

        region_rect = Rect(c_left, c_top, c_right - c_left + 1, c_bottom - c_top + 1)
        window = clip_coverage(window, selection, region_rect)
        if window is None:
            return None

        dab = np.rint(np.clip(window, 0.0, 1.0) * 255.0).astype(np.uint8)
        accumulated = self._coverage[region_rect.slices()]
        np.maximum(accumulated, dab, out=accumulated)

        coverage = accumulated.astype(np.float32) / 255.0
        before = self._scratch.window(region_rect)
        region = layer.pixels[region_rect.slices()]
        stipple = self._stipple(layer)
        self._write(region, before, coverage, value, c_left, c_top, stipple)
        return c_left, c_top, c_right, c_bottom

    def _end_segment(self, layer) -> None:
        """Nothing is deferred: every dab already wrote."""


class PerDabBrush(PerDabCoverage):
    pass


class PerDabEraser(EraserTool, PerDabCoverage):
    pass


class PerDabRecolour(RecolourTool, PerDabCoverage):
    pass


def assert_reference_mro(reference, tool) -> None:
    """The ordering the module docstring relies on, asserted by each matrix
    module rather than assumed."""
    mro = reference.__mro__
    assert mro.index(tool) < mro.index(PerDabCoverage) < mro.index(BrushTool)


# ----------------------------------------------------------------------
# Tiers
# ----------------------------------------------------------------------

#: `clone`: the document is small, so `open_scratch` clones it whole.
#: `tile16`: the size gate forced down and the tile grid shrunk to 16 in both
#: the scratch and the Brush's flush, so a small document spans several tiles
#: with partial ones at the edge.
TIERS = ("clone", "tile16")


def apply_tier(monkeypatch, tier: str) -> None:
    if tier == "clone":
        return
    monkeypatch.setattr(scratch_module, "CLONE_THRESHOLD_BYTES", 0)
    if tier == "tile16":
        monkeypatch.setattr(scratch_module, "TILE_SIZE", 16)
        monkeypatch.setattr(brush_module, "TILE_SIZE", 16)
    elif tier != "tile128":
        raise ValueError(tier)


# ----------------------------------------------------------------------
# Selections, each reaching every path below
# ----------------------------------------------------------------------

SELECTIONS = ("none", "rect", "mask", "feather")


def make_selection(kind: str, w: int, h: int) -> Selection | None:
    bounds = Rect(0, 0, w, h)
    if kind == "none":
        return None
    if kind == "rect":
        return Selection.from_rect(Rect(3, 3, w * 2 // 3, h * 2 // 3))
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == "mask":
        return Selection.from_mask(bounds, (xx // 3 + yy // 2) % 3 != 0)
    if kind == "feather":
        ramp = (xx * 255 // max(1, w - 1)).astype(np.uint8)
        ramp[yy % 5 == 0] = 255
        return Selection.from_coverage(bounds, ramp)
    raise ValueError(kind)


# ----------------------------------------------------------------------
# Gestures
# ----------------------------------------------------------------------

PATHS = ("diagonal", "zigzag", "edge", "colour_change")


def gesture(path: str, w: int, h: int, change=None) -> list[tuple]:
    """Steps for `run_pair`: `("press", x, y)`, `("move", x, y)`,
    `("ctx", fields)`, `("option", name, value)` and `("release",)`.

    `change` is the step inserted between segments on `colour_change`, the
    ctx fields for a new paint colour by default.
    """
    if path == "diagonal":
        # A fast jump: one event, one long segment.
        points = [(3, 3), (w - 4, h - 4)]
    elif path == "zigzag":
        points = [(4, h // 2), (w - 6, 3), (w - 6, h - 4), (4, 4), (w // 2, h - 2)]
    elif path == "edge":
        points = [(0, 1), (w - 1, 0), (w - 1, h - 1), (1, h - 1), (0, 2)]
    elif path == "colour_change":
        # A horizontal segment, then a new colour, then one passing just below
        # it: the second segment's bounding box holds pixels with coverage
        # from the first that no square of its own covers.
        steps = [("press", 4, 10), ("move", w - 8, 10)]
        steps.append(change if change is not None else ("ctx", SECOND_COLOUR))
        steps += [("move", 8, h - 6), ("move", w - 6, 16), ("release",)]
        return steps
    else:
        raise ValueError(path)
    first, *rest = points
    steps = [("press", *first)]
    steps += [("move", *point) for point in rest]
    steps.append(("release",))
    return steps


#: A second paint value for `colour_change`, translucent on truecolour so the
#: recoloured pixels differ in alpha too, and an index distinct from every
#: fixture's paint, background and transparent index.
SECOND_COLOUR = {"primary_color": (40, 90, 220, 180), "palette_index": 3}


# ----------------------------------------------------------------------
# Lockstep driver
# ----------------------------------------------------------------------


class RectRecorder:
    def __init__(self) -> None:
        self.rects: list[Rect] = []

    def __call__(self, rect, layer=None) -> None:
        self.rects.append(rect)


def assert_same_history(new_doc, ref_doc) -> None:
    new_items = new_doc.history.undo_items()
    ref_items = ref_doc.history.undo_items()
    assert len(new_items) == len(ref_items)
    for new, ref in zip(new_items, ref_items):
        assert type(new) is type(ref)
        if isinstance(new, PixelDiffItem):
            assert new.bounds == ref.bounds
            assert (new.packed is None) == (ref.packed is None)
            if new.packed is not None:
                assert np.array_equal(new.packed, ref.packed)
            assert np.array_equal(new.stored, ref.stored)
        else:
            assert isinstance(new, SnapshotItem)
            assert np.array_equal(new.before.pixels, ref.before.pixels)
            assert np.array_equal(new.after.pixels, ref.after.pixels)


def fractional_pointer(x: int, y: int) -> PointF:
    """A pointer inside pixel `(x, y)` on a quarter-pixel grid, as a 400% view
    reports one, at a fraction that varies from pixel to pixel so a gesture
    reaches several dab phases."""
    return PointF(x + (3 * x + y) % 4 / 4, y + (x + 2 * y) % 4 / 4)


def run_pair(make_doc, make_ctx, new_tool, ref_tool, steps, pointer=None) -> bool:
    """Drive both tools through `steps` on two identical documents, asserting
    equal pixels and equal invalidation rects after every event and an equal
    history item after release. Returns whether the gesture changed anything,
    so a caller can refuse a hollow cell.

    `pointer(x, y)`, when given, is the `ToolContext.pointer` each press and
    move carries, for a context `make_ctx` builds zoomed in."""
    new_doc, ref_doc = make_doc(), make_doc()
    start = new_doc.layers[0].pixels.copy()
    new_rec, ref_rec = RectRecorder(), RectRecorder()
    new_ctx, ref_ctx = make_ctx(new_doc, new_rec), make_ctx(ref_doc, ref_rec)
    pairs = ((new_tool, new_ctx), (ref_tool, ref_ctx))
    last = None
    for step in steps:
        kind = step[0]
        if kind == "ctx":
            for _, ctx in pairs:
                for name, value in step[1].items():
                    setattr(ctx, name, value)
            continue
        if kind == "option":
            for tool, _ in pairs:
                tool.set_option(step[1], step[2])
            continue
        for tool, ctx in pairs:
            if pointer is not None and kind in ("press", "move"):
                ctx.pointer = pointer(step[1], step[2])
            if kind == "press":
                tool.on_press(ctx, step[1], step[2])
            elif kind == "move":
                tool.on_move(ctx, step[1], step[2])
            elif kind == "release":
                tool.on_release(ctx, *last)
            else:
                raise ValueError(kind)
        if kind in ("press", "move"):
            last = (step[1], step[2])
        assert np.array_equal(new_doc.layers[0].pixels, ref_doc.layers[0].pixels), step
        assert new_rec.rects == ref_rec.rects, step
    assert_same_history(new_doc, ref_doc)
    return not np.array_equal(new_doc.layers[0].pixels, start)
