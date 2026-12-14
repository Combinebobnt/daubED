#!/usr/bin/env python3
"""Brush stroke cost under a fast drag, as numbers.

A drag is a stream of move events, so "does the brush keep up at high mouse
speed" is a question about *per event* cost, and about how that cost grows
with the distance the pointer covers between two events. That distance is the
axis that matters: Qt compresses mouse moves, so a slow handler makes the next
delta larger, which makes the next handler slower still. Total stroke length
is not the axis; the pixel distance between consecutive events is.

Two drivers, reported as separate tables because their difference is the
answer:

- **Tool level, no widget.** The brush is driven through a `ToolContext` with
  a recording `invalidate`, which isolates the dab loop and the invalidated
  rect from any painting.
- **Widget level.** A real `CanvasWidget` gets synthetic mouse events, with a
  `viewport().repaint()` after each move. `repaint()` rather than `update()`,
  because `update()` coalesces, so a loop over it would measure the event
  queue rather than the paint. The context factory passes the canvas's own
  `invalidate`: a context left on the default no-op one would still `touch()`
  the layer, so every repaint would recomposite the whole document and the
  table would indict the wrong thing.

Each (delta, size) cell runs on two fixed paths with the event count derived
from them, never the other way round:

- **spanning**: the diagonal from `(r, r)` to `(w - r, h - r)` for half-side `r`, sampled every
  `delta` pixels, so the stroke's bounding box is the whole canvas.
- **confined**: the same number of events and the same per-event step, but
  going back and forth along the first `delta` pixels of that diagonal, so the
  dab count matches and the bounding box stays in one corner.

A release cost that follows the bounding box shows up as spanning far above
confined for the same dabs; one that follows the ink does not.

**Caveat: an upper bound, not a frame-rate prediction.** Calling the handlers
directly and repainting after every move removes Qt's own move compression,
and the offscreen platform has no present or flush cost. The widget table says
what one event costs; whether that is felt depends on how many of them a real
display delivers, which only a run at a real display can answer.

The brush runs at its defaults (hardness 75, spacing 1), which puts every dab
on the soft coverage path. The Pencil's hard disc is a cheaper path and is not
what this measures. `--antialias` turns Anti-alias on, which zoomed in to 400%
or more places dabs between pixels. `--smoothing N` sets the Brush's Smoothing
(0, off, unless given), which with Anti-alias on takes every zoom between
pixels; a smoothed row then asserts that at least one dab did.

**The tool level runs once per zoom**, handed that zoom's `scale` and the
`pointer` a canvas would report for the event (the top-left corner of the
screen pixel under the image pixel's centre), so a zoom-dependent dab path is
reachable without a widget. `fit` is the ladder step the canvas's own fit
picks for the document in the viewport.

**Report only, deliberately no `--check` leg**, for `tools/ants_bench.py`'s
reason: a timing threshold inside the test gate is a flake generator on a
shared or throttled machine.

Convention: per-event p50/p95/p99 and the share of events over 8 ms (a 125 Hz
pointer) and over 16.6 ms (a 60 Hz frame), never a mean and never best-of-N,
because this is a stream of events rather than a one-shot cost. Delta 500
gives only a handful of events per stroke, so its high percentiles are thin.

Usage:
    python3 tools/stroke_bench.py [--sizes 1000,5000] [--kinds index8,rgba8]
        [--zooms fit,100,400] [--deltas 5,50,200,500] [--radii 1,8,32 | --sides 2,3]
        [--paths spanning,confined] [--antialias] [--smoothing N] [--json]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: Viewport size, matching `tools/ants_bench.py`.
VIEWPORT = (1000, 800)

PAINT_INDICES = (2, 3)
PAINT_COLOURS = ((200, 40, 40, 255), (40, 40, 200, 255))


def percentile(values, q):
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_document(size: int, kind: str):
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind
    from daubed.core.palette import Palette

    if kind == "index8":
        entries = np.zeros((256, 4), dtype=np.uint8)
        entries[:, :3] = 0xC0
        entries[:, 3] = 255
        entries[0, 3] = 0
        entries[2] = PAINT_COLOURS[0]
        entries[3] = PAINT_COLOURS[1]
        return Document(
            size=Size(size, size),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=np.ones((size, size), np.uint8), name="Background")],
            palette=Palette(entries=entries, trns_length=1),
        )
    pixels = np.full((size, size, 4), (192, 192, 192, 255), dtype=np.uint8)
    return Document(
        size=Size(size, size),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Background")],
    )


def build_path(size: int, delta: int, side: int, which: str) -> list[tuple[int, int]]:
    """Press point first, then one point per move event."""
    r = side // 2
    length = math.hypot(size - 2 * r, size - 2 * r)
    events = max(1, int(length // delta))
    unit = 1.0 / math.sqrt(2.0)
    points = []
    for i in range(events + 1):
        if which == "spanning":
            t = i * delta
        else:
            # A triangle wave of period 2 * delta: 0, delta, 0, delta, ...
            t = delta if i % 2 else 0
        t = min(t, length)
        points.append((round(r + t * unit), round(r + t * unit)))
    return points


def _summary(values: list[float]) -> dict:
    return {
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
        "p99": round(percentile(values, 99), 3),
    }


def _share_over(values: list[float], limit: float) -> float:
    if not values:
        return float("nan")
    return round(100.0 * sum(v > limit for v in values) / len(values), 1)


def _make_brush(side: int, antialias: bool = False, smoothing: int = 0):
    from daubed.tools.brush import BrushTool

    tool = BrushTool()
    tool.set_option("size", side)
    tool.set_option("antialias", antialias)
    if tool.find_option("smoothing") is not None:
        tool.set_option("smoothing", smoothing)
    counter = {"dabs": 0, "fine": 0}

    def counting(original, fine):
        def counted(*args, **kwargs):
            counter["dabs"] += 1
            counter["fine"] += fine
            return original(*args, **kwargs)

        return counted

    # Both dab writes, so a cell on the between-pixels path counts its dabs.
    for name in ("_stamp", "_stamp_fine"):
        if hasattr(tool, name):
            setattr(tool, name, counting(getattr(tool, name), name == "_stamp_fine"))
    return tool, counter


def _zoom_scale(zoom: str, size) -> float:
    """The tool level's `scale` for a `--zooms` entry: `fit` is the ladder
    step `CanvasWidget.zoom_fit` picks for `size` in the viewport."""
    if zoom != "fit":
        return int(zoom) / 100.0
    from daubed.core.geometry import Size
    from daubed.render.viewport import ZOOM_STEPS, largest_fitting

    return ZOOM_STEPS[largest_fitting(size, Size(*VIEWPORT))]


def _pointer(x: int, y: int, scale: float):
    """What a canvas reports as the pointer for an event at image pixel
    `(x, y)`: the top-left corner of the screen pixel under its centre."""
    from daubed.core.transform import PointF

    return PointF(
        math.floor((x + 0.5) * scale) / scale, math.floor((y + 0.5) * scale) / scale
    )


def _scratch_facts(tool) -> tuple[str, int]:
    scratch = tool._scratch
    if scratch is None:
        return "none", 0
    bounds = scratch.touched_bounds
    return type(scratch).__name__, 0 if bounds is None else bounds.area


def _top_item_kind(document) -> str:
    items = document.history.undo_items()
    return type(items[-1]).__name__ if items else "none"


def run_tool_level(
    document, side: int, points, stroke_no: int, zoom: str = "fit",
    antialias: bool = False, smoothing: int = 0,
) -> dict:
    from daubed.tools.base import ToolContext

    tool, counter = _make_brush(side, antialias, smoothing)
    dirty = {"px": 0}
    scale = _zoom_scale(zoom, document.size)

    def recorder(rect, layer):
        dirty["px"] += rect.area

    ctx = ToolContext(
        document=document,
        invalidate=recorder,
        palette_index=PAINT_INDICES[stroke_no % 2],
        primary_color=PAINT_COLOURS[stroke_no % 2],
        scale=scale,
    )

    def at(x, y):
        # The canvas builds a fresh context per event; one reused here only
        # needs its pointer moved.
        ctx.pointer = _pointer(x, y, scale)
        return ctx

    start = time.perf_counter()
    tool.on_press(at(*points[0]), *points[0])
    press_ms = (time.perf_counter() - start) * 1000.0

    on_move, dabs, dirty_px = [], [], []
    for x, y in points[1:]:
        counter["dabs"] = 0
        dirty["px"] = 0
        at(x, y)
        start = time.perf_counter()
        tool.on_move(ctx, x, y)
        on_move.append((time.perf_counter() - start) * 1000.0)
        dabs.append(counter["dabs"])
        dirty_px.append(dirty["px"])

    scratch_kind, touched = _scratch_facts(tool)
    start = time.perf_counter()
    tool.on_release(ctx, *points[-1])
    release_ms = (time.perf_counter() - start) * 1000.0
    item_kind = _top_item_kind(document)
    document.history.clear()
    if smoothing and tool._sub_pixel():
        # A smoothed row that never left whole pixels measured the wrong path.
        assert counter["fine"], f"no fine dab at zoom {zoom}, size {side}"
    return {
        "events": len(on_move),
        "fine_dabs": counter["fine"],
        "dabs_per_event": round(float(np.mean(dabs)), 1) if dabs else 0.0,
        "dirty_px_per_event": int(np.median(dirty_px)) if dirty_px else 0,
        "on_move_ms": _summary(on_move),
        "over_8ms_pct": _share_over(on_move, 8.0),
        "over_16ms_pct": _share_over(on_move, 16.6),
        "press_ms": round(press_ms, 3),
        "release_ms": round(release_ms, 3),
        "touched_bounds_px": touched,
        "scratch": scratch_kind,
        "history_item": item_kind,
    }


class _Timer:
    """Sums the wall time and calls of a wrapped method into the open bucket."""

    def __init__(self) -> None:
        self.ms = 0.0
        self.calls = 0

    def reset(self) -> None:
        self.ms = 0.0
        self.calls = 0

    def wrap(self, owner, name: str) -> None:
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self.ms += (time.perf_counter() - start) * 1000.0
                self.calls += 1

        setattr(owner, name, timed)


def _set_zoom(canvas, zoom: str, app) -> None:
    if zoom == "fit":
        canvas.zoom_fit()
    else:
        target = int(zoom) / 100.0
        canvas.zoom_actual()
        while canvas.scale < target - 1e-9:
            before = canvas.scale
            canvas.zoom_in()
            if canvas.scale == before:
                break
    app.processEvents()


def run_widget_level(
    app, document, side: int, zoom: str, points, stroke_no: int,
    antialias: bool = False, smoothing: int = 0,
) -> dict:
    from PyQt5.QtCore import QEvent, QPointF, Qt
    from PyQt5.QtGui import QMouseEvent

    from daubed.tools.base import ToolContext
    from daubed.ui.canvas_widget import CanvasWidget

    canvas = CanvasWidget()
    canvas.resize(*VIEWPORT)
    canvas.show()
    app.processEvents()
    canvas.set_document(document)
    tool, counter = _make_brush(side, antialias, smoothing)
    canvas.set_tool(tool)
    dirty = {"px": 0}

    def invalidate(rect=None, accounts_for=None):
        if rect is not None:
            dirty["px"] += rect.area
        canvas.invalidate(rect, accounts_for)

    canvas.set_context_factory(
        lambda: ToolContext(
            document=document,
            invalidate=invalidate,
            palette_index=PAINT_INDICES[stroke_no % 2],
            primary_color=PAINT_COLOURS[stroke_no % 2],
            scale=canvas.scale,
        )
    )
    _set_zoom(canvas, zoom, app)
    # Pays the first full composite here rather than in event one.
    canvas.viewport().repaint()

    composite, minified, footprint, tool_move = _Timer(), _Timer(), _Timer(), _Timer()
    composite.wrap(canvas.compositor, "composite")
    minified.wrap(canvas._item, "_paint_minified")
    footprint.wrap(canvas, "_refresh_footprint")
    tool_move.wrap(tool, "on_move")

    def send(kind, x, y, button, buttons):
        pos = canvas.mapFromScene(QPointF(x + 0.5, y + 0.5))
        event = QMouseEvent(kind, QPointF(pos), button, buttons, Qt.NoModifier)
        handler = {
            QEvent.MouseButtonPress: canvas.mousePressEvent,
            QEvent.MouseMove: canvas.mouseMoveEvent,
            QEvent.MouseButtonRelease: canvas.mouseReleaseEvent,
        }[kind]
        handler(event)

    send(QEvent.MouseButtonPress, *points[0], Qt.LeftButton, Qt.LeftButton)
    canvas.viewport().repaint()

    columns = {
        name: []
        for name in (
            "handler", "on_move", "footprint", "repaint", "composite",
            "minified", "total", "dabs", "dirty_px",
        )
    }
    for x, y in points[1:]:
        for timer in (composite, minified, footprint, tool_move):
            timer.reset()
        counter["dabs"] = 0
        dirty["px"] = 0
        start = time.perf_counter()
        send(QEvent.MouseMove, x, y, Qt.NoButton, Qt.LeftButton)
        middle = time.perf_counter()
        canvas.viewport().repaint()
        end = time.perf_counter()
        handler_ms = (middle - start) * 1000.0
        repaint_ms = (end - middle) * 1000.0
        columns["handler"].append(handler_ms)
        columns["on_move"].append(tool_move.ms)
        columns["footprint"].append(footprint.ms)
        columns["repaint"].append(repaint_ms)
        columns["composite"].append(composite.ms)
        columns["minified"].append(minified.ms)
        columns["total"].append(handler_ms + repaint_ms)
        columns["dabs"].append(counter["dabs"])
        columns["dirty_px"].append(dirty["px"])

    scratch_kind, touched = _scratch_facts(tool)
    start = time.perf_counter()
    send(QEvent.MouseButtonRelease, *points[-1], Qt.LeftButton, Qt.NoButton)
    release_ms = (time.perf_counter() - start) * 1000.0
    document.history.clear()
    if smoothing and tool._sub_pixel():
        assert counter["fine"], f"no fine dab at zoom {zoom}, size {side}"

    scale = canvas.scale
    # Each wrapper closes over a bound method of its owner, a cycle that would
    # keep this row's 100 MB compositor buffers alive into the next row.
    compositor = canvas.compositor
    del compositor.composite, canvas._item._paint_minified, canvas._refresh_footprint
    del compositor
    canvas.set_document(None)
    canvas.hide()
    canvas.deleteLater()
    app.processEvents()
    gc.collect()

    total = columns["total"]
    return {
        "scale": round(scale, 4),
        "events": len(total),
        "dabs_per_event": round(float(np.mean(columns["dabs"])), 1) if total else 0.0,
        "dirty_px_per_event": int(np.median(columns["dirty_px"])) if total else 0,
        **{
            f"{name}_ms": _summary(columns[name])
            for name in (
                "handler", "on_move", "footprint", "repaint", "composite",
                "minified", "total",
            )
        },
        "over_8ms_pct": _share_over(total, 8.0),
        "over_16ms_pct": _share_over(total, 16.6),
        "release_ms": round(release_ms, 3),
        "touched_bounds_px": touched,
        "scratch": scratch_kind,
    }


def measure(args) -> dict:
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    rss = {"start_mb": round(_peak_rss_mb(), 1)}
    tool_rows, widget_rows = [], []
    stroke_no = 0
    for size in args.sizes:
        for kind in args.kinds:
            document = build_document(size, kind)
            for side in args.sides:
                for delta in args.deltas:
                    for path in args.paths:
                        points = build_path(size, delta, side, path)
                        key = {
                            "size": size, "kind": kind, "path": path,
                            "delta": delta, "side": side,
                        }
                        # Tool and widget legs of one cell run back to back, so
                        # machine drift lands on both rather than on one table.
                        for zoom in args.zooms:
                            row = run_tool_level(
                                document, side, points, stroke_no, zoom,
                                args.antialias, args.smoothing,
                            )
                            stroke_no += 1
                            tool_rows.append({**key, "zoom": zoom, **row})
                        for zoom in args.zooms:
                            row = run_widget_level(
                                app, document, side, zoom, points, stroke_no,
                                args.antialias, args.smoothing,
                            )
                            stroke_no += 1
                            widget_rows.append({**key, "zoom": zoom, **row})
                        print(
                            f"done {size} {kind} s{side} d{delta} {path}",
                            file=sys.stderr,
                            flush=True,
                        )
            del document
            gc.collect()
            rss[f"after_{size}_{kind}_mb"] = round(_peak_rss_mb(), 1)
    rss["peak_mb"] = round(_peak_rss_mb(), 1)
    return {
        "viewport": list(VIEWPORT),
        "brush": {
            "hardness": 75, "spacing": 1, "antialias": args.antialias,
            "smoothing": args.smoothing,
        },
        "tool_level": tool_rows,
        "widget_level": widget_rows,
        "peak_rss": rss,
    }


def _fmt_pair(summary: dict) -> str:
    return f"{summary['p50']:.2f}/{summary['p95']:.2f}"


def _format(report: dict) -> str:
    lines = ["Tool level (ms per move event, p50/p95)", ""]
    lines.append(
        f"{'size':>5} {'kind':>6} {'zoom':>4} {'path':>9} {'dlt':>4} {'sz':>3} {'ev':>5} "
        f"{'dabs/ev':>8} {'dirty/ev':>9} {'on_move':>13} {'p99':>7} "
        f"{'>8ms%':>6} {'>16ms%':>7}"
    )
    for row in report["tool_level"]:
        lines.append(
            f"{row['size']:>5} {row['kind']:>6} {row['zoom']:>4} {row['path']:>9} "
            f"{row['delta']:>4} "
            f"{row['side']:>3} {row['events']:>5} {row['dabs_per_event']:>8} "
            f"{row['dirty_px_per_event']:>9} {_fmt_pair(row['on_move_ms']):>13} "
            f"{row['on_move_ms']['p99']:>7.2f} {row['over_8ms_pct']:>6} "
            f"{row['over_16ms_pct']:>7}"
        )
    lines += ["", "Release (tool level)", ""]
    lines.append(
        f"{'size':>5} {'kind':>6} {'zoom':>4} {'path':>9} {'dlt':>4} {'sz':>3} "
        f"{'press ms':>9} {'release ms':>11} {'touched px':>11} {'scratch':>12} "
        f"{'item':>14}"
    )
    for row in report["tool_level"]:
        lines.append(
            f"{row['size']:>5} {row['kind']:>6} {row['zoom']:>4} {row['path']:>9} "
            f"{row['delta']:>4} "
            f"{row['side']:>3} {row['press_ms']:>9.2f} {row['release_ms']:>11.2f} "
            f"{row['touched_bounds_px']:>11} {row['scratch']:>12} "
            f"{row['history_item']:>14}"
        )
    lines += ["", "Widget level (ms per move event, p50/p95)", ""]
    lines.append(
        f"{'size':>5} {'kind':>6} {'zoom':>4} {'path':>9} {'dlt':>4} {'sz':>3} "
        f"{'ev':>5} {'dabs/ev':>8} {'handler':>12} {'on_move':>12} "
        f"{'footprt':>12} {'composite':>12} {'minified':>12} {'repaint':>12} "
        f"{'total p99':>9} {'>8ms%':>6} {'>16ms%':>7} {'release':>8}"
    )
    for row in report["widget_level"]:
        lines.append(
            f"{row['size']:>5} {row['kind']:>6} {row['zoom']:>4} {row['path']:>9} "
            f"{row['delta']:>4} {row['side']:>3} {row['events']:>5} "
            f"{row['dabs_per_event']:>8} {_fmt_pair(row['handler_ms']):>12} "
            f"{_fmt_pair(row['on_move_ms']):>12} {_fmt_pair(row['footprint_ms']):>12} "
            f"{_fmt_pair(row['composite_ms']):>12} {_fmt_pair(row['minified_ms']):>12} "
            f"{_fmt_pair(row['repaint_ms']):>12} {row['total_ms']['p99']:>9.2f} "
            f"{row['over_8ms_pct']:>6} {row['over_16ms_pct']:>7} "
            f"{row['release_ms']:>8.1f}"
        )
    lines += ["", f"peak RSS: {report['peak_rss']}"]
    return "\n".join(lines)


def _ints(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part]


def _words(text: str) -> list[str]:
    return [part for part in text.split(",") if part]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=_ints, default=[1000, 5000])
    parser.add_argument("--kinds", type=_words, default=["index8", "rgba8"])
    parser.add_argument("--zooms", type=_words, default=["fit", "100", "400"])
    parser.add_argument("--deltas", type=_ints, default=[5, 50, 200, 500])
    parser.add_argument(
        "--radii", type=_ints, default=[1, 8, 32],
        help="dab radii, each painted at size 2r + 1 (default 1,8,32)",
    )
    parser.add_argument(
        "--sides", type=_ints, default=None,
        help="explicit brush sizes, odd or even, overriding --radii",
    )
    parser.add_argument("--paths", type=_words, default=["spanning", "confined"])
    parser.add_argument(
        "--antialias", action="store_true", help="paint with the Brush's Anti-alias on"
    )
    parser.add_argument(
        "--smoothing", type=int, default=0,
        help="the Brush's Smoothing, in screen pixels (default 0, off)",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.sides is None:
        args.sides = [2 * radius + 1 for radius in args.radii]
    if max(args.sizes) > 5000:
        parser.error("sizes above 5000 are refused: 5000 RGBA already peaks past 1 GB")

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    report = measure(args)
    print(json.dumps(report, indent=2) if args.json else _format(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
