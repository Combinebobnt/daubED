#!/usr/bin/env python3
"""Floating-piece cost per mouse-move, as numbers.

A floating piece (a Shapes, Line or Text preview, a Move, a paste) is redrawn
on every mouse-move of its drag, so "does a big shape keep up" is a question
about *per move* cost on a large document, split into the terms a fix would
change:

- **tool**: `ShapesTool._build` (the masks, including the outline's erosion)
  and `ShapesTool._block` (the pixels array and the masked outline write).
  Both run in the move handler.
- **conversion**: `CanvasItem._floating_image`, which turns the visible part
  of the block into a premultiplied ARGB32 buffer, one pixel in `step` per
  axis below 1:1. It runs inside the paint. Shapes builds a new block per
  move, so it converts every move. A Move drag keeps the same arrays for the
  whole drag and converts again only when the window leaves the cached one
  or, below 1:1, when the origin changes modulo the step.
- **paint**: the rest of the viewport repaint, reported as the repaint minus
  the conversion inside it, so the blit of a large source is visible on its
  own.

Attribution is by wrapping those methods on the live objects in this process,
so nothing in the program itself carries timing code. The number of real
conversions is reported too, because it is the cache behaviour. It is counted
from the item's buffer being
replaced, not from calls, since `_floating_image` is called on every paint
and a cache hit returns the old buffer.

Driven through a real `CanvasWidget` with synthetic mouse events and an
explicit `viewport().repaint()` after each move: `update()` coalesces, so a
loop over it would measure the event queue rather than the paint. The press
and its first repaint are paid before the timed loop, and the drag is never
released: the table is about moves within a drag, and a release ends it (a
shape then waits, pending, for Finish, and later moves no longer redraw it).
Same caveat as `tools/stroke_bench.py`: an upper bound per event under
the offscreen platform, not a frame-rate prediction.

**Two Move cells per zoom.** "move drag" moves the mouse one device pixel per
move, which at an integer `1/scale` (fit on 5000 is 1/8) shifts the origin by
a whole step and keeps the sample phase. "move nudge" presses the arrow key
instead, one document pixel per move, so below 1:1 every move changes the
phase and reconverts: the worst case. At 2/5 the step is 2 and a device
pixel is 2.5 document pixels, so a mouse drag changes the phase too.

**Report only, deliberately no `--check` leg**, for `tools/ants_bench.py`'s
reason: a timing threshold inside the test gate is a flake generator on a
shared or throttled machine.

Convention: median and best over the timed moves of each cell. Best, as in
the ants table, because every source of noise adds time; the median alongside
it because each move allocates fresh arrays of document size, and a best-of
alone would hide how often that costs more than the lucky case.

Memory: at 5000x5000 RGBA one move holds about 1 GB of transient arrays on top
of the document and the compositor, so keep `--moves` modest.

Usage:
    python3 tools/floating_bench.py [--size 5000] [--kinds rgba8,index8]
        [--styles outline,filled,filled_outline] [--zooms fit,100]
        [--move-zooms 100,fit,40] [--moves 5] [--shape ellipse] [--width 1]
        [--antialias] [--blend normal] [--json]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: Viewport size, matching `tools/ants_bench.py`.
VIEWPORT = (1000, 800)

#: Outline value first, fill value second, per kind.
PAINT_INDICES = (2, 3)
PAINT_COLOURS = ((200, 40, 40, 255), (40, 40, 200, 255))

#: Document pixels between consecutive Shapes moves. Large enough that each
#: move lands on a different document pixel at fit zoom (8 per screen pixel
#: at 5000 in this viewport).
SHAPES_STEP = 8

#: Device pixels between consecutive Move-drag moves: the smallest mouse move.
MOVE_STEP = 1

TERMS = ("handler", "build", "block", "convert", "paint", "repaint", "total")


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
        entries[PAINT_INDICES[0]] = PAINT_COLOURS[0]
        entries[PAINT_INDICES[1]] = PAINT_COLOURS[1]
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


class _Timer:
    """Sums the wall time and calls of a wrapped method since the last reset."""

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
        while canvas.scale > target + 1e-9:
            before = canvas.scale
            canvas.zoom_out()
            if canvas.scale == before:
                break
    app.processEvents()


def _visible_scene_rect(canvas) -> list[int]:
    rect = canvas.mapToScene(canvas.viewport().rect()).boundingRect()
    return [round(rect.x()), round(rect.y()), round(rect.width()), round(rect.height())]


def _summary(values: list[float]) -> dict:
    if not values:
        return {"median": float("nan"), "best": float("nan")}
    return {"median": round(statistics.median(values), 2), "best": round(min(values), 2)}


def _run_cell(
    app, document, tool, zoom: str, press, points, extra_timers, nudge: bool = False
) -> dict:
    """Press, repaint, then time each move's handler and repaint.

    `extra_timers` maps a column name to `(owner, method)` for the tool-side
    wraps, which differ between the Shapes and Move cells. `points` is either
    a list of document points or a function of the zoom's scale returning
    one. With `nudge`, each move is a one-pixel arrow-key nudge instead and
    only the number of points is used.
    """
    from PyQt5.QtCore import QEvent, QPointF, Qt
    from PyQt5.QtGui import QMouseEvent

    from daubed.tools.base import ToolContext
    from daubed.ui.canvas_widget import CanvasWidget

    canvas = CanvasWidget()
    canvas.resize(*VIEWPORT)
    canvas.show()
    app.processEvents()
    canvas.set_document(document)
    canvas.set_tool(tool)
    canvas.set_context_factory(
        lambda: ToolContext(
            document=document,
            invalidate=canvas.invalidate,
            palette_index=PAINT_INDICES[0],
            primary_color=PAINT_COLOURS[0],
            secondary_index=PAINT_INDICES[1],
            secondary_color=PAINT_COLOURS[1],
            show_selection_preview=canvas.set_selection_preview,
            show_floating_preview=canvas.set_floating_block,
            show_transform_frame=canvas.set_transform_frame,
            show_pixels_in_hand=canvas.set_pixels_in_hand,
            scale=canvas.scale,
        )
    )
    _set_zoom(canvas, zoom, app)
    if callable(points):
        points = points(canvas.scale)
    # Pays the first full composite here rather than in move one.
    canvas.viewport().repaint()

    convert = _Timer()
    convert.wrap(canvas._item, "_floating_image")
    timers = {"convert": convert}
    for name, (owner, method) in extra_timers.items():
        timer = _Timer()
        timer.wrap(owner, method)
        timers[name] = timer

    def send(kind, x, y, button, buttons):
        pos = canvas.mapFromScene(QPointF(x + 0.5, y + 0.5))
        event = QMouseEvent(kind, QPointF(pos), button, buttons, Qt.NoModifier)
        handler = {
            QEvent.MouseButtonPress: canvas.mousePressEvent,
            QEvent.MouseMove: canvas.mouseMoveEvent,
        }[kind]
        handler(event)

    # The press and its repaint are outside the loop, but the conversion they
    # pay is kept: for a Move it is the only one the whole drag makes.
    start = time.perf_counter()
    send(QEvent.MouseButtonPress, *press, Qt.LeftButton, Qt.LeftButton)
    press_ms = (time.perf_counter() - start) * 1000.0
    convert.reset()
    start = time.perf_counter()
    canvas.viewport().repaint()
    first_repaint_ms = (time.perf_counter() - start) * 1000.0
    first_convert_ms = convert.ms

    columns = {name: [] for name in TERMS}
    calls = {name: 0 for name in timers}
    rebuilds = 0
    for x, y in points:
        buffer_before = canvas._item._floating_buffer
        for timer in timers.values():
            timer.reset()
        start = time.perf_counter()
        if nudge:
            if not canvas.nudge_tool(1, 1):
                raise RuntimeError("the nudge did not move the piece")
        else:
            send(QEvent.MouseMove, x, y, Qt.NoButton, Qt.LeftButton)
        middle = time.perf_counter()
        canvas.viewport().repaint()
        end = time.perf_counter()
        handler_ms = (middle - start) * 1000.0
        repaint_ms = (end - middle) * 1000.0
        columns["handler"].append(handler_ms)
        columns["repaint"].append(repaint_ms)
        columns["convert"].append(convert.ms)
        columns["paint"].append(repaint_ms - convert.ms)
        columns["total"].append(handler_ms + repaint_ms)
        for name in ("build", "block"):
            if name in timers:
                columns[name].append(timers[name].ms)
        for name, timer in timers.items():
            calls[name] += timer.calls
        rebuilds += canvas._item._floating_buffer is not buffer_before
        del buffer_before

    floating = canvas.floating_block
    block_px = 0 if floating is None else floating.size.w * floating.size.h
    scale = canvas.scale
    visible = _visible_scene_rect(canvas)

    # Each wrapper closes over a bound method of its owner, a cycle that would
    # keep this cell's 100 MB buffers alive into the next one.
    del canvas._item._floating_image
    for owner, method in extra_timers.values():
        delattr(owner, method)
    canvas.set_floating_block(None)
    canvas.set_document(None)
    canvas.hide()
    canvas.deleteLater()
    app.processEvents()
    gc.collect()

    moves = len(points)
    return {
        "scale": round(scale, 4),
        "visible_scene_rect": visible,
        "moves": moves,
        "block_px": block_px,
        "press_ms": round(press_ms, 2),
        "first_repaint_ms": round(first_repaint_ms, 2),
        "first_convert_ms": round(first_convert_ms, 2),
        "conversions_per_move": round(rebuilds / moves, 2) if moves else 0.0,
        "calls_per_move": {
            name: round(count / moves, 2) if moves else 0.0 for name, count in calls.items()
        },
        **{f"{name}_ms": _summary(columns[name]) for name in TERMS if columns[name]},
    }


def run_shapes(
    app,
    size: int,
    kind: str,
    style: str,
    shape: str,
    zoom: str,
    moves: int,
    width: int,
    antialias: bool = False,
    blend: str = "normal",
):
    from daubed.tools.shapes import ShapesTool

    document = build_document(size, kind)
    tool = ShapesTool()
    tool.set_option("shape", shape)
    tool.set_option("style", style)
    tool.set_option("width", width)
    tool.set_option("antialias", antialias)
    tool.set_option("blend", blend)
    # Anchored at the corner and dragged to just short of the opposite one,
    # so every move rebuilds a near full-canvas block.
    far = size - 1
    points = [(far - SHAPES_STEP * i, far - SHAPES_STEP * i) for i in range(moves)]
    row = _run_cell(
        app,
        document,
        tool,
        zoom,
        (0, 0),
        points,
        {"build": (tool, "_build"), "block": (tool, "_block")},
    )
    del document, tool
    gc.collect()
    return row


def run_move(app, size: int, kind: str, zoom: str, moves: int, nudge: bool = False):
    from daubed.tools.move import MoveTool

    # A fresh document carries no selection, so the Move tool lifts all of it.
    document = build_document(size, kind)
    assert document.selection is None
    tool = MoveTool()
    # Pressed well inside the piece and clear of the frame's handles, so the
    # press lifts and takes hold rather than grabbing a grip.
    x0, y0 = size // 2, size // 2

    def points(scale: float):
        # `send` maps a document point to the nearest device pixel.
        per_move = MOVE_STEP / scale
        return [
            (x0 + round(per_move * (i + 1)), y0 + round(per_move * (i + 1)))
            for i in range(moves)
        ]

    row = _run_cell(app, document, tool, zoom, (x0, y0), points, {}, nudge=nudge)
    del document, tool
    gc.collect()
    return row


def measure(args) -> dict:
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    rss = {"start_mb": round(_peak_rss_mb(), 1)}
    rows = []
    for kind in args.kinds:
        for style in args.styles:
            for zoom in args.zooms:
                row = run_shapes(
                    app,
                    args.size,
                    kind,
                    style,
                    args.shape,
                    zoom,
                    args.moves,
                    args.width,
                    args.antialias,
                    args.blend,
                )
                rows.append({"kind": kind, "cell": style, "zoom": zoom, **row})
                print(f"done {kind} {style} {zoom}", file=sys.stderr, flush=True)
        if not args.no_move:
            for zoom in args.move_zooms:
                for nudge in (False, True):
                    cell = "move nudge" if nudge else "move drag"
                    row = run_move(app, args.size, kind, zoom, args.moves, nudge)
                    rows.append({"kind": kind, "cell": cell, "zoom": zoom, **row})
                    print(f"done {kind} {cell} {zoom}", file=sys.stderr, flush=True)
        rss[f"after_{kind}_mb"] = round(_peak_rss_mb(), 1)
    rss["peak_mb"] = round(_peak_rss_mb(), 1)
    return {
        "size": args.size,
        "shape": args.shape,
        "width": args.width,
        "antialias": args.antialias,
        "blend": args.blend,
        "viewport": list(VIEWPORT),
        "moves": args.moves,
        "rows": rows,
        "peak_rss": rss,
    }


def _pair(row: dict, name: str) -> str:
    cell = row.get(f"{name}_ms")
    if cell is None:
        return "-"
    return f"{cell['median']:.1f}/{cell['best']:.1f}"


def _format(report: dict) -> str:
    size = report["size"]
    lines = [
        f"{size}x{size} document, {report['shape']} width {report['width']}, "
        f"antialias {'on' if report['antialias'] else 'off'}, blend {report['blend']}, "
        f"{report['moves']} moves per cell, "
        f"viewport {report['viewport'][0]}x{report['viewport'][1]}",
        "ms per move, median/best. paint = repaint minus convert. "
        "conv/mv = real conversions per move; 1st conv = the one after the press.",
        "",
    ]
    names = ("build", "block", "handler", "convert", "paint", "repaint", "total")
    header = f"{'kind':>6} {'cell':>15} {'zoom':>4} {'scale':>6} " + "".join(
        f"{name:>14}" for name in names
    )
    lines.append(header + f"{'conv/mv':>8} {'1st conv':>9}")
    for row in report["rows"]:
        lines.append(
            f"{row['kind']:>6} {row['cell']:>15} {row['zoom']:>4} {row['scale']:>6.3f} "
            + "".join(f"{_pair(row, name):>14}" for name in names)
            + f"{row['conversions_per_move']:>8.2f} {row['first_convert_ms']:>9.1f}"
        )
    lines += ["", "visible scene rect per cell (x, y, w, h):"]
    for row in report["rows"]:
        lines.append(
            f"  {row['kind']} {row['cell']} {row['zoom']}: {row['visible_scene_rect']}, "
            f"block {row['block_px']} px"
        )
    lines += ["", f"peak RSS: {report['peak_rss']}"]
    return "\n".join(lines)


def _words(text: str) -> list[str]:
    return [part for part in text.split(",") if part]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=5000)
    parser.add_argument("--kinds", type=_words, default=["rgba8", "index8"])
    parser.add_argument(
        "--styles", type=_words, default=["outline", "filled", "filled_outline"]
    )
    parser.add_argument("--zooms", type=_words, default=["fit", "100"])
    parser.add_argument(
        "--move-zooms",
        type=_words,
        default=["100", "fit", "40"],
        help="zooms for the Move cells; 40 is the 2/5 rung, step 2",
    )
    parser.add_argument("--shape", choices=("ellipse", "rectangle"), default="ellipse")
    parser.add_argument(
        "--width", type=int, default=1, help="the Shapes outline width, 1 to 32"
    )
    parser.add_argument("--antialias", action="store_true", help="Shapes' Anti-alias on")
    parser.add_argument("--blend", default="normal", help="Shapes' Blend, e.g. multiply")
    parser.add_argument("--moves", type=int, default=5)
    parser.add_argument("--no-move", action="store_true", help="skip the Move-drag cell")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.size > 5000:
        parser.error("sizes above 5000 are refused: 5000 RGBA already peaks past 1 GB")
    if args.moves < 1:
        parser.error("--moves must be at least 1")
    if not 1 <= args.width <= 32:
        parser.error("--width must be between 1 and 32, the tool's own range")

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    # A scratch config, so nothing this process builds can write the real one.
    os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(
        prefix="floating_bench_", dir=os.environ.get("TMPDIR")
    )
    report = measure(args)
    print(json.dumps(report, indent=2) if args.json else _format(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
