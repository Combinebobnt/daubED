#!/usr/bin/env python3
"""Selection-overlay repaint cost, as numbers.

The selection band is redrawn on a timer while a selection exists, so its cost
is paid many times a second rather than once. That makes "does a ragged
selection make the window sluggish" a question about *per repaint* cost, and a
question nobody can answer by eye: a 400 ms repaint on an 8 Hz timer looks like
a program that has stopped responding, not like a slow overlay.

Measured through a real widget repaint rather than by timing the tracer alone,
because the two disagree about which term dominates. Tracing a 1024x1024
dithered mask costs about 290 ms once and is cached; filling the resulting
path costs 420 ms *every tick* and is not. A harness that timed only the build
would have reported the cached case as free and missed the whole problem.

**Report only, deliberately no `--check` leg.** A timing threshold inside the
test gate is a flake generator on a shared or throttled machine, and the number
this produces is meant to be read next to a previous run rather than compared
against a constant.

Convention: best-of-N per cell, matching the ants table this was built to
reproduce. Best-of rather than a median because the quantity of interest is
what the machine can do, and every source of noise here adds time.

**A second table measures fit zoom at rest and mid-drag**, because a drag pays
a different cost from a still selection: every mouse-move hands the canvas a
new `Selection`. The bounds tool's translate shares the mask arrays with the
selection it started from (`Selection.translated`), while Move builds fresh
arrays of the same content every move, so the two are separate legs. Each
move shifts the band by `DRAG_DX` cells, which is deliberately not a multiple
of the fit reduction, so a reduction grid fixed to the document re-phases
every block on every move. Each cell is best of N after one untimed paint, so
it reads as the steady per-repaint cost, not the first miss.

Usage:
    python3 tools/ants_bench.py [--size 1024] [--repeats 3] [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

#: Document sizes to measure, and the mask shapes to measure on each.
DEFAULT_SIZE = 1024

#: Zoom steps the table reports, named as the user would describe them.
ZOOMS = ("fit", "100%", "500%")

#: Radii for the feathered rows: the Feather effect's default and its maximum.
FEATHER_RADII = (4, 50)

#: The fit-zoom table's columns: a still committed selection, a bounds-tool
#: translate (shared arrays, washed) and a Move drag (fresh equal arrays, no
#: wash, since a floating piece shows its own pixels).
DRAG_LEGS = ("at rest", "drag shared", "drag fresh")

#: Cells per simulated mouse-move. Three is prime, so no fit reduction above
#: three divides it and every move re-phases a document-aligned grid.
DRAG_DX = 3


def build_masks(size: int) -> dict:
    """The mask shapes, from the cheapest realistic one to the worst case.

    `None` is the control and the target: a rectangular selection allocates no
    per-cell anything, so every other row wants to land near it.

    The feathered rows are uint8 coverage (0 to 255) rather than a boolean
    mask: the coherent blob under a symmetric Gaussian at `FEATHER_RADII`.
    """
    rng = np.random.default_rng(20260825)
    dithered = np.zeros((size, size), dtype=bool)
    dithered[::2, ::2] = True
    dithered[1::2, 1::2] = True
    coherent = np.zeros((size, size), dtype=bool)
    coherent[size // 8 : size * 7 // 8, size // 8 : size * 7 // 8] = True
    masks = {"none (rectangle)": None, "coherent blob": coherent}
    for radius in FEATHER_RADII:
        masks[f"feathered blob r={radius}"] = _feathered_blob(size, radius)
    masks["dithered"] = dithered
    masks["random noise"] = rng.random((size, size)) < 0.5
    return masks


def _feathered_blob(size: int, radius: int) -> np.ndarray:
    """The coherent blob's coverage blurred by `gaussian_weights(radius)`.

    A rectangle is separable, so the two-pass blur is the outer product of
    one blurred row profile with itself. That gives the same bytes as
    `separable(gaussian_weights(radius))` over the full array (the blob sits
    further than 50 px from every edge from size 400 up), without that
    pass's float64 temporaries, which run to about a gigabyte at 5000x5000.
    """
    from daubed.ops.blur import gaussian_weights

    profile = np.zeros(size, dtype=np.float64)
    profile[size // 8 : size * 7 // 8] = 1.0
    blurred = np.convolve(profile, gaussian_weights(radius), mode="same")
    coverage = np.floor(255.0 * np.outer(blurred, blurred) + 0.5)
    return np.clip(coverage, 0, 255).astype(np.uint8)


def measure(size: int, repeats: int) -> dict:
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])

    from daubed.core.document import Document
    from daubed.core.geometry import Rect, Size
    from daubed.core.layer import Layer, PixelKind
    from daubed.core.palette import Palette
    from daubed.core.selection import Selection, pack_mask
    from daubed.ui.canvas_widget import CanvasWidget

    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, :3] = 0xC0
    entries[:, 3] = 255
    entries[0, 3] = 0
    document = Document(
        size=Size(size, size),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ones((size, size), np.uint8), name="Background")],
        palette=Palette(entries=entries, trns_length=1),
    )

    canvas = CanvasWidget()
    canvas.resize(1000, 800)
    canvas.show()
    app.processEvents()
    canvas.set_document(document)

    rows = {}
    for label, mask in build_masks(size).items():
        if mask is None:
            selection = Selection.from_rect(Rect(0, 0, size, size))
        elif mask.dtype == np.uint8:
            # Trimmed to its `coverage > 0` bounds, as `feather_selection` does.
            selection = Selection.from_coverage(Rect.from_size(Size(size, size)), mask)
        else:
            selection = Selection(bounds=Rect(0, 0, size, size), packed=pack_mask(mask))
        canvas.set_selection(selection)
        rows[label] = {}
        for zoom in ZOOMS:
            if zoom == "fit":
                canvas.zoom_fit()
            elif zoom == "100%":
                canvas.zoom_actual()
            else:
                canvas.zoom_actual()
                for _ in range(3):
                    canvas.zoom_in()
            app.processEvents()

            best = None
            for _ in range(repeats):
                # `repaint()` rather than `update()`: update coalesces, so a
                # loop over it measures the event queue rather than the paint.
                start = time.perf_counter()
                canvas.viewport().repaint()
                elapsed = (time.perf_counter() - start) * 1000.0
                best = elapsed if best is None else min(best, elapsed)
            rows[label][zoom] = round(best, 2)

    canvas.set_selection(None)
    drag_rows = {
        label: _measure_drag(app, canvas, selection, repeats)
        for label, selection in _drag_selections(size).items()
    }
    micro = _measure_micro(size, repeats)

    canvas.hide()
    canvas.deleteLater()
    return {
        "size": size,
        "repeats": repeats,
        "ms_per_repaint": rows,
        "fit_ms_per_repaint": drag_rows,
        "micro_ms": micro,
    }


def _hard_ellipse(size: int) -> np.ndarray:
    """An ellipse well inside the document, so a drag of a few moves stays on
    the canvas and nothing clips it."""
    yy, xx = np.ogrid[:size, :size]
    centre = (size - 1) / 2.0
    rx, ry = size * 3 / 8, size * 9 / 32
    return ((xx - centre) / rx) ** 2 + ((yy - centre) / ry) ** 2 <= 1.0


def _drag_selections(size: int) -> dict:
    from daubed.core.geometry import Rect, Size
    from daubed.core.selection import Selection

    whole = Rect.from_size(Size(size, size))
    shapes = {"hard ellipse": Selection.from_mask(whole, _hard_ellipse(size))}
    for radius in FEATHER_RADII:
        shapes[f"feathered blob r={radius}"] = Selection.from_coverage(
            whole, _feathered_blob(size, radius)
        )
    return shapes


def _fresh_copy(selection, dx: int):
    """What Move's `selection_for` hands the canvas: equal content, new arrays."""
    from daubed.core.selection import Selection

    return Selection(
        bounds=selection.bounds.translated(dx, 0),
        packed=None if selection.packed is None else selection.packed.copy(),
        coverage=None if selection.coverage is None else selection.coverage.copy(),
    )


def _best_repaint(app, canvas, bands) -> float:
    """Best repaint over `bands[1:]`, each installed by calling it first;
    `bands[0]` is painted untimed so every cell reads past the first miss."""
    best = None
    for index, install in enumerate(bands):
        # Events drained *before* installing, never after: the setter's
        # `update()` would otherwise paint the new band untimed, and the timed
        # repaint would measure a cache the real drag never gets to hit.
        app.processEvents()
        install()
        start = time.perf_counter()
        canvas.viewport().repaint()
        elapsed = (time.perf_counter() - start) * 1000.0
        if index:
            best = elapsed if best is None else min(best, elapsed)
    return round(best, 2)


def _measure_drag(app, canvas, selection, repeats: int) -> dict:
    canvas.zoom_fit()
    app.processEvents()
    cells = {}

    canvas.set_selection_preview(None)
    canvas.set_pixels_in_hand(False)
    cells["at rest"] = _best_repaint(
        app, canvas, [lambda: canvas.set_selection(selection)] * (repeats + 1)
    )
    canvas.set_selection(None)

    # Built before timing: constructing a `Selection` is the handler's cost,
    # and this table is about the repaint.
    shared = [selection.translated(DRAG_DX * k, 0) for k in range(repeats + 1)]
    cells["drag shared"] = _best_repaint(
        app,
        canvas,
        [lambda band=band: canvas.set_selection_preview(band) for band in shared],
    )
    del shared

    canvas.set_pixels_in_hand(True)
    fresh = [_fresh_copy(selection, DRAG_DX * k) for k in range(repeats + 1)]
    cells["drag fresh"] = _best_repaint(
        app,
        canvas,
        [lambda band=band: canvas.set_selection_preview(band) for band in fresh],
    )
    del fresh
    canvas.set_pixels_in_hand(False)
    canvas.set_selection_preview(None)
    return cells


def _measure_micro(size: int, repeats: int) -> dict:
    """The two per-move costs a drag cache would add or avoid, timed alone."""
    from daubed.core.geometry import Rect, Size
    from daubed.core.selection import Selection, pack_mask

    whole = Rect.from_size(Size(size, size))
    feathered = Selection.from_coverage(whole, _feathered_blob(size, FEATHER_RADII[0]))
    rng = np.random.default_rng(20260927)
    packed = pack_mask(rng.random((size, size)) < 0.5)
    twin = packed.copy()

    def best(call) -> float:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            call()
            times.append((time.perf_counter() - start) * 1000.0)
        return round(min(times), 2)

    return {
        # `translated` re-runs `__post_init__`, whose coverage check re-packs
        # and compares the whole feather.
        "Selection.translated, feathered r=4": best(
            lambda: feathered.translated(DRAG_DX, 0)
        ),
        "np.array_equal, equal packed": best(lambda: np.array_equal(packed, twin)),
    }


def _format(report: dict) -> str:
    rows = report["ms_per_repaint"]
    width = max(len(name) for name in rows)
    lines = [
        f"{report['size']}x{report['size']} document, "
        f"best of {report['repeats']}, ms per viewport repaint",
        "",
        "  " + "mask".ljust(width) + "".join(z.rjust(10) for z in ZOOMS),
    ]
    for name, cells in rows.items():
        lines.append(
            "  "
            + name.ljust(width)
            + "".join(f"{cells[z]:10.2f}" for z in ZOOMS)
        )

    fit = report["fit_ms_per_repaint"]
    width = max(len(name) for name in fit)
    lines += [
        "",
        f"fit zoom, shifted {DRAG_DX} cells per move, best of "
        f"{report['repeats']} after one untimed paint, ms per viewport repaint",
        "",
        "  " + "mask".ljust(width) + "".join(leg.rjust(13) for leg in DRAG_LEGS),
    ]
    for name, cells in fit.items():
        lines.append(
            "  "
            + name.ljust(width)
            + "".join(f"{cells[leg]:13.2f}" for leg in DRAG_LEGS)
        )
    lines += ["", "per-move costs, best of N, ms", ""]
    for name, value in report["micro_ms"].items():
        lines.append(f"  {name}: {value:.2f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    report = measure(args.size, args.repeats)
    print(json.dumps(report, indent=2) if args.json else _format(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
