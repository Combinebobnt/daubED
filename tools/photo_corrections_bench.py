#!/usr/bin/env python3
"""Photo correction preview and Apply costs, with Levels and Sharpen baselines.

Run alone from the checkout: `.venv/bin/python -m tools.photo_corrections_bench`.
For a small smoke run before the new operations are registered, pass
`--sizes 128 --ops levels,sharpen --workers default --repeats 1`.

Fit uses the real zoom ladder in a 512x512 viewport, without a selection.
The 1:1 view at the two large sizes exercises the selection edge and tiled
work. Apply uses the same selection (or lack of one), not the preview crop.
Each new preview pays for the spec, composite, premultiply and display buffer
through the canvas's synchronous test executor. Cached timings are lookups of
the last completed spec at the same rect and step, not rebuilds or paints.
This does not time GUI scheduling, painting or cancellation. Apply times the
recorded operation including history, not dialog handling or repaint.

Each preview or Apply cell runs alone in a freshly exec'd child. Linux VmHWM
is read after initialized setup and again after the timed builds or commits;
their difference is growth in the process high-water mark, not a count of
live allocations. The baseline includes the canvas setup for preview cells.
Report only: host-specific timing thresholds belong outside the test gate.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from daubed.core.document import Document  # noqa: E402
from daubed.core.geometry import Rect, Size  # noqa: E402
from daubed.core.layer import Layer, PixelKind  # noqa: E402
from daubed.core.preview import preview_for  # noqa: E402
from daubed.core.selection import Selection  # noqa: E402
from daubed.ops import OPERATIONS, kernel  # noqa: E402
from daubed.ops.provenance import apply_tagged  # noqa: E402
from daubed.render.viewport import ZOOM_STEPS, largest_fitting  # noqa: E402

SIZES = (128, 2048, 5000)
VIEWPORT = Rect(224, 224, 512, 512)
SELECTION = Rect(253, 253, 769 - 253, 769 - 253)
VIGNETTE_GEOMETRY = {"size": 50, "center_x": 0, "center_y": 0}


@dataclass(frozen=True)
class Case:
    operation: str
    options: dict[str, int | float | bool]
    baseline: str | None = None


CASES = {
    "levels": Case("levels", {"rgb_gamma": 0.75, "brightness_only": False}),
    "exposure-ev1": Case("exposure", {"exposure": 1.0}, "levels"),
    "exposure-ev4": Case("exposure", {"exposure": 4.0}, "levels"),
    **{
        f"vignette-{abs(amount)}-s{softness}": Case(
            "vignette", dict(VIGNETTE_GEOMETRY, amount=amount, softness=softness)
        )
        for amount in (-50, -100)
        for softness in (50, 1)
    },
    **{
        name: Case(operation, {"amount": amount, "radius": radius}, baseline)
        for amount, radius in ((50, 24), (100, 50))
        for name, operation, baseline in (
            (f"sharpen-r{radius}", "sharpen", None),
            (f"local-contrast-r{radius}", "local_contrast", f"sharpen-r{radius}"),
        )
    },
}


def _document(size: int, view: str) -> Document:
    rng = np.random.default_rng(5)
    rgba = np.empty((size, size, 4), np.uint8)
    # Bound fixture scratch so a second full-size RGB allocation cannot hide a peak.
    for band in range(0, size, 64):
        rgb = rgba[band : band + 64, :, :3]
        rgb[:] = rng.integers(0, 256, size=rgb.shape, dtype=np.uint8)
    half = size // 2
    rgba[:half, :, 3] = 255
    rgba[half:, :, 3] = np.arange(size, dtype=np.int32) * 255 // (size - 1)
    return Document(
        size=Size(size, size), kind=PixelKind.RGBA8,
        layers=[Layer(pixels=rgba, name="Photo")],
        selection=Selection.from_rect(SELECTION) if view == "viewport" else None,
    )


def _peak_mib() -> float:
    # Unlike ru_maxrss on Linux, VmHWM starts over on exec.
    with Path("/proc/self/status").open() as status:
        return next(int(line.split()[1]) / 1024 for line in status if line.startswith("VmHWM:"))


def _preview(operation, values, document, rect: Rect, step: int, repeats: int) -> dict:
    from PyQt5.QtCore import qVersion
    from PyQt5.QtWidgets import QApplication

    from daubed.render.compositor import DocumentCompositor
    from daubed.ui.canvas_widget import CanvasItem
    from daubed.ui.preview_worker import SynchronousPreviewExecutor

    app = QApplication([])
    item = CanvasItem(DocumentCompositor(document))
    item.set_preview_executor(SynchronousPreviewExecutor())
    baseline = _peak_mib()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        spec = preview_for(operation, values, document)
        if spec is None:
            raise RuntimeError(f"{operation.name} did not supply a preview spec")
        item.set_preview(spec)
        built = item._preview_image(rect, step)
        samples.append(time.perf_counter_ns() - start)
        key = item._preview_key
        if built is None or built[1:] != (rect, step) or key is None or key[0] is not spec:
            raise RuntimeError(f"{operation.name} did not build the requested preview")
    peak = _peak_mib()

    cached = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        hit = item._preview_image(rect, step)
        cached.append(time.perf_counter_ns() - start)
        if hit is None or hit[0] is not built[0]:
            raise RuntimeError(f"{operation.name} unexpectedly rebuilt a cached preview")
    return {
        "median_ms": statistics.median(samples) / 1e6,
        "cached_median_ms": statistics.median(cached) / 1e6,
        "baseline_peak_mib": baseline, "peak_mib": peak,
        "qt": qVersion(), "qpa": app.platformName(),
    }


def _measure(mode: str, size: int, view: str, name: str, workers: str, repeats: int) -> dict:
    case = CASES[name]
    operation = OPERATIONS[case.operation]()
    for key, value in case.options.items():
        operation.set_option(key, value)
        if operation.option(key) != value:
            raise ValueError(f"{name}: {key}={value} was clamped to {operation.option(key)}")
    values = operation.options
    if workers == "1":
        # Set only the tiled-kernel seam, as the tests do. Keep affinity untouched.
        kernel._default_workers = lambda: 1
    document = _document(size, view)
    if mode == "preview":
        if view == "fit":
            rect = document.rect
            scale = ZOOM_STEPS[largest_fitting(document.size, Size(VIEWPORT.w, VIEWPORT.h))]
            # Match CanvasItem._paint_minified's step for the rounded device extent.
            step = max(1, size // max(1, round(size * scale)))
        else:
            rect, scale, step = VIEWPORT, 1.0, 1
        row = _preview(operation, values, document, rect, step, repeats)
        row.update(rect=[rect.x, rect.y, rect.w, rect.h], scale=scale, step=step)
    else:
        baseline = _peak_mib()
        samples = []
        for index in range(repeats):
            if index:
                document = _document(size, view)
            start = time.perf_counter_ns()
            changed = apply_tagged(operation, document, values)
            samples.append(time.perf_counter_ns() - start)
            if not changed:
                raise RuntimeError(f"{name}: Apply did not change the fresh fixture")
            del document
        row = {
            "median_ms": statistics.median(samples) / 1e6,
            "baseline_peak_mib": baseline, "peak_mib": _peak_mib(),
        }
    row.update(
        size=size, view=view, mode=mode, case=name, operation=case.operation,
        options=case.options, worker_mode=workers, kernel_workers=kernel._default_workers(),
        peak_delta_mib=row["peak_mib"] - row["baseline_peak_mib"],
        selection=None if view == "fit" else [SELECTION.x, SELECTION.y, SELECTION.w, SELECTION.h],
    )
    return row


def _cpu_ranges(cpus) -> str:
    """`{8, 9, 10, 24}` as "8-10,24", so a log shows which cores a run had."""
    spans: list[list[int]] = []
    for cpu in sorted(cpus):
        if spans and cpu == spans[-1][1] + 1:
            spans[-1][1] = cpu
        else:
            spans.append([cpu, cpu])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def _format(report: dict) -> str:
    host = report["host"]
    lines = [
        f"{host['node']}: {host['cpu']} ({host['affinity_cpus']} available CPUs: "
        f"{host['affinity_list']}), {host['platform']}",
        f"Python {host['python']}, NumPy {host['numpy']}; median of {report['repeats']}; "
        f"{VIEWPORT.w}x{VIEWPORT.h} viewport",
        "Preview = synchronous buffer build, not frame/worker latency. RSS = setup -> peak (MiB).",
    ]
    qt = next((row for row in report["rows"] if row["mode"] == "preview"), None)
    if qt:
        lines.append(f"Preview build: Qt {qt['qt']} ({qt['qpa']})")
    lines.append(
        f"{'size':>4} {'view':>8} {'mode':>7} {'case':>18} {'workers':>9} "
        f"{'step':>4} {'ms':>10} {'cache ms':>10} {'ratio':>19} {'RSS MiB':>26}"
    )
    for row in report["rows"]:
        cache = f"{row['cached_median_ms']:.4f}" if "cached_median_ms" in row else "-"
        ratio = f"{row['ratio']:.2f}x {row['relative_to']}" if "ratio" in row else "-"
        rss = (
            f"{row['baseline_peak_mib']:.1f} -> {row['peak_mib']:.1f} "
            f"(+{row['peak_delta_mib']:.1f})"
        )
        workers = f"{row['worker_mode']}:{row['kernel_workers']}"
        lines.append(
            f"{row['size']:4} {row['view']:>8} {row['mode']:>7} {row['case']:>18} "
            f"{workers:>9} {row.get('step', '-'):>4} {row['median_ms']:10.3f} {cache:>10} "
            f"{ratio:>19} {rss:>26}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])

    def csv(name: str, choices: tuple, default: tuple, help: str = "") -> None:
        def parse(text: str) -> tuple:
            selected = tuple(dict.fromkeys(part.strip() for part in text.split(",")))
            if any(part not in choices for part in selected):
                raise argparse.ArgumentTypeError(f"choose from {', '.join(choices)}")
            return selected

        parser.add_argument(name, type=parse, default=default, help=help or ",".join(choices))

    ops = tuple(dict.fromkeys(case.operation for case in CASES.values()))
    csv("--sizes", tuple(map(str, SIZES)), tuple(map(str, SIZES)))
    csv("--views", ("fit", "viewport"), ("fit", "viewport"))
    csv("--modes", ("preview", "apply"), ("preview", "apply"))
    csv("--workers", ("default", "1"), ("default", "1"), "tiled-kernel worker modes: default,1")
    csv("--ops", ops, ops)
    csv("--cases", tuple(CASES), tuple(CASES))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--cell", nargs=5, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.cell:
        mode, size, view, name, workers = args.cell
        print(json.dumps(_measure(mode, int(size), view, name, workers, args.repeats)))
        return 0

    names = [name for name in args.cases if CASES[name].operation in args.ops]
    missing = sorted({CASES[name].operation for name in names} - OPERATIONS.keys())
    if missing:
        parser.error(f"unregistered operations: {', '.join(missing)}; narrow --ops or --cases")

    rows = []
    runner = [sys.executable, "-B", str(Path(__file__).resolve()), "--repeats", str(args.repeats)]
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    for size in args.sizes:
        for view in args.views:
            if view == "viewport" and int(size) < SELECTION.right:
                continue
            for workers in args.workers:
                for mode in args.modes:
                    group = {}
                    for name in names:
                        cell = [mode, size, view, name, workers]
                        print(f"Measuring {' '.join(cell)}", file=sys.stderr, flush=True)
                        result = subprocess.run(
                            [*runner, "--cell", *cell], env=env, check=True,
                            stdout=subprocess.PIPE, text=True,
                        )
                        group[name] = json.loads(result.stdout)
                    for name, row in group.items():
                        reference = CASES[name].baseline
                        if reference in group:
                            row["relative_to"] = reference
                            row["ratio"] = row["median_ms"] / group[reference]["median_ms"]
                        rows.append(row)
    if not rows:
        parser.error("filters select no cells (viewport needs 2048 or 5000)")

    with Path("/proc/cpuinfo").open() as cpuinfo:
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo
                    if line.startswith("model name")), platform.machine())
    report = {
        "host": {
            "node": platform.node(), "cpu": cpu, "platform": platform.platform(),
            "affinity_cpus": len(os.sched_getaffinity(0)),
            "affinity_list": _cpu_ranges(os.sched_getaffinity(0)),
            "python": platform.python_version(), "numpy": np.__version__,
        },
        "repeats": args.repeats, "viewport_size": [VIEWPORT.w, VIEWPORT.h], "rows": rows,
    }
    print(json.dumps(report, indent=2) if args.json else _format(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
