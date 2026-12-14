"""Measure Crystallize window rebuilds and history-backed Apply on Linux.

Run from the repository root: .venv/bin/python -m tools.crystallize_bench
Use --json for raw samples, or --size 128 --cell-size 8 --repeats 1 for a smoke.

Each timing is one rebuild or Apply in a fresh process. The fixture is
allocated and written before measurement. Preview uses the canvas's synchronous
executor so the real composite, premultiplication and Qt image copy count, but
paint and worker queue latency do not. Apply includes both history snapshots,
not UI refresh. Peak RSS is the highest Linux VmHWM of the timed children less
the median of equally prepared idle children. Donor visits and cancellation
are probed separately, so instrumentation cannot inflate either cost metric.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
SIZES = (128, 2048, 5000)
OPTIONS = ((8, 75), (2, 100), (64, 100))
FIXTURES = (("indexed", "none"), ("rgba", "none"), ("rgba", "feather"))
WORK = ("fit", "crop", "apply")
SEED = 1
VIEWPORT = 640
FIXED_CROP = (512, 512, 256, 256)
MIB = 1024**2


class Case(NamedTuple):
    size: int
    kind: str
    selection: str
    cell_size: int
    irregularity: int
    work: str


def _document(case: Case):
    import numpy as np

    from daubed.core.document import Document
    from daubed.core.geometry import Rect, Size
    from daubed.core.layer import Layer, PixelKind
    from daubed.core.palette import Palette
    from daubed.core.selection import Selection

    side = case.size
    indexed = case.kind == "indexed"
    pixels = np.empty((side, side) if indexed else (side, side, 4), dtype=np.uint8)
    x = np.arange(side, dtype=np.uint32)[None, :]
    alpha = x * 255 // (side - 1)
    # Write every source page but never build a second whole-plane fixture.
    for top in range(0, side, 64):
        band = pixels[top:top + 64]
        y = np.arange(top, top + len(band), dtype=np.uint32)[:, None]
        pattern = ((17 * x + 29 * y) ^ (11 * (x // 4) + 47 * (y // 8))) & 255
        if indexed:
            band[:] = pattern
        else:
            band[..., 0] = pattern
            band[..., 1] = (3 * pattern + 13 * x) & 255
            band[..., 2] = (5 * pattern + 23 * y) & 255
            band[..., 3] = alpha

    palette = None
    if indexed:
        entries = np.empty((256, 4), dtype=np.uint8)
        ids = np.arange(256)
        entries[:, 0] = ids
        entries[:, 1] = (ids * 53) % 256
        entries[:, 2] = (ids * 97) % 256
        entries[:, 3] = 255
        entries[17, 3] = 0
        entries[29, 3] = 96
        palette = Palette(entries)

    selection = None
    if case.selection == "feather":
        # Same mask on both large sizes, at an off-grid position within the crop.
        bounds = Rect(11, 17, 101, 91) if side == 128 else Rect(519, 527, 353, 329)
        cols, rows = np.arange(bounds.w), np.arange(bounds.h)
        dx = np.minimum(cols + 1, bounds.w - cols)
        dy = np.minimum(rows + 1, bounds.h - rows)
        coverage = np.minimum(255, 8 * np.minimum(dx[None, :], dy[:, None]))
        selection = Selection.from_coverage(bounds, coverage.astype(np.uint8))

    return Document(
        size=Size(side, side), kind=PixelKind.INDEX8 if indexed else PixelKind.RGBA8,
        layers=[Layer(pixels=pixels)], palette=palette, selection=selection,
    )


def _peak_rss_bytes() -> int:
    # VmHWM starts at exec, unlike ru_maxrss, which can inherit the parent's peak.
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("No VmHWM in /proc/self/status")


def _instrument(run, doc, repeats: int) -> dict:
    from unittest.mock import patch

    from daubed.core.progress import Cancelled, CancelToken, current_cancel_token
    from daubed.ops import crystallize

    donor_owners = crystallize._donor_owners
    scan = crystallize._Crystallizer._scan
    classify = crystallize._Crystallizer._classify
    layer = doc.active_layer
    revision = layer.revision

    def digest():
        return hashlib.blake2b(memoryview(layer.pixels), digest_size=16).digest()

    original = digest()
    latencies, later_visits = [], []
    for _ in range(repeats):
        token = CancelToken()
        requested = None
        later = 0

        class Progress:
            def report(self, done, total, note="") -> None:
                token.check()

        def cancel_in_chunk(sites, rect):
            nonlocal requested
            if requested is None:
                # Let the just-entered chunk do real work before cancellation is seen.
                requested = perf_counter()
                (current_cancel_token() or token).cancel()
            return donor_owners(sites, rect)

        def visit_after_cancel(crystallizer, sites, chunk, labels):
            nonlocal later
            if requested is not None:
                later += 1
            return classify(crystallizer, sites, chunk, labels)

        with (
            patch.object(crystallize, "_donor_owners", new=cancel_in_chunk),
            patch.object(crystallize._Crystallizer, "_classify", new=visit_after_cancel),
        ):
            try:
                # The preview executor consumes Cancelled; Apply propagates it.
                cancelled = run(Progress()) is None
            except Cancelled:
                cancelled = True
            observed = perf_counter()
        if requested is None or not cancelled:
            raise RuntimeError("Cancellation did not abort a donor scan")
        if layer.revision != revision or doc.history.can_undo or doc.history.can_redo:
            raise RuntimeError("Cancellation touched the layer or history")
        if digest() != original:
            raise RuntimeError("Cancellation changed live pixels")
        latencies.append((observed - requested) * 1000)
        later_visits.append(later)

    chunks = visited_pixels = classified_chunks = classified_pixels = 0
    max_scan_pixels = max_chunk_side = 0

    def count_visit(crystallizer, sites, chunk, labels):
        nonlocal chunks, visited_pixels, max_chunk_side
        chunks += 1
        visited_pixels += chunk.w * chunk.h
        max_chunk_side = max(max_chunk_side, chunk.w, chunk.h)
        return classify(crystallizer, sites, chunk, labels)

    def count_classified(sites, rect):
        nonlocal classified_chunks, classified_pixels
        classified_chunks += 1
        classified_pixels += rect.w * rect.h
        return donor_owners(sites, rect)

    def count_scan(crystallizer, *args, **kwargs):
        nonlocal max_scan_pixels
        start = visited_pixels
        result = scan(crystallizer, *args, **kwargs)
        max_scan_pixels = max(max_scan_pixels, visited_pixels - start)
        return result

    with (
        patch.object(crystallize, "_donor_owners", new=count_classified),
        patch.object(crystallize._Crystallizer, "_classify", new=count_visit),
        patch.object(crystallize._Crystallizer, "_scan", new=count_scan),
    ):
        run()
    if not 0 < classified_chunks <= chunks or not max_scan_pixels:
        raise RuntimeError("The donor instrumentation did not see a classified scan")
    return dict(donor_chunks=chunks, donor_pixels=visited_pixels,
                classified_chunks=classified_chunks, classified_pixels=classified_pixels,
                max_scan_pixels=max_scan_pixels, max_chunk_side=max_chunk_side,
                cancel_ms=latencies, chunks_after_cancel=later_visits)


def _child(case: Case, mode: str, repeats: int) -> dict:
    from daubed.core.geometry import Rect
    from daubed.core.history.snapshot import SnapshotItem
    from daubed.core.preview import preview_for
    from daubed.core.progress import NULL_PROGRESS
    from daubed.ops.crystallize import CrystallizeOperation
    from daubed.ops.provenance import apply_tagged

    doc = _document(case)
    operation = CrystallizeOperation()
    values = dict(cell_size=case.cell_size, irregularity=case.irregularity, seed=SEED)
    details = {}
    if case.work != "apply":
        from PyQt5.QtCore import qVersion
        from PyQt5.QtWidgets import QApplication

        from daubed.render.compositor import DocumentCompositor
        from daubed.ui.canvas_widget import CanvasItem
        from daubed.ui.preview_worker import SynchronousPreviewExecutor

        app = QApplication([])
        canvas = CanvasItem(DocumentCompositor(doc))
        canvas.set_preview_executor(SynchronousPreviewExecutor())
        rect = Rect(*FIXED_CROP) if case.work == "crop" else doc.rect
        # The canvas floors reciprocal scale when choosing its minified stride.
        step = 1 if case.work == "crop" else max(1, case.size // VIEWPORT)
        details.update(rect=(rect.x, rect.y, rect.w, rect.h), step=step,
                       qt=qVersion(), qpa=app.platformName())

        def run(progress=NULL_PROGRESS):
            canvas.set_preview(preview_for(operation, values, doc))
            return canvas._preview_image(rect, step)
    else:
        def run(progress=NULL_PROGRESS):
            return apply_tagged(operation, doc, values, progress)

    if mode == "idle":
        return {"peak_rss_bytes": _peak_rss_bytes()}
    if mode == "instrument":
        return _instrument(run, doc, repeats)

    start = perf_counter()
    result = run()
    elapsed = (perf_counter() - start) * 1000
    peak = _peak_rss_bytes()

    if case.work == "apply":
        (item,) = doc.history.undo_items()
        if not result or not isinstance(item, SnapshotItem):
            raise RuntimeError("Apply did not record one changing snapshot")
        pixels = doc.active_layer.pixels
        before = item.before.pixels.nbytes
        after = item.after.pixels.nbytes
        if before != pixels.nbytes or after != pixels.nbytes:
            raise RuntimeError("Apply did not keep two full snapshots")
        write = doc.rect if doc.selection is None else doc.selection.bounds.intersect(doc.rect)
        stage = write.w * write.h * (pixels.nbytes // (case.size**2))
        details.update(stage_bytes=stage, before_bytes=before, after_bytes=after)
    else:
        if result is None:
            raise RuntimeError("Preview did not install a window")
        image, actual_rect, actual_step = result
        expected = ((rect.w + step - 1) // step, (rect.h + step - 1) // step)
        if (actual_rect, actual_step, (image.width(), image.height())) != (rect, step, expected):
            raise RuntimeError("Preview did not build the requested sampled window")
        if canvas._preview_full is not None:
            raise RuntimeError("Preview built a full-resolution cache instead of sampling")
        details["output_size"] = expected
    return dict(ms=elapsed, peak_rss_bytes=peak, **details)


def _spawn(case: Case, mode: str, repeats: int) -> dict:
    command = [sys.executable, "-m", "tools.crystallize_bench", "--child",
               mode, str(repeats), json.dumps(case)]
    child = subprocess.run(command, cwd=ROOT, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
                           stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(child.stdout)


def _measure(cases: list[Case], repeats: int) -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    cpu = next((line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    report = dict(machine=platform.node(), cpu=cpu, system=platform.platform(),
                  python=platform.python_version(), commit=git("rev-parse", "HEAD"),
                  dirty=bool(git("status", "--porcelain")), seed=SEED, repeats=repeats,
                  fit_viewport=VIEWPORT, cases=[], crop_comparisons=[])
    idle = {}
    crops = {}
    for case in cases:
        # Idle setup does not depend on settings or which preview window is requested.
        key = (case.size, case.kind, case.selection, case.work == "apply")
        if key not in idle:
            idle[key] = [_spawn(case, "idle", 1)["peak_rss_bytes"] for _ in range(repeats)]
        samples = [_spawn(case, "timed", 1) for _ in range(repeats)]
        metrics = {**samples[0], **_spawn(case, "instrument", repeats)}
        del metrics["ms"], metrics["peak_rss_bytes"]
        times = [sample["ms"] for sample in samples]
        peaks = [sample["peak_rss_bytes"] for sample in samples]
        delta = max(peaks) - median(idle[key])
        rss_limit = 128 * MIB + sum(metrics.get(field, 0)
                                   for field in ("stage_bytes", "before_bytes", "after_bytes"))
        time_limit = None
        if case.work == "crop":
            time_limit = 250
        elif case.size == 5000:
            time_limit = 10_000 if case.work == "fit" else 15_000
        elif case.work == "fit" and case.size == 128 and case.cell_size == 8:
            time_limit = 100
        donor_limit = (256 + 10 * case.cell_size) ** 2
        checks = dict(rss=delta <= rss_limit,
                      time=None if time_limit is None else median(times) <= time_limit,
                      donor_bounds=metrics["max_scan_pixels"] <= donor_limit
                      and metrics["max_chunk_side"] <= 256,
                      cancellation=max(metrics["cancel_ms"]) <= 250
                      and not any(metrics["chunks_after_cancel"]))
        if case.work == "crop":
            crop_key = case.kind, case.selection, case.cell_size, case.irregularity
            crops.setdefault(crop_key, {})[case.size] = {
                field: metrics[field] for field in
                ("donor_chunks", "donor_pixels", "classified_chunks", "classified_pixels")
            }
        report["cases"].append(dict(
            **case._asdict(), **metrics, samples_ms=times, median_ms=median(times),
            peak_rss_samples_bytes=peaks, idle_peak_rss_samples_bytes=idle[key],
            peak_rss_delta_bytes=delta, rss_limit_bytes=rss_limit, time_limit_ms=time_limit,
            max_cancel_ms=max(metrics["cancel_ms"]), donor_limit_pixels=donor_limit,
            checks=checks,
        ))

    for (kind, selection, cell, irregularity), counts in crops.items():
        if 2048 in counts and 5000 in counts:
            report["crop_comparisons"].append(dict(
                kind=kind, selection=selection, cell_size=cell, irregularity=irregularity,
                identical=counts[2048] == counts[5000], counts=counts,
            ))
    return report


def _format(report: dict) -> str:
    lines = [f"{report['machine']}: {report['cpu']}, {report['system']}",
             f"commit {report['commit']} (dirty={report['dirty']}), Python {report['python']}",
             f"seed {SEED}, cold samples per case: {report['repeats']}, fit viewport {VIEWPORT}px",
             "size   kind    mask     cell/irr work  step median ms  RSS +MiB"
             "   stage   before    after  chunks  classified px cancel ms post checks"]
    for row in report["cases"]:
        case = Case(*(row[key] for key in Case._fields))
        memory = [row.get(key, 0) / MIB for key in
                  ("peak_rss_delta_bytes", "stage_bytes", "before_bytes", "after_bytes")]
        failures = ",".join(key for key, ok in row["checks"].items() if ok is False)
        lines.append(
            f"{case.size:4} {case.kind:8} {case.selection:7}"
            f" {case.cell_size:4}/{case.irregularity:<3} {case.work:5} {row.get('step', '-'):>4}"
            f" {row['median_ms']:9.1f}" + "".join(f" {m:8.2f}" for m in memory)
            + f" {row['donor_chunks']:7} {row['classified_pixels']:14} {row['max_cancel_ms']:9.1f}"
            f" {max(row['chunks_after_cancel']):4} {failures or 'ok'}"
        )
    comparisons = report["crop_comparisons"]
    if comparisons:
        matched = sum(row["identical"] for row in comparisons)
        lines.append(
            f"fixed crop: {matched}/{len(comparisons)} matching donor counts (2048 vs 5000)"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, choices=SIZES, action="append")
    parser.add_argument("--kind", choices=("indexed", "rgba"), action="append")
    parser.add_argument("--selection", choices=("none", "feather"), action="append")
    parser.add_argument(
        "--cell-size", type=int, choices=[cell for cell, _ in OPTIONS], action="append"
    )
    parser.add_argument("--work", choices=WORK, action="append")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if sys.platform != "linux":
        parser.error("this probe requires Linux VmHWM accounting")
    if args.child:
        mode, repeats, raw = args.child
        print(json.dumps(_child(Case(*json.loads(raw)), mode, int(repeats))))
        return 0

    cases = [Case(size, kind, selection, cell, irregularity, work)
             for size, (kind, selection), (cell, irregularity), work
             in itertools.product(SIZES, FIXTURES, OPTIONS, WORK)
             if size in (args.size or SIZES)
             and (args.kind is None or kind in args.kind)
             and (args.selection is None or selection in args.selection)
             and (args.cell_size is None or cell in args.cell_size)
             and work in (args.work or WORK)
             and (size != 128 or work != "crop")]
    if not cases:
        parser.error("the filters select no cases")
    report = _measure(cases, args.repeats)
    print(json.dumps(report, indent=2) if args.json else _format(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
