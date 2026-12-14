#!/usr/bin/env python3
"""Operation-preview rebuild cost, as numbers.

A live preview is rebuilt as the user drags a control, so its cost is paid
many times a second. That makes "does the preview keep up" a question about
*per rebuild* cost at display resolution, which is a different quantity from
what the operation costs over the whole document: the preview is bounded by
what is on screen, never by how large the file is.

**Measured over the whole rebuild the canvas pays for**: composite the
window, then premultiply it. Timing a LUT gather alone would report the
feature as free and miss the only case that is not, since the gather is a few
milliseconds at every display resolution while the composite behind it jumps
to hundreds the moment a second layer makes `flatten_rgba`'s
single-plain-layer short-circuit miss. Timing the composite alone would be
wrong in a smaller way: the premultiply is about a third of the total at the
larger windows, and the canvas budgets the whole thing.

**Report only, deliberately no `--check` leg**, for `tools/ants_bench.py`'s
reason: a timing threshold inside the test gate is a flake generator on a
shared or throttled machine, and this number is meant to be read next to a
previous run.

Convention: best-of-N per cell, matching the ants table. Best-of rather than a
median because the quantity of interest is what the machine can do, and every
source of noise here adds time.

Usage:
    python3 tools/preview_bench.py [--repeats 3] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from daubed.core.document import Document  # noqa: E402
from daubed.core.geometry import Rect, Size  # noqa: E402
from daubed.core.layer import Layer, PixelKind  # noqa: E402
from daubed.core.preview import (  # noqa: E402
    TransformPreview,
    WindowPreview,
    previewed_window,
)
from daubed.ops.kernel import EdgeBehaviour, kernel_preview, tiled  # noqa: E402
from daubed.ops.palette_space import lut_transform  # noqa: E402
from daubed.ops.rgba_space import rgba_region  # noqa: E402
from daubed.render.buffers import pack_premultiplied  # noqa: E402

#: The window sizes a preview actually covers: a fit-zoom proxy, a viewport at
#: 1:1, and a large one, rather than document sizes.
WINDOWS = ((1000, 1000), (1600, 1200), (2048, 2048))

#: One plain visible layer hits `flatten_rgba`'s short-circuit; two do not,
#: and that is the whole spread.
LAYER_COUNTS = (1, 2)

#: Documents for the below-1:1 leg, stepped down to about this many pixels.
MINIFIED_DOCUMENTS = ((2000, 2000), (5000, 5000))
MINIFIED_VIEWPORT = 1000


def _document(w: int, h: int, layers: int) -> Document:
    rng = np.random.default_rng(5)
    stack = []
    for index in range(layers):
        pixels = np.empty((h, w, 4), dtype=np.uint8)
        pixels[:, :, :3] = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        pixels[:, :, 3] = 255 if index == 0 else 128
        stack.append(Layer(pixels=pixels, name=f"L{index}"))
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=stack, active_index=layers - 1
    )


def measure(repeats: int) -> dict:
    luts = np.tile(np.arange(255, -1, -1, dtype=np.uint8), (3, 1))
    report: dict = {"windows": {}}
    for w, h in WINDOWS:
        cells = {}
        for layers in LAYER_COUNTS:
            document = _document(w, h, layers)
            preview = TransformPreview(
                layer_uid=document.layers[document.active_index].uid,
                transform=lut_transform(luts),
                selection=None,
            )
            rect = Rect(0, 0, w, h)
            best = float("inf")
            for _ in range(repeats):
                start = time.perf_counter()
                # The pack is timed too, because the canvas budgets the whole
                # rebuild rather than the composite alone, and packing is a
                # third of it at the larger windows.
                pack_premultiplied(previewed_window(document, preview, rect))
                best = min(best, (time.perf_counter() - start) * 1000.0)
            cells[layers] = round(best, 2)
        report["windows"][f"{w}x{h}"] = cells
    report["minified"] = measure_minified(repeats)
    return report


def measure_minified(repeats: int) -> dict:
    """The below-1:1 proxy, per document size, two layers.

    `transform` is the stepped per-pixel path, which samples before it
    transforms. `window_full` is a spatial preview's first build: its render
    runs over the whole document at full resolution (a plain copy here, so
    this is the seam's own cost with no effect in it), then gets stepped.
    `window_cached` is every later build of the same spec, which the canvas
    serves from that one full render. `window_pointwise` is a `pointwise` spec,
    which samples first and so has no full render to cache: an `rgba_region`
    over the same LUT, the shape Gradient Map's alpha modes take.
    `window_kernel` is the same LUT through `kernel_preview` and `tiled`, the
    shape Add Noise and Clouds take.
    """
    luts = np.tile(np.arange(255, -1, -1, dtype=np.uint8), (3, 1))
    lut = lut_transform(luts)

    def rgba_lut(pixels):
        out = pixels.copy()
        out[..., :3] = lut(pixels[..., :3])
        return out

    def stepped_lut(window, rect, step=1):
        return rgba_lut(window)

    cells = {}
    for w, h in MINIFIED_DOCUMENTS:
        document = _document(w, h, 2)
        active = document.layers[document.active_index]
        step = max(1, min(w, h) // MINIFIED_VIEWPORT)
        rect = Rect(0, 0, w, h)
        transform = TransformPreview(layer_uid=active.uid, transform=lut_transform(luts))
        full = np.array(active.pixels, copy=True)
        cached = WindowPreview(layer_uid=active.uid, render=lambda r: full[r.slices()])
        pointwise = WindowPreview(
            layer_uid=active.uid,
            render=partial(rgba_region(rgba_lut, None), active.pixels),
            pointwise=True,
        )
        kernel = WindowPreview(
            layer_uid=active.uid,
            render=kernel_preview(
                document,
                tiled(stepped_lut, radius=0, edge=EdgeBehaviour.CLAMP),
                radius=0,
                edge=EdgeBehaviour.CLAMP,
            ),
            pointwise=True,
        )

        def first_build(rect=rect, active=active):
            rendered = np.array(active.pixels, copy=True)
            spec = WindowPreview(layer_uid=active.uid, render=lambda r: rendered[r.slices()])
            return previewed_window(document, spec, rect, step=step)

        timings = {}
        for name, build in (
            ("transform", lambda: previewed_window(document, transform, rect, step=step)),
            ("window_full", first_build),
            ("window_cached", lambda: previewed_window(document, cached, rect, step=step)),
            ("window_pointwise", lambda: previewed_window(document, pointwise, rect, step=step)),
            ("window_kernel", lambda: previewed_window(document, kernel, rect, step=step)),
        ):
            best = float("inf")
            for _ in range(repeats):
                start = time.perf_counter()
                pack_premultiplied(build())
                best = min(best, (time.perf_counter() - start) * 1000.0)
            timings[name] = round(best, 2)
        cells[f"{w}x{h} step {step}"] = timings
    return cells


def _format(report: dict) -> str:
    header = f"{'window':>12}{'1 layer':>12}{'2 layers':>12}"
    lines = ["preview rebuild, ms (best of N)", "", header]
    for window, cells in report["windows"].items():
        lines.append(f"{window:>12}" + "".join(f"{cells[n]:12.2f}" for n in LAYER_COUNTS))
    columns = ("transform", "window_full", "window_cached", "window_pointwise", "window_kernel")
    lines += ["", "minified proxy, 2 layers, ms (best of N)", ""]
    lines.append(f"{'document':>22}" + "".join(f"{name:>18}" for name in columns))
    for document, timings in report["minified"].items():
        lines.append(f"{document:>22}" + "".join(f"{timings[n]:18.2f}" for n in columns))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = measure(args.repeats)
    print(json.dumps(report, indent=2) if args.json else _format(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
