#!/usr/bin/env python3
"""Truecolour display recomposite cost with layer groups, as numbers.

A group changes what one display recomposite has to do: an isolated group
composites its members over transparency and then over the stack below, a
faded Pass Through group interpolates between two whole planes, and a group
edit is not acknowledged to the compositor, so it always costs a full
recomposite. This measures how much each of those costs against the same
layers composited flat.

**The workload is a reconstruction, not a recorded document.** Eight dense
random layers (every alpha at least 20, the bottom one opaque unless
`--no-opaque-bottom`), all Normal and at full opacity, at `--size` square. It
stands in for "a large canvas of real paintings", which no fixture in this
repo is, and the random content defeats every per-band skip the display path
has, so the numbers are an upper bound for the tree shape rather than a
prediction for a particular picture.

Configurations, all over those eight layers (0 is the bottom):

- **flat**: no groups.
- **pass_through**: one Pass Through group of all eight. At opacity 1 it
  compiles to the flat stack; its tick fades it, which does not.
- **isolated**: two isolated Normal groups, layers 0-3 and 4-7.
- **dodge** / **burn**: the same, with the top group Color Dodge or Color Burn.
- **nested_dodge**: 0-3 in an isolated Normal group at 0.8, 4-7 in a Color
  Dodge group at 0.9, and 6-7 also in a Pass Through group at 0.37 inside it.

Each configuration is timed two ways:

- **full**: a fresh `DocumentCompositor`'s first `composite()`.
- **tick1, tick2**: two opacity changes after that, each followed by
  `composite()`, made the way the window makes them. Flat changes the top
  layer through `set_layer_field` and acknowledges it with
  `invalidate(field_change=...)`, so its first tick builds the split cache
  and its second uses it. Grouped configurations change the top group (the
  outermost one holding the top layer) through `set_group_field`, which no
  caller acknowledges, so every grouped tick is a full recomposite.

Configurations interleave within a round, never one configuration's repeats
back to back, so machine drift lands on all of them; each round logs
`/proc/loadavg`. Report medians over rounds, the ratio of each full time to
flat's, and the raw time multiplied by `--scale` (default 4) for comparison
with a faster machine.

**Report only, deliberately no `--check` leg**, for `tools/ants_bench.py`'s
reason: a timing threshold inside the test gate is a flake generator on a
shared or throttled machine. Never run it alongside the test suite either:
both compete for the same cores.

Usage:
    .venv/bin/python tools/group_composite_bench.py [--size 5000] [--repeat 5]
        [--no-opaque-bottom] [--configs flat,isolated,...] [--scale 4] [--json]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CONFIGS = ("flat", "pass_through", "isolated", "dodge", "burn", "nested_dodge")
LAYERS = 8
#: The two opacities a tick alternates between, so neither is a no-op.
TICK_OPACITIES = (0.8, 0.6)


def build_document(size: int, opaque_bottom: bool, seed: int = 394):
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    rng = np.random.default_rng(seed)
    layers = []
    for index in range(LAYERS):
        px = rng.integers(0, 256, size=(size, size, 4), dtype=np.uint8)
        np.maximum(px[:, :, 3], 20, out=px[:, :, 3])
        if index == 0 and opaque_bottom:
            px[:, :, 3] = 255
        layers.append(Layer(pixels=px, name=f"L{index}"))
    doc = Document(size=Size(size, size), kind=PixelKind.RGBA8, layers=layers)
    doc.active_index = LAYERS - 1
    return doc


def apply_config(doc, name: str):
    """Set `doc`'s groups for configuration `name`. Returns the uid of the
    group a tick changes, or None for the flat stack."""
    from daubed.core.layer import BlendMode, next_uid
    from daubed.core.layer_tree import LayerGroup

    for layer in doc.layers:
        layer.set_group(None)
        layer.opacity = 1.0
    groups: tuple = ()
    top = None
    if name == "pass_through":
        top = LayerGroup(next_uid(), "All")
        groups = (top,)
        members = [(range(0, LAYERS), top)]
    elif name in ("isolated", "dodge", "burn"):
        mode = {
            "isolated": BlendMode.NORMAL,
            "dodge": BlendMode.COLOR_DODGE,
            "burn": BlendMode.COLOR_BURN,
        }[name]
        low = LayerGroup(next_uid(), "Low", blend_mode=BlendMode.NORMAL)
        top = LayerGroup(next_uid(), "High", blend_mode=mode)
        groups = (low, top)
        members = [(range(0, 4), low), (range(4, 8), top)]
    elif name == "nested_dodge":
        low = LayerGroup(next_uid(), "Low", blend_mode=BlendMode.NORMAL, opacity=0.8)
        top = LayerGroup(next_uid(), "Dodge", blend_mode=BlendMode.COLOR_DODGE, opacity=0.9)
        inner = LayerGroup(next_uid(), "Inner", parent=top.uid, opacity=0.37)
        groups = (low, top, inner)
        members = [(range(0, 4), low), (range(4, 6), top), (range(6, 8), inner)]
    elif name != "flat":
        raise ValueError(f"unknown configuration {name!r}")
    else:
        members = []
    for span, group in members:
        for index in span:
            doc.layers[index].set_group(group.uid)
    doc.layer_groups = groups
    doc.validate()
    return None if top is None else top.uid


def _tick(doc, comp, top_uid, opacity: float) -> float:
    from daubed.core.history import commands

    start = time.perf_counter()
    if top_uid is None:
        index = LAYERS - 1
        assert commands.set_layer_field(doc, index, "opacity", opacity)
        comp.invalidate(field_change=doc.layers[index])
    else:
        assert commands.set_group_field(doc, top_uid, "opacity", opacity)
    comp.composite()
    return time.perf_counter() - start


def run_once(doc, name: str) -> dict:
    from daubed.render.compositor import DocumentCompositor

    top_uid = apply_config(doc, name)
    comp = DocumentCompositor(doc)
    gc.collect()
    start = time.perf_counter()
    comp.composite()
    full = time.perf_counter() - start
    ticks = [_tick(doc, comp, top_uid, opacity) for opacity in TICK_OPACITIES]
    del comp
    return {"full": full, "tick1": ticks[0], "tick2": ticks[1]}


def _loadavg() -> str:
    try:
        return " ".join(Path("/proc/loadavg").read_text().split()[:3])
    except OSError:
        return "n/a"


def measure(args) -> dict:
    from daubed.render.band_pool import workers

    doc = build_document(args.size, not args.no_opaque_bottom)
    samples: dict[str, dict[str, list[float]]] = {
        name: {"full": [], "tick1": [], "tick2": []} for name in args.configs
    }
    loads = []
    for round_no in range(args.repeat):
        load = _loadavg()
        loads.append(load)
        print(f"round {round_no + 1}/{args.repeat} loadavg {load}", file=sys.stderr, flush=True)
        for name in args.configs:
            row = run_once(doc, name)
            for key, value in row.items():
                samples[name][key].append(value)
    return {
        "size": args.size,
        "opaque_bottom": not args.no_opaque_bottom,
        "repeat": args.repeat,
        "workers": workers(),
        "loadavg": loads,
        "samples": samples,
    }


def _format(report: dict, scale: float) -> str:
    medians = {
        name: {key: statistics.median(values) for key, values in rows.items()}
        for name, rows in report["samples"].items()
    }
    flat = medians.get("flat", {}).get("full")
    lines = [
        f"{report['size']}x{report['size']}, {LAYERS} dense Normal layers, "
        f"{'opaque' if report['opaque_bottom'] else 'non-opaque'} bottom, "
        f"{report['workers']} band workers, medians of {report['repeat']}",
        "",
        f"| config | full | vs flat | tick1 | tick2 | full x{scale:g} | tick2 x{scale:g} |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, row in medians.items():
        ratio = f"{row['full'] / flat:.2f}x" if flat else "n/a"
        lines.append(
            f"| {name} | {row['full']:.3f} s | {ratio} | {row['tick1']:.3f} s"
            f" | {row['tick2']:.3f} s | {row['full'] * scale:.2f} s"
            f" | {row['tick2'] * scale:.2f} s |"
        )
    lines.append("")
    lines.append("loadavg per round: " + "; ".join(report["loadavg"]))
    return "\n".join(lines)


def _configs(text: str) -> list[str]:
    names = [part for part in text.split(",") if part]
    unknown = [name for name in names if name not in CONFIGS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown configuration(s): {', '.join(unknown)}")
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=5000)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--no-opaque-bottom", action="store_true")
    parser.add_argument("--configs", type=_configs, default=list(CONFIGS))
    parser.add_argument("--scale", type=float, default=4.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    report = measure(args)
    print(json.dumps(report, indent=1) if args.json else _format(report, args.scale))
    return 0


if __name__ == "__main__":
    sys.exit(main())
