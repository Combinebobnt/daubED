"""Shared by the Recolour Wizard aim tests: a region's Quick samples taken
from a real `RegionRunner`, and the oracle that reads where the run really
put the region."""

from __future__ import annotations

import numpy as np

from daubed.core import target_solve as ts
from daubed.core.palette_ops import index_counts
from daubed.ops import aim
from daubed.ops.recolour_chain import RegionRunner


def run(document, recipe) -> RegionRunner:
    runner = RegionRunner(document)
    runner.run(recipe)
    return runner


def quick_region(row, runner) -> aim.QuickRegion:
    """What `row`'s Quick adjust rewrites, as the wizard gathers it."""
    chain = runner.chain(row)
    base = chain.state_before(0)
    weights = runner.weights(row) if base.palette is not None else None
    return aim.quick_region(base, weights)


def landed(document, recipe, row, kind=ts.MEAN) -> ts.Stats:
    """The region's figures on the run's real result, weighted by use times
    reach from the starting image: the oracle, sharing nothing with the search."""
    runner = run(document, recipe)
    final = runner.final_state()
    weights = runner.weights(row)
    if document.palette is not None:
        entries = np.asarray(final.palette.entries)
        reach = np.ones(len(entries)) if weights is None else weights
        use = index_counts(document) * reach * (entries[:, 3] > 0)
        return ts.statistics(ts.Samples(entries[:, :3].copy(), use.astype(np.float64)), kind)
    pixels = final.layer.pixels.reshape(-1, 4)
    cover = np.full(len(pixels), 255) if weights is None else weights.reshape(-1).astype(np.int64)
    if document.selection is not None:
        # Combined as the runner combines them, rounded to a coverage byte.
        chosen = document.selection.filled_coverage_window(document.rect).reshape(-1)
        cover = (cover * chosen + 127) // 255
    reach = cover / 255.0
    return ts.statistics(ts.Samples(pixels[:, :3].copy(), reach * (pixels[:, 3] > 0)), kind)
