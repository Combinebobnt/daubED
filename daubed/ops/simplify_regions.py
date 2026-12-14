"""Simplify Regions: merge small areas into their neighbours, then flatten each.

Three steps: give each pixel a key (its tone band, the mean of R, G and B cut
into Levels equal steps, or its exact colour), merge every connected region
of one key smaller than Min area into the neighbour it shares the most border
with, smallest first, and refill each final region with one colour. The merge
itself is `core/region_merge.py`, whose docstring carries the argument for
its order and for the vectorised rounds.

**Not a mode of Despeckle.** Despeckle is tile-local by construction (an
island of at most its area and that island's boundary lie within a fixed
halo), exact-colour and writes only the islands. Here a merged region can
keep growing and cascade across the layer, so no halo bounds it, regions are
grouped by band, and every pixel of every region is rewritten.

**Indexed documents keep their indices authoritative.** On an indexed layer a
region always takes its most common index (ties to the lowest), the palette is
never written and no colour is minted; Fill is hidden there. Tone bands are
read from each palette entry's RGB, so two indices in one band form one
region. A pixel whose entry has alpha 0, or whose index is past the palette's
end, belongs to no region, contributes no border and is never written; so is a
truecolour pixel with alpha 0. Partial alpha takes part: on truecolour alpha
is never changed, and on indexed a pixel moving to the majority index takes
that entry's alpha.

**Mean colour is weighted by alpha**, so a faint fringe pixel cannot pull a
region's colour, and rounded half to even. Most common colour picks the RGB
value with the most pixels, ties to the lowest, and so adds no new colour.

**The selection gates the write; the regions are read from the whole layer**,
as in Despeckle: inside a selection the result equals the whole-image run
masked down to it, and a region crossing the selection's edge takes the
colour of the whole region. A feathered selection blends by coverage.
Cropping the work to the selection would be cheaper on a huge layer, but the
same pixels would then come out differently depending on what is selected
around them.

**One whole-layer render, cached in a closure** (Smart Fill's shape): the
first `render(rect)` computes the whole layer and later calls crop it, and
`apply` writes only once the whole result exists, so a cancel leaves nothing
to undo. Preview is on by default for Smart Fill's reason: the build runs off
the GUI thread and a newer value supersedes it, so the dialog never waits.
Not brushable: its first tile would render the whole layer without progress.

**Cost.** Measured end to end at 5000x5000 on the development machine: a
noisy photo at the defaults takes 5 to 10 s, and the worst structured case (a
1 px checkerboard, every pixel its own region: 25M regions, 50M borders)
about 50 s of CPU at a 3.3 GB peak. That peak needs `merge_small` to own the
border arrays, which is why they are passed in a list it empties.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.options import BoolOption, ChoiceOption, IntOption
from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled
from daubed.core.region_merge import (
    crack_borders,
    fill_common,
    fill_mean,
    final_labels,
    label_components,
    merge_small,
    region_rank,
)
from daubed.ops.base import CATEGORY_NOISE, MENU_EFFECTS, Operation, choice_value
from daubed.ops.kernel import masked_candidate
from daubed.ops.smart_fill import commit_fill

GROUP_TONE = "tone"
GROUP_EXACT = "exact"
GROUP_CHOICES = ((GROUP_TONE, "Tone bands"), (GROUP_EXACT, "Exact colour"))
FILL_MEAN = "mean"
FILL_COMMON = "common"
FILL_CHOICES = ((FILL_MEAN, "Mean colour"), (FILL_COMMON, "Most common colour"))

_GROUP = ChoiceOption(
    name="group_by", label="Group by", choices=GROUP_CHOICES, default=GROUP_TONE,
    tip=(
        "Tone bands groups pixels whose brightness falls in the same band. "
        "Exact colour groups only pixels of exactly the same value."
    ),
)
_LEVELS = IntOption(
    name="levels", label="Levels", minimum=2, maximum=16, default=4, slider=True,
    tip="How many brightness bands Tone bands cuts the image into. Not used by Exact colour.",
)
_MIN_AREA = IntOption(
    name="min_area", label="Min area", minimum=2, maximum=4096, default=25, suffix=" px",
    slider=True,
    tip=(
        "Every area smaller than this merges into the neighbour it shares the "
        "most border with, smallest first, until none is left."
    ),
)
_DIAGONALS = BoolOption(
    name="diagonals", label="Connect diagonals", default=False,
    tip=(
        "Count pixels touching only at a corner as one area, so a thin "
        "diagonal line stays whole instead of breaking into single pixels."
    ),
)
_FILL = ChoiceOption(
    name="fill", label="Fill", choices=FILL_CHOICES, default=FILL_MEAN,
    tip=(
        "Mean colour averages each area. Most common colour uses the colour "
        "it holds most of, so no new colour appears."
    ),
)

#: Progress weights out of 100: labelling, borders, merging, filling.
_LABEL, _BORDERS, _MERGE = 20, 30, 90


def _keys(pixels, palette, group: str, levels: int):
    """Each pixel's grouping key and whether it takes part at all."""
    if palette is None:
        valid = pixels[:, :, 3] > 0
        if group == GROUP_EXACT:
            return np.ascontiguousarray(pixels).view(np.uint32)[:, :, 0], valid
        total = pixels[:, :, :3].sum(axis=2, dtype=np.int32)
        return np.minimum(total * levels // 765, levels - 1), valid
    entries = palette.entries
    taken = np.zeros(256, dtype=bool)
    taken[: len(entries)] = entries[:, 3] > 0
    valid = taken[pixels]
    if group == GROUP_EXACT:
        return pixels, valid
    band = np.zeros(256, dtype=np.int32)
    band[: len(entries)] = np.minimum(
        entries[:, :3].sum(axis=1, dtype=np.int32) * levels // 765, levels - 1
    )
    return band[pixels], valid


def simplify(pixels, palette, values, progress: Progress = NULL_PROGRESS):
    """The whole layer simplified: `(h, w, 4)` RGBA or `(h, w)` indices."""
    group = choice_value(values, _GROUP.name, GROUP_CHOICES, _GROUP.default)
    fill = choice_value(values, _FILL.name, FILL_CHOICES, _FILL.default)
    levels = _LEVELS.clamp(values.get(_LEVELS.name, _LEVELS.default))
    min_area = _MIN_AREA.clamp(values.get(_MIN_AREA.name, _MIN_AREA.default))
    diagonals = _DIAGONALS.clamp(values.get(_DIAGONALS.name, _DIAGONALS.default))

    progress.report(0, 100, "Finding areas")
    keys, valid = _keys(pixels, palette, group, levels)
    labels, count = label_components(keys, valid, diagonals=diagonals)
    del keys
    if not count:
        return pixels.copy()
    progress.report(_LABEL, 100, "Measuring borders")
    borders = list(crack_borders(labels))

    def report(merged, initial):
        progress.report(
            _BORDERS + (_MERGE - _BORDERS) * merged // max(initial, 1), 100, "Merging areas"
        )

    # Every array handed over unnamed, so merge_small can free each once it has its own.
    root, _stats = merge_small(
        np.bincount(labels[valid], minlength=count),
        region_rank(count),
        borders,
        min_area,
        report=report,
    )
    check_cancelled()
    progress.report(_MERGE, 100, "Filling areas")
    regions, final = final_labels(labels, root)
    del labels, root
    owner = regions[valid]
    if palette is not None:
        out = pixels.copy()
        out[valid] = fill_common(pixels[valid], owner, final, 8).astype(np.uint8)[owner]
        progress.report(100, 100, "Filling areas")
        return out
    taken = pixels[valid]
    if fill == FILL_COMMON:
        rgb = taken[:, :3].astype(np.int64)
        packed = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
        winner = fill_common(packed, owner, final, 24)
        colours = np.stack([winner >> 16, (winner >> 8) & 255, winner & 255], axis=1).astype(
            np.uint8
        )
    else:
        colours = fill_mean(taken, owner, final)
    out = pixels.copy()
    taken[:, :3] = colours[owner]
    out[valid] = taken
    progress.report(100, 100, "Filling areas")
    return out


def simplify_regions_render(document, values, progress: Progress = NULL_PROGRESS):
    """A `render(rect)` over the active layer: the first call simplifies the
    whole layer, every call crops that one result and masks it to the
    selection."""
    pixels = document.layers[document.active_index].pixels
    palette = document.palette
    selection = document.selection
    cache: list = []

    def render(rect: Rect) -> np.ndarray:
        if not cache:
            cache.append(simplify(pixels, palette, values, progress))
        original = pixels[rect.slices()]
        return np.array(masked_candidate(original, cache[0][rect.slices()], selection, rect))

    return render


class SimplifyRegionsOperation(Operation):
    name = "simplify_regions"
    icon = "effect-simplify-regions"
    title = "Simplify Regions..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_NOISE
    presets = True
    long_running = True
    status_tip = (
        "Merge small areas into their neighbours and fill each area with one colour. "
        "On an indexed image the palette is untouched."
    )

    def options_schema(self):
        return _GROUP, _LEVELS, _MIN_AREA, _DIAGONALS, _FILL

    def dialog_option_visible(self, name, values, document):
        if name == _FILL.name and document is not None:
            return document.palette is None
        return None

    def preview_window(self, values, document):
        return simplify_regions_render(document, values)

    def apply(self, document, values, progress: Progress) -> bool:
        render = simplify_regions_render(document, values, progress)
        selection = document.selection
        rect = document.rect if selection is None else selection.bounds.intersect(document.rect)
        if rect.is_empty:
            return False
        return commit_fill(document, rect, render, "Simplify Regions") is not None


__all__ = [
    "FILL_CHOICES",
    "GROUP_CHOICES",
    "SimplifyRegionsOperation",
    "simplify",
    "simplify_regions_render",
]
