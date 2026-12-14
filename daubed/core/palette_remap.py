"""Move an indexed image onto a different palette by nearest colour.

The sibling of `core/palette_reorder.py`, with the same shape: prepare the
replacement layers and scalars, mutate nothing, and let the caller record one
step. A reorder keeps every colour and renumbers; a remap replaces the colour
table and rewrites every pixel to the nearest entry of the new one, which is
the ordinary job of retargeting a sprite from one PLAYPAL to another.

**Transparency is carried structurally, never by colour proximity.** Every
source index that renders transparent today keeps its own number and is alpha 0
in the result: an alpha-0 entry of the source palette, and a stray index in use
past the source palette's end (the display LUTs pad those to transparent).
Those are the *carriers*. A Doom PLAYPAL carries no alpha at all, so "refuse
when the target has no transparent entry" would refuse the primary use case;
instead each carrier's entry in the target is set to alpha 0, and no opaque
source colour is allowed to land on it.

**The colour search is independent of image size.** Every pixel sharing a
source index shares its answer, so an undithered remap is a 256-entry index
LUT built by one nearest search over the palette, and only its application
scales with pixels. The LUT is returned as an `(8, 8, 256)` stack indexed by
document position modulo 8, so an ordered dither varies the answer per Bayer
cell through the same single code path.

**Ordered dither runs the search once per Bayer cell, not once per pixel.**
Each of the 64 cells adds one signed offset, centred on zero, to every source
colour before matching, so the build is 64 searches over the palette whatever
the image size. The offset is added identically to all three channels: that
moves along the grey axis, which dithers between the neighbours of a ramp
rather than shifting hue, and a sprite palette is mostly ramps. Its magnitude
scales with the target palette's own `spread`, so 100% means roughly one
neighbour gap on whatever palette is loaded. Offsets are rounded to whole
channel steps before the search: the search truncates floats, which would bias
every cell darker, and cells sharing a rounded step share one search.

**A source index whose colour is unchanged at its own number stays put.**
Real Doom palettes hold byte-identical duplicate entries (doom.wad's has 249
unique colours in 256), and a plain nearest search sends every pixel on the
second of a pair to the first. Remapping onto a slightly edited copy of the
same palette would then renumber pixels whose colour did not change, and
remapping onto the identical palette is the identity by construction.

**Error diffusion (Floyd-Steinberg, Atkinson) works per pixel, not per
index**, through `core/error_diffusion.py`, each layer on its own, top-left
raster, hidden layers included. Carriers and stable indices are *barriers*:
they keep their numbers through the undithered LUT, error aimed at them is
dropped and they send none, so no colour bleeds across a transparent hole or
off an unchanged colour. Everything else lands on an entry the nearest search
could reach (`Palette.eligible_indices`, the same rule), so the two methods
cannot disagree about which entries are allowed. The arithmetic is integer
fixed point, so the result does not depend on scan order. It is the one
method whose cost scales with pixels (seconds at 4096x4096), so it reports
progress, and everything a remap can refuse is answered first by `precheck`,
which does no pixel work: a caller runs that, commits a live tool, then
prepares exactly once.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from daubed.core.document import depth_for
from daubed.core.error_diffusion import KERNELS, diffuse, step_count
from daubed.core.history.structural import DocumentScalars
from daubed.core.layer import Layer
from daubed.core.palette import LUT_SIZE, Palette
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.stamp import BAYER_8

RENUMBERED_WARNING = "Every pixel was remapped to the nearest colour in the new palette."

CELL = 8

#: Every dither method a remap takes, in the order a picker lists them.
METHODS = ("none", "ordered", "floyd-steinberg", "atkinson")

#: `spread` of a palette with no two distinct colours, where there is no gap
#: to measure. Close to a real PLAYPAL's measured median of 12.
FALLBACK_SPREAD = 16.0


class RemapRefused(Exception):
    """A remap that cannot be done. The message is the sentence the UI shows."""


@dataclass(frozen=True)
class Remap:
    """A prepared remap: replacement layers, document scalars and the LUT.

    Pieces rather than a new `Document`, for the reason `palette_reorder.Reorder`
    gives: the document being edited has to survive with its undo stack.
    `lut` is always the undithered answer, which is what a colour readout or a
    changed-pixel count should read even when the layers were dithered.
    """

    layers: list[Layer]
    scalars: DocumentScalars
    lut: np.ndarray
    warnings: tuple[str, ...] = ()


def carrier_indices(document) -> tuple[int, ...]:
    """Every index that renders transparent in `document` today, ascending.

    The source palette's alpha-0 entries, plus every stray index actually in
    use past the palette's end. Scanned from the raw pixels rather than via
    `palette_ops.index_counts`, which sizes its answer to the palette and so
    cannot see a stray at all.
    """
    source = document.palette
    if source is None:
        raise ValueError("only an indexed document has a palette to remap")
    carriers = set(source.transparent_indices)
    for layer in document.layers:
        if layer.pixels.size:
            used = np.unique(layer.pixels)
            carriers.update(int(i) for i in used[used >= len(source)])
    return tuple(sorted(carriers))


def result_palette(source: Palette, target: Palette, carriers) -> Palette:
    """`target` with every carrier's entry made alpha 0, RGB kept.

    Through `with_entries` so `trns_length` grows to cover the last carrier:
    a PLAYPAL has no tRNS at all, and a palette built with its length left at
    `None` would hold the holes in memory and lose them in the saved file.
    `source` is unused today and kept so the signature names both palettes.
    """
    for index in carriers:
        if index >= len(target):
            raise RemapRefused(
                f"The image is transparent at index {index}, but the new palette "
                f"has only {len(target)} colours, so the hole has nowhere to go."
            )
    return target.with_entries(
        {index: (*target.entries[index, :3], 0) for index in carriers}
    )


def spread(palette: Palette) -> float:
    """The median nonzero nearest-neighbour RGB distance among `palette`'s
    entries: the typical gap between one colour and the next.

    Nonzero only, because real palettes hold byte-identical duplicates (twelve
    entries of doom.wad's PLAYPAL have a twin), and a palette padded out with
    repeats would otherwise measure 0 and silently switch dither off.
    `FALLBACK_SPREAD` when there are no two distinct colours at all.
    """
    rgb = palette.entries[:, :3].astype(np.float64)
    if len(rgb) < 2:
        return FALLBACK_SPREAD
    diff = rgb[:, None, :] - rgb[None, :, :]
    distance = np.sqrt((diff * diff).sum(axis=-1))
    np.fill_diagonal(distance, np.inf)
    nearest = distance.min(axis=1)
    nonzero = nearest[nearest > 0]
    return float(np.median(nonzero)) if nonzero.size else FALLBACK_SPREAD


def dither_offsets(target: Palette, dither: int) -> np.ndarray:
    """`(8, 8) float` signed offset per Bayer cell, strictly inside
    `(-strength/2, +strength/2)` and centred on zero, so a flat field keeps
    its mean colour."""
    strength = (dither / 100.0) * spread(target)
    return ((BAYER_8.astype(np.float64) + 0.5) / 64.0 - 0.5) * strength


def _stable_indices(source: Palette, target: Palette, result: Palette) -> np.ndarray:
    """Source indices whose colour is unchanged at their own number and not a
    hole in the result: the ones every method leaves where they are."""
    shared = min(len(source), len(target))
    return np.flatnonzero(
        (source.entries[:shared, :3] == target.entries[:shared, :3]).all(axis=1)
        & (result.entries[:shared, 3] != 0)
    )


def index_luts(source: Palette, target: Palette, carriers, *, dither: int = 0) -> np.ndarray:
    """`(8, 8, 256) uint8` mapping a source index to its result index per
    Bayer cell.

    Seeded with `np.arange`, and a carrier is never written: that seed is what
    keeps each carrier on its own number, stray indices in use included. The
    search runs against `target` with the carriers excluded, since `target`
    itself does not yet know those entries are holes.

    One search per distinct rounded cell offset, so `dither=0` (every offset
    zero) is a single search repeated across the stack. The stability rule
    holds in every cell: an unchanged colour is not dithered off its own number.

    A target with no entry an opaque colour may land on raises `ValueError`
    here; `precheck` turns that into the refusal before this is ever reached.
    """
    carrier_set = frozenset(int(i) for i in carriers)
    result = result_palette(source, target, carriers)

    seed = np.arange(LUT_SIZE, dtype=np.uint8)
    movable = np.array(
        [i for i in range(len(source)) if i not in carrier_set], dtype=np.intp
    )
    stable = _stable_indices(source, target, result)
    colours = source.entries[movable, :3].astype(np.float64)

    steps = np.rint(dither_offsets(target, dither))
    offsets, cell_plane = np.unique(steps, return_inverse=True)
    planes = np.empty((offsets.size, LUT_SIZE), dtype=np.uint8)
    for k, offset in enumerate(offsets):
        lut = seed.copy()
        if movable.size:
            shifted = np.clip(colours + offset, 0, 255)
            lut[movable] = target.nearest_indices(shifted, exclude=carrier_set)
        lut[stable] = stable.astype(np.uint8)
        planes[k] = lut

    return planes[cell_plane.reshape(-1)].reshape(CELL, CELL, LUT_SIZE)


def _prepare(document, target: Palette) -> tuple[tuple[int, ...], Palette] | None:
    """The carriers and the result palette, or `None` for a no-op. Raises
    `RemapRefused` for everything a remap can refuse, before any pixel work."""
    source = document.palette
    if source is None:
        raise ValueError("only an indexed document has a palette to remap")
    carriers = carrier_indices(document)
    palette = result_palette(source, target, carriers)
    if palette == source:
        return None
    carrier_set = frozenset(carriers)
    if any(i not in carrier_set for i in range(len(source))):
        try:
            target.eligible_indices(exclude=carrier_set)
        except ValueError as error:
            raise RemapRefused(
                "Every colour in the new palette is transparent or holds the "
                "image's own transparency, so opaque pixels have nowhere to go."
            ) from error
    return carriers, palette


def precheck(document, target: Palette) -> Palette | None:
    """Whether remapping `document` onto `target` can happen, without the
    pixel work: the result palette, or `None` when it would change nothing.

    Raises `RemapRefused` with the sentence the UI shows. Cheap enough to run
    before committing a live tool, so a refused or no-op remap lands nothing,
    and the one real prepare after it runs exactly once.
    """
    prepared = _prepare(document, target)
    return None if prepared is None else prepared[1]


def remap(
    document,
    target: Palette,
    *,
    dither: int = 0,
    method: str = "ordered",
    progress: Progress = NULL_PROGRESS,
) -> Remap | None:
    """Prepare the edit that moves `document` onto `target`.

    `None` when the result palette equals the current one, so the caller
    records nothing. Raises `RemapRefused` when a carrier falls past the end
    of `target`, or when `target` has no entry an opaque colour may land on.

    `method` is one of `METHODS`, and `dither` its strength in percent, 0 for
    none whatever the method. `"ordered"` is a Bayer dither anchored to
    document coordinates, the same as `stipple_mask`'s; the two error
    diffusion methods pass that percentage of each pixel's error on, reporting
    to `progress` as they go (see the module docstring).
    """
    if method not in METHODS:
        raise ValueError(f"unknown dither method {method!r}")
    prepared = _prepare(document, target)
    if prepared is None:
        return None
    carriers, palette = prepared
    source = document.palette

    if method in KERNELS and dither:
        undithered = index_luts(source, target, carriers)
        layers, new_max_index = _diffused_layers(
            document, target, palette, carriers, undithered[0, 0],
            KERNELS[method], dither, progress,
        )
    else:
        ordered = dither if method == "ordered" else 0
        luts = index_luts(source, target, carriers, dither=ordered)
        undithered = luts if not ordered else index_luts(source, target, carriers)
        height, width = document.size.h, document.size.w
        rows = (np.arange(height) % CELL)[:, None]
        cols = (np.arange(width) % CELL)[None, :]
        layers = [
            layer.replacement(luts[rows, cols, layer.pixels], keep_uid=True)
            for layer in document.layers
        ]
        used = [np.unique(layer.pixels) for layer in document.layers if layer.pixels.size]
        in_use = np.unique(np.concatenate(used)) if used else np.zeros(1, dtype=np.intp)
        # Over the whole stack, not one plane: a dithered cell can reach a higher
        # index than the undithered answer, and `validate()` would then refuse it.
        new_max_index = int(luts[:, :, in_use].max())
    # Never narrows, the rule `sync_save_bit_depth` keeps: a 4-bit file stays
    # 4-bit even when two colours would fit in 1.
    save_bit_depth = max(document.save_bit_depth, depth_for(new_max_index, len(palette)))

    return Remap(
        layers=layers,
        # Through `of()` so a field `DocumentScalars` grows is carried rather
        # than a `TypeError`. The carried order is cleared: a remap is not a
        # permutation, so the old one no longer describes this palette.
        scalars=dataclasses.replace(
            DocumentScalars.of(document),
            palette=palette,
            save_bit_depth=save_bit_depth,
            palette_order_since_load=None,
        ),
        lut=undithered[0, 0].copy(),
        warnings=(RENUMBERED_WARNING,),
    )


def _diffused_layers(document, target, palette, carriers, lut, kernel, amount, progress):
    """Every layer error-diffused onto `target`, hidden ones included, and the
    highest index any of them now uses.

    Carriers and stable indices are barriers and go through the undithered
    `lut`, which keeps each on its own number. Everything else lands on an
    eligible entry, mapped back from its position in that list.
    """
    source = document.palette
    fixed_indices = np.union1d(
        np.asarray(carriers, dtype=np.intp), _stable_indices(source, target, palette)
    )
    eligible = target.eligible_indices(exclude=frozenset(carriers)).astype(np.uint8)
    candidates_rgb = target.entries[eligible, :3]
    height, width = document.size.h, document.size.w
    steps = step_count(height, width, kernel)
    total = steps * len(document.layers)
    layers = []
    new_max_index = 0
    for number, layer in enumerate(document.layers):
        pixels = layer.pixels
        # The padded LUT, so a stray index past the palette's end reads as a
        # colour rather than raising; strays are carriers, so it is never used.
        rgb = source.lut_straight[pixels, :3]
        fixed = np.isin(pixels, fixed_indices)
        positions = diffuse(
            rgb, fixed, candidates_rgb, kernel, amount,
            progress=progress, progress_offset=number * steps, progress_total=total,
        )
        # Built in place rather than through `np.where`, which would first
        # build a whole-layer copy of both operands.
        out = lut[pixels]
        moving = ~fixed
        out[moving] = eligible[positions[moving]]
        del positions
        if out.size:
            new_max_index = max(new_max_index, int(out.max()))
        layers.append(layer.replacement(out, keep_uid=True))
    return layers, new_max_index
