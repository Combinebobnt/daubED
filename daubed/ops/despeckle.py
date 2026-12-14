"""Replace small exact-colour islands with a strict majority of their boundary.

For an output cell and area cap A, a connected witness of A+1 cells can be
found within A steps. A smaller island and all its boundary are also within
A steps. Thus both window seams supply a Chebyshev halo of A: a tile can
label its own components without inferring anything from past that halo.
Only the placed rect says where the real canvas ends; clamp padding is
neither a connected pixel nor a boundary vote.

The noisy and flat cases take different paths. Shifted comparisons detect
singletons in bulk and cheaply screen out impossible majorities. Larger
components union horizontal runs, so a solid region doesn't need a label
per pixel in the union step. Only small components enter boundary voting.
All of this work and scratch stays tile-local; the selection gates only the
final write, after the classification on original layer bytes.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.options import BoolOption, IntOption
from daubed.core.palette import Palette
from daubed.core.progress import Progress
from daubed.ops.base import CATEGORY_NOISE, MENU_EFFECTS, Operation
from daubed.ops.kernel import EdgeBehaviour, PlacedKernel, apply_kernel, kernel_preview, tiled

_AREA = IntOption(
    name="max_area", label="Max area", minimum=1, maximum=8, default=1,
    suffix=" px", slider=True,
    tip="Largest island to replace, counting diagonally connected pixels of the exact same value.",
)
_DETACHED = BoolOption(
    name="remove_detached", label="Remove detached specks", default=False,
    tip="Erase small islands whose entire real boundary is transparent.",
)

_TILE = 128
_EDGE = EdgeBehaviour.CLAMP
_OUTSIDE = -2  # Distinct from invalid palette index (-1), which counts as a neighbour.
_NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_DY, _DX = np.asarray(_NEIGHBOURS).T
_LINK_DX = (-1, 0, 1)  # Compare adjacent rows vertically and along both diagonals.


def _singletons(keys, alpha, single, out, remove_detached):
    """Vote on singleton boundaries in bulk, without sorting high-entropy tiles."""
    h, w = single.shape
    a = alpha[1:-1, 1:-1]
    promising = np.zeros_like(single)
    clear = single.copy() if remove_detached else None

    def shifted(arr, offset):
        dy, dx = offset
        return arr[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]

    # Split the 8 neighbours into 4 disjoint pairs: a majority must win at least one pair.
    for left, right in zip(_NEIGHBOURS[::2], _NEIGHBOURS[1::2]):
        la = shifted(alpha, left)
        promising |= (la == a) & (shifted(keys, left) == shifted(keys, right))
        if clear is not None:
            ra = shifted(alpha, right)
            clear &= ((la == 0) | (la == _OUTSIDE)) & ((ra == 0) | (ra == _OUTSIDE))

    # At a true or temporary window edge the pairs may be incomplete. Count those directly.
    promising[[0, -1], :] = True
    promising[:, [0, -1]] = True
    y, x = np.nonzero(promising & single)
    if y.size:
        row, col = y[:, None] + 1 + _DY, x[:, None] + 1 + _DX
        samples, alphas = keys[row, col], alpha[row, col]
        real = alphas != _OUTSIDE
        total = real.sum(axis=1)
        # A strict majority must occupy the median in any key order. Sort padding last.
        ordered = np.sort(np.where(real, samples, np.int64(1 << 32)), axis=1)
        winner = ordered[np.arange(y.size), total // 2]
        votes = ((samples == winner[:, None]) & (alphas == a[y, x, None])).sum(axis=1)
        replace = (votes > 1) & (2 * votes > total)
        _keys(out)[y[replace], x[replace]] = winner[replace]

    if clear is not None and clear.any():
        if out.shape[2] == 4:
            out[clear, 3] = 0
        else:
            y, x = np.nonzero(clear)
            row, col = y[:, None] + 1 + _DY, x[:, None] + 1 + _DX
            first = (alpha[row, col] == 0).argmax(axis=1)
            i = np.arange(y.size)
            out[y, x, 0] = keys[row[i, first], col[i, first]]


def _keys(pixels):
    # A native uint32 view is an exact, reversible key; its numeric order has no meaning.
    return (pixels if pixels.shape[2] == 1 else pixels.view(np.uint32))[:, :, 0]


def _links(keys, opaque):
    """Return horizontal runs' links, cross-row matches, and their incident cells."""
    _, w = keys.shape
    horizontal = opaque[:, :-1] & (keys[:, :-1] == keys[:, 1:])
    linked = np.zeros_like(opaque)
    linked[:, :-1] |= horizontal
    linked[:, 1:] |= horizontal
    cross = []
    for dx in _LINK_DX:
        upper = slice(max(-dx, 0), w - max(dx, 0))
        lower = slice(max(dx, 0), w - max(-dx, 0))
        same = opaque[:-1, upper] & (keys[:-1, upper] == keys[1:, lower])
        linked[:-1, upper] |= same
        linked[1:, lower] |= same
        cross.append((upper, lower, same))
    return horizontal, cross, linked


def _join_runs(horizontal, cross, linked):
    """Give each linked cell a component label and count pixels per label."""
    heads = linked.copy()
    heads[:, 1:] &= ~horizontal
    tails = linked.copy()
    tails[:, :-1] &= ~horizontal
    lengths = np.flatnonzero(tails) - np.flatnonzero(heads) + 1
    ids = (heads.cumsum(axis=None, dtype=np.intp) - 1).reshape(heads.shape)

    upper_ids, lower_ids = [], []
    for upper, lower, same in cross:
        above, below = ids[:-1, upper], ids[1:, lower]
        # Consecutive matches between the same two runs are a single union edge.
        same[:, 1:] &= (above[:, 1:] != above[:, :-1]) | (below[:, 1:] != below[:, :-1])
        upper_ids.append(above[same])
        lower_ids.append(below[same])
    upper_ids, lower_ids = np.concatenate(upper_ids), np.concatenate(lower_ids)

    parent = np.arange(lengths.size)
    while upper_ids.size:
        above, below = parent[upper_ids], parent[lower_ids]
        open_edges = above != below
        if not open_edges.any():
            break
        above, below = above[open_edges], below[open_edges]
        np.minimum.at(parent, np.maximum(above, below), np.minimum(above, below))
        # Parents only decrease. Pointer jumping restores direct root lookup before the next pass.
        while not np.array_equal(jump := parent[parent], parent):
            parent = jump
        upper_ids, lower_ids = upper_ids[open_edges], lower_ids[open_edges]

    return parent, ids, np.bincount(parent, weights=lengths, minlength=lengths.size)


def _small_islands(keys, alpha, horizontal, cross, linked, out, max_area, remove_detached):
    """Count each real boundary cell only once per component, even along concave edges."""
    parent, ids, areas = _join_runs(horizontal, cross, linked)
    eligible = (areas > 0) & (areas <= max_area)
    if not eligible.any():
        return
    y, x = np.nonzero(linked)
    labels = parent[ids[y, x]]
    keep = eligible[labels]
    y, x, labels = y[keep], x[keep], labels[keep]

    w = keys.shape[1]
    centre = (y + 1) * w + x + 1
    ka, aa = keys.ravel(), alpha.ravel()
    pairs = []
    for dy, dx in _NEIGHBOURS:
        neighbour = centre + dy * w + dx
        boundary = (aa[neighbour] != _OUTSIDE) & (ka[neighbour] != ka[centre])
        pairs.append(labels[boundary].astype(np.int64) * keys.size + neighbour[boundary])

    # Sorting the packed pixel ids deduplicates the set and gives document row-major order.
    owners, cells = np.divmod(np.unique(np.concatenate(pairs)), keys.size)
    if not cells.size:
        return
    totals = np.bincount(owners, minlength=areas.size)
    # Compare boundary opacity with the island's, not with other boundary pixels'.
    island_alpha = np.empty(areas.size, dtype=alpha.dtype)
    island_alpha[labels] = aa[centre]
    is_same_alpha = aa[cells] == island_alpha[owners]
    votes = (owners[is_same_alpha] << 32) | ka[cells[is_same_alpha]]
    keys_with_votes, counts = np.unique(votes, return_counts=True)
    who = keys_with_votes >> 32
    majority = (counts > areas[who]) & (2 * counts > totals[who])
    replacements = np.full(areas.size, -1, dtype=np.int64)
    replacements[who[majority]] = keys_with_votes[majority] & 0xFFFFFFFF
    replace = replacements[labels] >= 0
    _keys(out)[y[replace], x[replace]] = replacements[labels[replace]]

    if remove_detached:
        blocked = np.bincount(owners[aa[cells] != 0], minlength=areas.size)
        detached = (totals > 0) & (blocked == 0)
        erase = detached[labels]
        if out.shape[2] == 4:
            out[y[erase], x[erase], 3] = 0
        elif erase.any():
            first = np.r_[True, owners[:-1] != owners[1:]]
            donors = np.empty(areas.size, dtype=keys.dtype)
            donors[owners[first]] = ka[cells[first]]
            out[y[erase], x[erase], 0] = donors[labels[erase]]


def despeckle_kernel(
    canvas: Rect, *, max_area: int, remove_detached: bool = False, palette: Palette | None = None,
) -> PlacedKernel:
    """Build a pure placed kernel. Retain only output cells with a real halo of max_area.

    Windows carry uint8 RGBA, or one uint8 channel of raw indices with a palette.
    At the canvas edge only actual pixels are required. Padded output is left alone.
    """
    alpha_lut = None
    if palette is not None:
        alpha_lut = np.full(256, -1, dtype=np.int16)
        alpha_lut[:len(palette)] = palette.entries[:, 3]

    def run(window: np.ndarray, rect: Rect) -> np.ndarray:
        overlap = rect.intersect(canvas)
        if overlap.is_empty:
            return window.copy()
        real = overlap.translated(-rect.x, -rect.y).slices()
        pixels = window[real]
        if pixels.shape[2] == 4 and pixels.strides[2] != 1:
            pixels = np.ascontiguousarray(pixels)
        keys = _keys(pixels)
        if keys.size <= 1 or (keys == keys[0, 0]).all():
            return window.copy()
        alpha = pixels[:, :, 3] if alpha_lut is None else alpha_lut[keys]
        opaque = alpha > 0
        if not opaque.any():
            return window.copy()
        horizontal, cross, linked = _links(keys, opaque)
        single = opaque & ~linked
        has_single = single.any()
        has_multi = max_area > 1 and linked.any()
        result = window.copy()
        if has_single or has_multi:
            padded_keys = np.pad(keys, 1)
            padded_alpha = np.full(padded_keys.shape, _OUTSIDE, dtype=np.int16)
            padded_alpha[1:-1, 1:-1] = alpha
            if has_single:
                _singletons(padded_keys, padded_alpha, single, result[real], remove_detached)
            if has_multi:
                _small_islands(
                    padded_keys, padded_alpha, horizontal, cross, linked,
                    result[real], max_area, remove_detached,
                )
        return result

    return run


class DespeckleOperation(Operation):
    name = "despeckle"
    icon = "effect-despeckle"
    title = "Despeckle..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_NOISE
    presets = True
    long_running = True
    status_tip = "Replace small exact-colour islands with a matching-opacity boundary majority."

    def options_schema(self):
        return _AREA, _DETACHED

    def _build(self, values, document, *, progress: Progress | None = None):
        area = _AREA.clamp(values.get(_AREA.name, _AREA.default))
        detached = _DETACHED.clamp(values.get(_DETACHED.name, _DETACHED.default))
        kernel = despeckle_kernel(
            document.rect, max_area=area, remove_detached=detached, palette=document.palette,
        )
        reporting = {} if progress is None else {"progress": progress}
        return tiled(kernel, radius=area, edge=_EDGE, tile=_TILE, **reporting), area

    def preview_window(self, values, document):
        kernel, area = self._build(values, document)
        return kernel_preview(document, kernel, radius=area, edge=_EDGE)

    def apply(self, document, values, progress: Progress) -> bool:
        kernel, area = self._build(values, document, progress=progress)
        return apply_kernel(document, kernel, radius=area, edge=_EDGE, description="Despeckle")


__all__ = ["DespeckleOperation", "despeckle_kernel"]
