"""Whether a merge's one 8-bit rounding would be magnified into a visible change.

Both merge commands store the merged truecolour block as straight RGBA8, so it
is rounded once. With Normal layers above, that moves a packed premultiplied
channel by up to two steps (measured, not proven: two 600-case sweeps never saw
more). A blend mode whose `B(cb, cs)` has slope above 1 magnifies the move.
In `cb`, where the block is the backdrop of a layer above it, Colour Dodge and
Colour Burn are unbounded, Soft Light reaches 4 and Overlay 2. In `cs`, where
the block is inside an isolated group whose content is the source, Dodge and
Burn are unbounded and Hard Light reaches 2. The other separable modes stay at
or below 1 in both, so a stack holding none of these five never composites.

Where one of them could see the block, the check measures rather than reasons:
it composites the stack before and after the merge over the cells that can
move, and refuses past `ROUNDING_TOLERANCE`. A cell cannot move when the
topmost contributing member there is opaque, Normal and at full opacity, since
the merged block then stores that pixel exactly; typical opaque artwork leaves
only its anti-aliased edges. Compositing is purely per cell, groups included,
so the candidate cells are gathered from every layer into one strip and
flattened in chunks, and the first chunk past the tolerance refuses.

Document-free and duck-typed on the document, like `layer_tree`, so
`Document.merge_down_refusal` can call it without a circular import. Indexed
documents never blend, so callers ask only for truecolour.
"""

from __future__ import annotations

import dataclasses
import weakref
from collections.abc import Sequence

import numpy as np

from daubed.core.flatten import flatten_rgba
from daubed.core.geometry import Size
from daubed.core.layer import BlendMode, Layer
from daubed.core.layer_tree import LayerGroup, ancestors, span

#: Modes whose blend function has slope above 1 in the backdrop or the source.
AMPLIFYING_MODES = frozenset({
    BlendMode.COLOR_DODGE,
    BlendMode.COLOR_BURN,
    BlendMode.OVERLAY,
    BlendMode.SOFT_LIGHT,
    BlendMode.HARD_LIGHT,
})

#: Premultiplied steps a gated merge may move a packed channel: the most a
#: Normal stack moved in two seeded sweeps, a measured figure, not a bound.
ROUNDING_TOLERANCE = 2

#: Candidate cells composited per pass; the first pass past the tolerance stops.
CHUNK_CELLS = 65536


class MergeRefused(ValueError):
    """A merge the checks refuse; its text is for the user.

    A subclass so a caller catches refusals and nothing else: a caller bug
    stays a plain `ValueError` or `IndexError` and is never shown as a message.
    """


def premultiplied(rgba: np.ndarray) -> np.ndarray:
    """Straight RGBA8 to int32 premultiplied channels, rounded as the display
    packs them: `(c * a + 127) // 255`, alpha kept as it is."""
    channels = rgba.astype(np.int32)
    alpha = channels[..., 3:4]
    channels[..., :3] = (channels[..., :3] * alpha + 127) // 255
    return channels


def _contributes(node: Layer | LayerGroup) -> bool:
    return node.visible and node.opacity > 0.0


Amplifier = tuple[int, Layer | LayerGroup, tuple[int, int]]


def _amplifiers(document, chosen: list[int]) -> list[Amplifier]:
    """(top index, node, covered layer range) for each amplifier that could see
    the block, topmost first. A layer covers itself; a group its span."""
    layers, groups = document.layers, document.layer_groups
    top = chosen[-1]
    found: dict[int, Amplifier] = {}
    for index in range(top + 1, len(layers)):
        layer = layers[index]
        if layer.blend_mode in AMPLIFYING_MODES and _contributes(layer):
            found[layer.uid] = (index, layer, (index, index + 1))
    containing = {group.uid for group in ancestors(groups, layers[top].group_uid)}
    for group in groups:
        if group.blend_mode not in AMPLIFYING_MODES or not _contributes(group):
            continue
        lo, hi = span(layers, groups, group.uid)
        if lo > top or group.uid in containing:
            found[group.uid] = (hi - 1, group, (lo, hi))
    return sorted(found.values(), key=lambda entry: entry[0], reverse=True)


def _cover(layers: Sequence[Layer], lo: int, hi: int) -> np.ndarray:
    """Cells where any visible layer in `[lo, hi)` is not fully transparent."""
    shown = [layer.pixels[:, :, 3] > 0 for layer in layers[lo:hi] if layer.visible]
    if not shown:
        return np.zeros(layers[lo].pixels.shape[:2], dtype=bool)
    return np.logical_or.reduce(shown)


def _candidates(document, chosen: list[int]) -> np.ndarray:
    """Cells where the merged block's pixel is not one member's exact pixel."""
    layers = document.layers
    shape = layers[0].pixels.shape[:2]
    moving = np.zeros(shape, dtype=bool)
    settled = np.zeros(shape, dtype=bool)
    for index in reversed(chosen):
        layer = layers[index]
        if not _contributes(layer):
            continue
        alpha = layer.pixels[:, :, 3]
        fresh = (alpha > 0) & ~settled
        if layer.opacity == 1.0 and layer.blend_mode is BlendMode.NORMAL:
            moving |= fresh & (alpha < 255)
        else:
            moving |= fresh
        settled |= alpha > 0
    return moving


def _gathered(layer: Layer, cells: np.ndarray) -> Layer:
    strip = layer.pixels.reshape(-1, 4)[cells][None]
    return dataclasses.replace(layer, pixels=strip)


def _moving_cells(document, chosen: list[int], slot: int, cells: np.ndarray) -> np.ndarray:
    """Which of `cells` (flat indices) the merge moves past the tolerance."""
    size = Size(len(cells), 1)
    groups = document.layer_groups
    strips = [_gathered(layer, cells) for layer in document.layers]
    before = flatten_rgba(strips, size, groups=groups)
    # Exactly as `merged_layer` and `Document.merge_down` build the block.
    block = flatten_rgba([strips[i] for i in chosen], size)
    members = set(chosen)
    rest = [layer for index, layer in enumerate(strips) if index not in members]
    rest.insert(slot, Layer(pixels=block, group_uid=strips[chosen[0]].group_uid))
    after = flatten_rgba(rest, size, groups=groups)
    moved = np.abs(premultiplied(after) - premultiplied(before)).max(axis=2)
    return moved[0] > ROUNDING_TOLERANCE


def _measure(document, chosen: list[int], slot: int) -> Layer | LayerGroup | None:
    amplifiers = _amplifiers(document, chosen)
    if not amplifiers:
        return None
    layers = document.layers
    candidates = _candidates(document, chosen)
    covers = []
    reach = np.zeros_like(candidates)
    for top, node, (lo, hi) in amplifiers:
        if isinstance(node, LayerGroup) and lo <= chosen[-1]:
            cover = np.ones_like(candidates)  # It contains the block.
        else:
            cover = _cover(layers, lo, hi)
        covers.append(cover.reshape(-1))
        reach |= cover
    cells = np.flatnonzero(candidates & reach)
    for start in range(0, len(cells), CHUNK_CELLS):
        chunk = cells[start : start + CHUNK_CELLS]
        moving = _moving_cells(document, chosen, slot, chunk)
        if moving.any():
            hit = chunk[moving]
            # Names one for the message; it need not be the only cause.
            return next(
                (node for (_, node, _), cover in zip(amplifiers, covers) if cover[hit].any()),
                amplifiers[0][1],
            )
    return None


# The culprit by uid, so a closed document's pixels are not kept alive.
_cache: tuple[weakref.ref, tuple, int | None] | None = None


def _by_uid(document, uid: int | None) -> Layer | LayerGroup | None:
    if uid is None:
        return None
    return next(node for node in (*document.layers, *document.layer_groups) if node.uid == uid)


def _key(document, chosen: list[int], slot: int) -> tuple:
    return (
        document.revision,
        document.size,
        tuple(document.layer_groups),
        tuple(chosen),
        slot,
        tuple(
            (layer.uid, layer.revision, layer.visible, layer.opacity,
             layer.blend_mode, layer.group_uid)
            for layer in document.layers
        ),
    )


def rounding_culprit(document, members: Sequence[int], slot: int) -> Layer | LayerGroup | None:
    """The amplifier to name when merging `members` into one layer at `slot`
    moves the picture past `ROUNDING_TOLERANCE`, else None.

    Caches one verdict, since a click queries, lands a live tool, then the
    command asks again; a landed tool bumps a revision, so that recomputes.
    """
    global _cache
    chosen = sorted(set(members))
    key = _key(document, chosen, slot)
    if _cache is not None and _cache[0]() is document and _cache[1] == key:
        return _by_uid(document, _cache[2])
    verdict = _measure(document, chosen, slot)
    _cache = (weakref.ref(document), key, None if verdict is None else verdict.uid)
    return verdict
