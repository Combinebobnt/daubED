"""The display flatten for truecolour documents: `core.flatten.flatten_rgba`'s
formulas in float32, with every layer that cannot change the result skipped,
packed straight to ARGB32 premultiplied.

**Not the reference, and allowed to differ from it by at most 1/255 per
channel.** `flatten_rgba` is float64 and allocates fresh intermediates per
layer, which at eight layers over a 5000x5000 canvas is seconds per full
recomposite. The display may therefore differ from
`pack_premultiplied(flatten_rgba(...))` by one step in any channel, a trade
decided on 2026-09-24 because no screen shows it and a multi-second Add Layer
or held Undo was what users actually saw. What reaches files is unaffected:
`save_flatten` still goes through the float64 reference, and the indexed path
is exact. The tests pin the tolerance over random stacks of every blend mode
rather than trusting the arithmetic.

**The rounding matches the reference's, step for step.** Colour is rounded to
straight uint8 and alpha to uint8, then premultiplied with
`pack_premultiplied`'s own `(c * a + 127) // 255`. Rounding the premultiplied
value once instead would save work, but on a semi-transparent result the two
routes can land two steps apart.

**The alpha byte is bit-identical to the reference's, not merely close.** A
straight value exactly on a .5 tie (alpha 17 under alpha 195 at opacity 0.25,
both Normal, reach alpha 62.5) rounds whichever way each precision's error
falls, and when alpha and colour both flip the same way their product lands
two steps off. With alpha exact, a one-step colour difference moves
`(c * a + 127) // 255` by at most one. So pixels whose float32 alpha sits
within `_TIE_WINDOW` of a tie replay their coverage in float64 with the
reference's operations; alpha does not depend on blend mode, so that replay
is short. Accumulating the whole alpha plane in float64 instead measured 30 to
40% slower per band; the replay touches about 3% of random pixels.

**The skips are exact, not approximations.** A hidden layer, one at opacity
0, and one whose alpha is zero across the band all have `src_a == 0`, so
"over" leaves the accumulator unchanged. The first layer that does contribute
composites over an empty backdrop, where every blend mode reduces to its own
colour, so it seeds the accumulator directly (inside a group only a Normal
one does, the one mode whose lerp over zeros is bit-equal to the seed), and a
band with one contributor at full opacity is packed from its own pixels,
byte-identical to the reference.

**Two halves, `accumulate` and `finalise`.** The float planes a stack
leaves behind are a complete backdrop: compositing more layers over them
gives exactly what one call over the whole stack gives, so a caller can keep
the planes of the layers under one it keeps changing. `finalise` rounds,
replays alpha ties through the same layer tree, and packs. Isolated groups
accumulate over transparency; faded Pass Through groups interpolate between
the incoming and outgoing premultiplied planes. Neither rounds its children.

**Grouped Dodge/Burn goes to `render/exact_rgba.py`, byte-identical to the
reference.** Group sources can land exactly on the half-step cutoffs, and
successive blends can amplify error even far from those cutoffs, so neither
replaying near a cutoff nor this path in float64 is sufficient: only the
reference's own operation order is. That module mirrors it, planar and in
place, at well under the reference's cost.

**Planar, not interleaved.** Scaling three colour channels by a per-pixel
alpha broadcasts along the innermost axis of an (h, w, 4) array, which numpy
does several times slower than a contiguous pass; on (4, h, w) planes the
same product broadcasts along the outermost axis instead. Measured on a
1.6 Mpx rect: about 5 ms per broadcast interleaved against 0.7 ms planar.
Colour accumulates premultiplied on a 0..255 scale and coverage on 0..1, and
Normal "over" is the lerp `dst + a * (cs - dst)`: the same value as
`cs * a + dst * (1 - a)` in fewer passes.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

import numpy as np

from daubed.core.blend import blend_separable
from daubed.core.geometry import Rect
from daubed.core.layer import BlendMode, Layer
from daubed.core.layer_tree import GroupNode, LayerGroup, compile_stack
from daubed.render.buffers import pack_premultiplied
from daubed.render.exact_rgba import composite_exact, pack_planes

_F = np.float32

#: How close to a .5 tie, in alpha steps, float32 alpha is not trusted to round
#: like the reference. Measured float32 error stays under 5e-5 of a step.
_TIE_WINDOW = 1.0 / 64

#: Group children's planes, reused per thread and nesting depth. Fresh ones
#: per group per band cost isolated groups 1.6x the flat stack at 5000x5000
#: on four band workers; reused, 1.1x. Rects over `_POOL_MAX_PIXELS` (four
#: compositor bands) allocate instead, so a pool thread never pins much.
_group_pool = threading.local()
_POOL_MAX_PIXELS = 1 << 18


def _contains_dodge_or_burn(nodes: Sequence[Layer | GroupNode]) -> bool:
    modes = (BlendMode.COLOR_DODGE, BlendMode.COLOR_BURN)
    for node in nodes:
        if isinstance(node, GroupNode):
            if node.group.opacity != 0.0 and (
                node.group.blend_mode in modes or _contains_dodge_or_burn(node.children)
            ):
                return True
        elif node.visible and node.opacity != 0.0 and node.blend_mode in modes:
            return True
    return False


def _contributors(nodes: Sequence[Layer | GroupNode], rows: slice, cols: slice):
    """Live groups and the layers with coverage in this band, bottom first."""
    found = []
    for node in nodes:
        if isinstance(node, GroupNode):
            if node.group.opacity != 0.0:
                found.append((node, None))
            continue
        if not node.visible or node.opacity == 0.0:
            continue
        px = node.pixels[rows, cols]
        if px[:, :, 3].max() == 0:
            continue
        found.append((node, px))
    return found


def _load(plane: np.ndarray, px: np.ndarray, opacity: float) -> None:
    """`px` into `plane` as (4, h, w) float32: colour 0..255, then coverage
    0..1 with the layer's opacity folded in."""
    plane[...] = np.moveaxis(px, 2, 0)
    plane[3] *= _F(opacity / 255.0)


def _replay_coverage(nodes, rows, cols, cover=None):
    """Replay coverage at alpha ties, in the reference's float64 order."""
    if cover is None:
        cover = np.zeros(rows.size, dtype=np.float64)
    for node in nodes:
        if isinstance(node, GroupNode):
            group = node.group
            if group.opacity == 0.0:
                continue
            if group.blend_mode is None:
                children = _replay_coverage(node.children, rows, cols, cover)
                cover = cover + group.opacity * (children - cover)
                continue
            src_a = _replay_coverage(node.children, rows, cols) * group.opacity
        else:
            if not node.visible or node.opacity == 0.0:
                continue
            src_a = node.pixels[rows, cols, 3].astype(np.float64) / 255.0 * node.opacity
        cover = src_a + cover * (1.0 - src_a)
    return cover


def _alpha_near_ties(alpha, nodes, rect, rows, cols) -> None:
    replay = _replay_coverage(nodes, rows + rect.y, cols + rect.x)
    alpha[rows, cols] = np.rint(np.clip(replay, 0.0, 1.0) * 255.0)


def tie_filter(layers: Sequence[Layer]) -> list[Layer]:
    """The layers `finalise` replays at an alpha tie: `_contributors`' own
    filter without its per-band coverage test, which cannot change a tie's
    coverage (a zero `src_a` leaves it exactly as it was). Used by the split
    cache to also tell whether either flat half has layers worth caching."""
    return [layer for layer in layers if layer.visible and layer.opacity != 0.0]


def accumulate(
    layers: Sequence[Layer], rect: Rect, dst: np.ndarray | None = None
) -> np.ndarray | None:
    """Composite flat `layers` over `rect` into (4, h, w) planes:
    float32, premultiplied colour on 0..255 then coverage on 0..1.

    With `dst` None the backdrop is empty and the first contributor seeds the
    planes; None comes back when nothing contributes. With `dst` given, every
    layer composites over it in place and `dst` is returned. The planes are
    float state, never rounded, so a backdrop can be kept and reused.
    """
    rows, cols = rect.slices()
    return _accumulate(_contributors(layers, rows, cols), rect, dst)


def _group_planes(shape: tuple[int, int, int], depth: int) -> np.ndarray:
    """This thread's planes for a group's children at nesting `depth`, or
    fresh ones for a rect too large to keep alive between calls."""
    if shape[1] * shape[2] > _POOL_MAX_PIXELS:
        return np.empty(shape, dtype=_F)
    pool = _group_pool
    if getattr(pool, "shape", None) != shape:
        pool.planes, pool.shape = [], shape
    while len(pool.planes) < depth:
        pool.planes.append(np.empty(shape, dtype=_F))
    return pool.planes[depth - 1]


def _accumulate(
    found, rect: Rect, dst: np.ndarray | None, *, grouped: bool = False, work=None,
    depth: int = 0,
) -> np.ndarray | None:
    """`work` is the caller's (src, scratch) pair, handed down to a group's
    children: neither outlives one node's step, so nesting can share them.
    `depth` is the group nesting level. Above 0 the planes returned are this
    thread's pooled ones, valid until the next group at the same depth."""
    if not found:
        return dst
    if dst is None:
        first, px = found[0]
        shape = (4, rect.h, rect.w)
        dst = _group_planes(shape, depth) if depth else np.empty(shape, dtype=_F)
        # In a group, an empty earlier sibling must not change the arithmetic,
        # since a later fade can expose even a tiny difference. A Normal layer
        # lerped over zeros is exactly this seed; any other mode is not.
        if not grouped or (px is not None and first.blend_mode is BlendMode.NORMAL):
            found = found[1:]
            _load(dst, px, first.opacity)
            dst[:3] *= dst[3]
        else:
            dst.fill(0.0)
    if not found:
        return dst
    rgb, cover = dst[:3], dst[3]
    if work is None:
        work = np.empty_like(dst), np.empty_like(cover)
    src, scratch = work
    rows, cols = rect.slices()

    for node, px in found:
        if isinstance(node, GroupNode):
            opacity, mode = _F(node.group.opacity), node.group.blend_mode
            child_nodes = _contributors(node.children, rows, cols)
            if mode is None:
                if not child_nodes:
                    continue
                children = _group_planes(dst.shape, depth + 1)
                np.copyto(children, dst)
                _accumulate(
                    child_nodes, rect, children, grouped=True, work=work, depth=depth + 1
                )
                children -= dst
                children *= opacity
                dst += children
                continue
            children = _accumulate(
                child_nodes, rect, None, grouped=True, work=work, depth=depth + 1
            )
            if children is None:
                continue
            cs, src_a = children[:3], children[3]
            if mode is BlendMode.NORMAL:
                # The group's colour is already premultiplied.
                children *= opacity
                np.subtract(_F(1.0), src_a, out=scratch)
                dst *= scratch
                dst += children
                continue
            cs /= np.where(src_a > 0.0, src_a, _F(1.0))
            src_a *= opacity
        else:
            _load(src, px, node.opacity)
            cs, src_a = src[:3], src[3]
            mode = node.blend_mode
        if mode is not BlendMode.NORMAL:
            # The reference's formula term for term (see `flatten_rgba`), on
            # 0..1 colour, then back to the 0..255 scale for the lerp below.
            cb = rgb / np.where(cover > 0.0, cover * _F(255.0), _F(1.0))
            cs *= _F(1.0 / 255.0)
            blended = blend_separable(mode, cb, cs)
            cs *= _F(1.0) - cover
            cs += cover * blended.astype(_F, copy=False)
            cs *= _F(255.0)
        cs -= rgb
        cs *= src_a
        rgb += cs
        np.subtract(_F(1.0), cover, out=scratch)
        scratch *= src_a
        cover += scratch
    return dst


def finalise(
    dst: np.ndarray, tie_layers: Sequence[Layer | GroupNode], rect: Rect
) -> np.ndarray:
    """Accumulator planes from `accumulate` to a (rect.h, rect.w) uint32
    ARGB32 premultiplied array, rounding as the reference does. `tie_layers`
    is the compiled stack (optionally filtered for the band), bottom first.
    Its float64 coverage is replayed at alpha ties. Overwrites `dst`."""
    rgb, cover = dst[:3], dst[3]
    scratch = np.empty_like(cover)

    # Straight colour and alpha, each rounded to uint8 as the reference does.
    empty = cover <= 0.0
    rgb /= np.where(empty, _F(1.0), cover)
    rgb[:, empty] = 0.0
    np.clip(dst, 0.0, 255.0, out=dst)
    np.clip(cover, 0.0, 1.0, out=cover)
    cover *= _F(255.0)
    np.rint(cover, out=scratch)
    # Alpha within _TIE_WINDOW of a .5 tie takes the reference's own rounding.
    cover -= scratch
    np.abs(cover, out=cover)
    tie_rows, tie_cols = np.nonzero(cover > _F(0.5 - _TIE_WINDOW))
    cover[...] = scratch
    if tie_rows.size:
        _alpha_near_ties(cover, tie_layers, rect, tie_rows, tie_cols)
    np.rint(rgb, out=rgb)
    return pack_planes(dst.astype(np.uint16))


def composite_rgba_display(
    layers: Sequence[Layer], rect: Rect, *, groups: Sequence[LayerGroup] = ()
) -> np.ndarray:
    """Composite `layers` over `rect` into a new (rect.h, rect.w) uint32
    ARGB32 premultiplied array, within 1/255 per channel of
    `pack_premultiplied(flatten_rgba(...))`: `accumulate` then `finalise`.
    A grouped tree holding a live Dodge or Burn goes to `composite_exact`
    instead and is byte-identical to it.

    The compositor calls per band with a rect already clipped to the canvas.
    """
    rows, cols = rect.slices()
    nodes = compile_stack(layers, groups) if groups else layers
    grouped = bool(groups) and any(isinstance(node, GroupNode) for node in nodes)
    if grouped and _contains_dodge_or_burn(nodes):
        return composite_exact(nodes, rect)
    found = _contributors(nodes, rows, cols)
    if not found:
        return np.zeros((rect.h, rect.w), dtype=np.uint32)
    first, px = found[0]
    if not grouped and len(found) == 1 and first.opacity == 1.0:
        return pack_premultiplied(np.ascontiguousarray(px))
    dst = _accumulate(found, rect, None, grouped=grouped)
    return finalise(dst, [node for node, _ in found], rect)
