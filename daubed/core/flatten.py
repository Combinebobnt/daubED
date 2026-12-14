"""Flattening a layer stack down to one buffer: the single definition of
what a stack of layers *means*.

Governing rule for the whole program:

    core/ owns pixel semantics. render/ owns buffers, Qt, caching and speed.

For indexed documents `render/` never re-derives what a stack of layers
means: display and save call literally the same function, so "what you see is
what gets saved" is structural. **Truecolour is the one exception, by
decision (2026-09-24).** `render/fast_rgba.py` re-implements `flatten_rgba`'s
formulas in float32 for the display, because this float64 version cost
seconds per recomposite at a few layers of 5000x5000, and the display is
allowed to differ from `pack_premultiplied(flatten_rgba(...))` by at most
1/255 per channel. Files are still written from here, exactly.

`flatten_rgba` is also the slow, obviously-correct numpy reference that
AGENTS.md requires be kept permanently for compositor cross-checks, so the
display path gets verified against the exact code path that writes files,
not against a separate reference that could drift from it.

Import discipline: numpy and the Qt-free blend, geometry, layer, layer tree and
palette modules. Never core.document, never daubed.io, never daubed.render. That
is what keeps document -> flatten -> document from becoming a cycle without
resorting to TYPE_CHECKING gymnastics, and it is asserted in the test file
rather than left to convention.

`out` is **rect-shaped, not canvas-shaped**. Declared that way now so a dirty
rect can later be composited straight into a Qt-allocated buffer with no
signature change here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np

from daubed.core.blend import blend_separable
from daubed.core.geometry import Rect, Size
from daubed.core.layer import BlendMode, Layer
from daubed.core.layer_tree import GroupNode, LayerGroup, compile_stack
from daubed.core.palette import Palette


def _resolve_rect(size: Size, rect: Rect | None) -> Rect:
    canvas = Rect.from_size(size)
    if rect is None:
        return canvas
    if rect.intersect(canvas) != rect:
        raise ValueError(f"rect {rect} is not contained in the canvas {canvas}")
    return rect


def _check_out(out: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
    if out is None:
        return np.zeros(shape, dtype=np.uint8)
    if out.shape != shape:
        raise ValueError(
            f"out must be rect-shaped {shape}, got {out.shape}: out is the "
            "region being composited, not the whole canvas"
        )
    if out.dtype != np.uint8:
        raise TypeError(f"out must be uint8, got {out.dtype}")
    return out


def _check_layer_sizes(layers: Sequence[Layer], size: Size) -> None:
    for layer in layers:
        if layer.size != size:
            raise ValueError(
                f"layer {layer.name!r} is {layer.size.w}x{layer.size.h}, "
                f"canvas is {size.w}x{size.h}"
            )


def _single_plain_layer(nodes: Sequence[Layer | GroupNode]) -> Layer | None:
    """The only visible node, if it is a layer with no arithmetic. Otherwise None.

    This short-circuit is deliberate and load-bearing, not an optimisation:
    straight-alpha compositing is not exactly idempotent through a float
    round trip, so byte-identity for a single-layer document has to be an
    explicit code path with its own test rather than something the general
    algorithm is hoped to produce.
    """
    visible = [node for node in nodes if isinstance(node, GroupNode) or node.visible]
    if len(visible) == 1 and isinstance(visible[0], Layer) and visible[0].is_plain_normal:
        return visible[0]
    return None


def opaque_mask_via_lut(indices: np.ndarray, palette: Palette) -> np.ndarray:
    """Which cells occlude what is beneath them, by per-index alpha lookup.

    The compositing authority. Correct for palettes with several transparent
    indices, and for out-of-range indices (the LUT is padded non-opaque, so a
    stray index neither occludes nor raises).

    Partial alpha counts as opaque here on purpose: "indexed documents do not
    blend" is a *stacking* rule, so only alpha == 0 lets what is beneath show
    through. The partial alpha itself is honoured once, later, when indices are
    expanded through the palette's premultiplied LUT.
    """
    return palette.opaque_lut[indices]


def opaque_mask_via_sentinel(indices: np.ndarray, transparent_index: int) -> np.ndarray:
    """The single-transparent-index fast path: one comparison, no gather.

    Only valid when the palette has exactly one index with alpha == 0. Real
    sprite sets hold files with two, and on those this would render the
    second one as an opaque black hole, which is why the caller checks the
    count rather than assuming, and why the tests cross-check both paths.
    """
    return indices != transparent_index


def flatten_indices(
    layers: Sequence[Layer],
    size: Size,
    palette: Palette,
    rect: Rect | None = None,
    out: np.ndarray | None = None,
    *,
    use_sentinel_fast_path: bool = True,
    groups: Sequence[LayerGroup] = (),
) -> np.ndarray:
    """Composite an indexed stack bottom-to-top into (rect.h, rect.w) uint8.

    Topmost non-transparent index wins. Layer opacity and blend mode are
    ignored by design: indexed documents do not blend; wanting to blend
    prompts an explicit convert-to-truecolour. Locked layers still composite:
    locked means "not editable", not "hidden". Indexed groups only affect
    visibility, so a valid indexed tree compiles to layers, never GroupNodes.

    Base for cells nothing covers: the palette's transparent index if it has
    one, else 0.

    `use_sentinel_fast_path` selects the cheaper `!= T` comparison when the
    palette has exactly one transparent index. It is a pure performance switch:
    both paths must produce identical output, and the tests assert that
    against each other rather than trusting it.
    """
    rect = _resolve_rect(size, rect)
    _check_layer_sizes(layers, size)
    if groups:
        layers = cast(Sequence[Layer], compile_stack(layers, groups))
    out = _check_out(out, (rect.h, rect.w))
    rows, cols = rect.slices()

    short_circuit = _single_plain_layer(layers)
    if short_circuit is not None:
        np.copyto(out, short_circuit.pixels[rows, cols])
        return out

    transparent = palette.transparent_index
    out[:] = transparent if transparent is not None else 0

    sentinel_ok = use_sentinel_fast_path and len(palette.transparent_indices) == 1
    for layer in layers:
        if not layer.visible:
            continue
        src = layer.pixels[rows, cols]
        if sentinel_ok:
            mask = opaque_mask_via_sentinel(src, palette.transparent_indices[0])
        else:
            mask = opaque_mask_via_lut(src, palette)
        np.copyto(out, src, where=mask)

    return out


def flatten_rgba(
    layers: Sequence[Layer],
    size: Size,
    rect: Rect | None = None,
    out: np.ndarray | None = None,
    *,
    groups: Sequence[LayerGroup] = (),
) -> np.ndarray:
    """Composite an RGBA stack bottom-to-top into (rect.h, rect.w, 4) uint8,
    **straight** (non-premultiplied) alpha.

    Deliberately the slow, obvious implementation: float64 throughout,
    premultiplied internally because "over" is linear there, converted back to
    straight at the very end. Speed is render/'s problem; this is the thing
    render/ gets checked against.

    Layer blend modes are applied per the W3C composite-and-blend formula:
    the source colour is mixed with B(Cb, Cs) in proportion to how opaque the
    backdrop is, and the result composited over as usual. Layer opacity scales
    coverage only, never the colours B sees.

    Isolated groups supply a new source blended against the parent backdrop.
    Faded Pass Through groups interpolate between the backdrop and the result
    of compositing the children on it. Neither rounds before the final output.
    Base for cells nothing covers: transparent black.
    """
    rect = _resolve_rect(size, rect)
    _check_layer_sizes(layers, size)
    out = _check_out(out, (rect.h, rect.w, 4))

    nodes = compile_stack(layers, groups) if groups else layers
    short_circuit = _single_plain_layer(nodes)
    if short_circuit is not None:
        np.copyto(out, short_circuit.pixels[rect.slices()])
        return out

    dst_rgb, dst_a = _flatten_nodes(nodes, rect)

    # Back to straight alpha. Where alpha is zero the colour is meaningless;
    # writing transparent black keeps the output deterministic rather than
    # leaving whatever the division produced.
    straight_rgb = _straight(dst_rgb, dst_a)
    straight_rgb[dst_a <= 0.0] = 0.0

    out[:, :, :3] = np.rint(np.clip(straight_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    out[:, :, 3] = np.rint(np.clip(dst_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def _straight(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    # A transparent pixel has no colour to recover. Avoid 0/0; the blend
    # term that would use this colour is multiplied by zero coverage anyway.
    return rgb / np.where(alpha > 0.0, alpha, 1.0)[:, :, None]


def _flatten_nodes(
    nodes: Sequence[Layer | GroupNode],
    rect: Rect,
    backdrop: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite into float64 premultiplied planes, leaving `backdrop` intact."""
    if backdrop is None:
        dst_rgb = np.zeros((rect.h, rect.w, 3), dtype=np.float64)
        dst_a = np.zeros((rect.h, rect.w), dtype=np.float64)
    else:
        dst_rgb, dst_a = backdrop
    rows, cols = rect.slices()

    for node in nodes:
        if isinstance(node, GroupNode):
            opacity, mode = node.group.opacity, node.group.blend_mode
            if opacity == 0.0:
                continue
            if mode is None:
                rgb, alpha = _flatten_nodes(node.children, rect, (dst_rgb, dst_a))
                dst_rgb = dst_rgb + opacity * (rgb - dst_rgb)
                dst_a = dst_a + opacity * (alpha - dst_a)
                continue
            rgb, alpha = _flatten_nodes(node.children, rect)
            cs = _straight(rgb, alpha)
            src_a = alpha * opacity
        else:
            if not node.visible or node.opacity == 0.0:
                continue
            src = node.pixels[rows, cols].astype(np.float64) / 255.0
            cs = src[:, :, :3]
            src_a = src[:, :, 3] * node.opacity
            mode = node.blend_mode

        # Normal deliberately bypasses the blend formula to preserve its
        # floating-point operation order. Opacity scales coverage, not Cs.
        if mode is BlendMode.NORMAL:
            src_rgb = cs * src_a[:, :, None]
        else:
            cb = _straight(dst_rgb, dst_a)
            blended = blend_separable(mode, cb, cs)
            mixed = (1.0 - dst_a)[:, :, None] * cs + dst_a[:, :, None] * blended
            src_rgb = mixed * src_a[:, :, None]

        inv = 1.0 - src_a
        dst_rgb = src_rgb + dst_rgb * inv[:, :, None]
        dst_a = src_a + dst_a * inv

    return dst_rgb, dst_a
