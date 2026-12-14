"""The display flatten for grouped truecolour trees holding a Color Dodge or
Color Burn: `core.flatten.flatten_rgba`'s float64 arithmetic, operation for
operation, on planes and in place, packed straight to ARGB32 premultiplied.

**Exact, not within a step.** Its output is byte-identical to
`pack_premultiplied(flatten_rgba(...))`, and the tests assert that rather
than a tolerance. Dodge and Burn snap a backdrop within half a step of 0 or 1
to the edge (`core.blend.EDGE_SNAP`), and a group's composite lands exactly
on that edge often enough to matter: a faded group over black put a backdrop
at precisely half a step, and a float64 implementation that only reordered
the reference's operations took the other branch and showed white for black
(255 steps off, at a fade of 1/262). Repeated Dodges can also amplify a tiny
difference far from either edge. No precision fixes that, only the same
operations on the same operands in the same order, so this module mirrors
`_flatten_nodes`, `_straight` and `flatten_rgba`'s final conversion. The
float32 path in `render/fast_rgba.py` keeps every other tree.

**A mirror, so it changes when the reference does.** A change to the
reference's arithmetic must be made here too. The only liberties taken are
the ones that cannot move a bit: a commutative single operation written the
other way round (`cs * src_a` as `cs *= src_a`, `a + b` as `b += a`), a
broadcast over the outer axis of a planar array rather than the inner axis
of an interleaved one, and skipping a leaf whose alpha is zero across the
band (its `src_a` is 0, which leaves both planes unchanged). Fusing or
regrouping an expression does move bits, and the byte-exact tests catch it.

**Planar and in place, with a workspace per thread.** At 5000x5000 over
eight dense layers with the top four in a Color Dodge group, a full display
recomposite took 1.9 s through the reference per band and 0.59 s here
(`tools/group_composite_bench.py`). In a prototype, the same operations on
fresh planar arrays per layer per band cost twice what this does with each
leaf's source and the `1 - src_a` plane kept in one reused workspace per
thread. The compositor runs bands concurrently on a pool, so the workspace is
thread-local: a module-level one would be shared between bands in flight. A
group's own child planes are still allocated per group per band.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

import numpy as np

from daubed.core.blend import blend_separable
from daubed.core.geometry import Rect
from daubed.core.layer import BlendMode, Layer
from daubed.core.layer_tree import GroupNode

_workspace = threading.local()
#: Larger rects (over four compositor bands) get fresh planes, so a pool
#: thread keeps at most about 10 MB alive between calls.
_WORKSPACE_MAX_PIXELS = 1 << 18


def _buffers(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """This thread's leaf source (4, h, w) and scratch (h, w) planes, kept
    between calls, or fresh ones for a rect too large to keep."""
    if h * w > _WORKSPACE_MAX_PIXELS:
        return np.empty((4, h, w), dtype=np.float64), np.empty((h, w), dtype=np.float64)
    ws = _workspace
    if getattr(ws, "shape", None) != (h, w):
        ws.src = np.empty((4, h, w), dtype=np.float64)
        ws.scratch = np.empty((h, w), dtype=np.float64)
        ws.shape = (h, w)
    return ws.src, ws.scratch


def _over(mode, cs, src_a, rgb, alpha, scratch) -> None:
    """One source over the backdrop planes, in place. Consumes `cs`."""
    if mode is not BlendMode.NORMAL:
        cb = rgb / np.where(alpha > 0.0, alpha, 1.0)
        blended = blend_separable(mode, cb, cs)
        np.subtract(1.0, alpha, out=scratch)
        cs *= scratch
        blended *= alpha
        cs += blended
    cs *= src_a
    np.subtract(1.0, src_a, out=scratch)
    rgb *= scratch
    rgb += cs
    alpha *= scratch
    alpha += src_a


def _composite_into(
    nodes: Sequence[Layer | GroupNode], rows: slice, cols: slice,
    rgb: np.ndarray, alpha: np.ndarray,
) -> None:
    """`_flatten_nodes` over premultiplied (3, h, w) colour and (h, w) alpha
    planes, both float64 on 0..1, updated in place."""
    h, w = alpha.shape
    for node in nodes:
        if isinstance(node, GroupNode):
            opacity, mode = node.group.opacity, node.group.blend_mode
            if opacity == 0.0:
                continue
            if mode is None:
                child_rgb, child_a = rgb.copy(), alpha.copy()
                _composite_into(node.children, rows, cols, child_rgb, child_a)
                child_rgb -= rgb
                child_rgb *= opacity
                rgb += child_rgb
                child_a -= alpha
                child_a *= opacity
                alpha += child_a
                continue
            cs = np.zeros((3, h, w), dtype=np.float64)
            src_a = np.zeros((h, w), dtype=np.float64)
            _composite_into(node.children, rows, cols, cs, src_a)
            cs /= np.where(src_a > 0.0, src_a, 1.0)
            src_a *= opacity
            scratch = _buffers(h, w)[1]
        else:
            if not node.visible or node.opacity == 0.0:
                continue
            px = node.pixels[rows, cols]
            if px[:, :, 3].max() == 0:
                continue
            src, scratch = _buffers(h, w)
            src[...] = np.moveaxis(px, 2, 0)
            src /= 255.0
            cs, src_a = src[:3], src[3]
            src_a *= node.opacity
            mode = node.blend_mode
        _over(mode, cs, src_a, rgb, alpha, scratch)


def pack_planes(straight: np.ndarray) -> np.ndarray:
    """(4, h, w) straight colour then alpha, whole values 0..255 in uint16, to
    (h, w) uint32 ARGB32 premultiplied with `pack_premultiplied`'s own
    `(c * a + 127) // 255`, which peaks at 65152. Overwrites the colour planes."""
    alpha = straight[3]
    out = alpha.astype(np.uint32)
    out <<= 24
    for channel, shift in ((0, 16), (1, 8), (2, 0)):
        premul = straight[channel]
        premul *= alpha
        premul += 127
        premul //= 255
        out |= premul.astype(np.uint32) << shift
    return out


def composite_exact(nodes: Sequence[Layer | GroupNode], rect: Rect) -> np.ndarray:
    """Compiled `nodes` over `rect` to a new (rect.h, rect.w) uint32 ARGB32
    premultiplied array, byte-identical to
    `pack_premultiplied(flatten_rgba(...))` over the same tree."""
    rows, cols = rect.slices()
    planes = np.zeros((4, rect.h, rect.w), dtype=np.float64)
    rgb, alpha = planes[:3], planes[3]
    _composite_into(nodes, rows, cols, rgb, alpha)

    # `flatten_rgba`'s conversion back to straight uint8.
    rgb /= np.where(alpha > 0.0, alpha, 1.0)
    rgb[:, alpha <= 0.0] = 0.0
    np.clip(planes, 0.0, 1.0, out=planes)
    planes *= 255.0
    np.rint(planes, out=planes)
    return pack_planes(planes.astype(np.uint16))
