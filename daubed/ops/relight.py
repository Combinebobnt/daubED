"""Relight: the operation over `core/relight.py`.

The shading fields come from the whole layer and are worth a second or more
at 5000 x 5000, so nothing is computed when the kernel is built: the dialog's
opening check and the Effect Brush build one on the GUI thread. The first
render computes them once, under a lock, before the tiles run, so the pool
never races to build them, and every later render reuses them. Each pixel's
result depends only on its own value and absolute position, so the kernel
has radius 0 and renders at any preview step.
"""

from __future__ import annotations

import threading

from daubed.core.options import BoolOption, IntOption
from daubed.core.progress import Progress
from daubed.core.relight import prepass_steps, relit, shading_fields
from daubed.ops.base import CATEGORY_TEXTURE, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import CommitProgress, EdgeBehaviour, apply_kernel, kernel_preview, tiled

INDEXED_UNAVAILABLE_REASON = (
    "This document is indexed: relighting changes every pixel's colour "
    "continuously, inventing colours that are not in the palette. Use Image > "
    "Convert to Truecolour first."
)
_EDGE = EdgeBehaviour.CLAMP
_ANGLE_TIP = (
    "0 is the right, increasing clockwise on screen, naming where the light "
    "comes from. Drop Shadow's angle is where the shadow falls, the opposite."
)

_SCHEMA = (
    IntOption("old_angle", "Light now from", 0, 359, 225,
              "Where the image's light comes from now. " + _ANGLE_TIP, " deg", slider=True),
    IntOption("new_angle", "Move light to", 0, 359, 315,
              "Where the light should come from instead. " + _ANGLE_TIP, " deg", slider=True),
    IntOption("strength", "Strength", 0, 200, 100,
              "How strong the new shading is against the shading taken out. "
              "0 takes the old lighting out and adds none, evening it.", " %", slider=True),
    IntOption("width", "Shading width", 2, 64, 12,
              "Shading broader than this moves; detail finer than it, small "
              "bevels' highlights and shadows included, stays where it is.", " px", slider=True),
    BoolOption("wrap", "Wrap around edges", False,
               "Read across opposite edges. Tick it for a texture that already "
               "tiles; leave it off for a photo on its way to Make Seamless."),
)


class _ShiftedProgress:
    """`tiled`'s tile reports, counted after the prepass's `offset` steps."""

    def __init__(self, progress, offset: int) -> None:
        self._progress = progress
        self._offset = offset

    def report(self, done: int, total: int, note: str = "") -> None:
        self._progress.report(done + self._offset, total + self._offset, note)


class RelightOperation(Operation):
    name = "relight"
    title = "Relight..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_TEXTURE
    icon = "effect-relight"
    presets = True
    long_running = True
    pointwise_window = True
    # The first preview at 5000 x 5000 measured over a second, all in the prepass.
    preview_default = False
    status_tip = (
        "Move the broad lighting on a truecolour texture or photo to come from "
        "another side, keeping its detail. Strength 0 evens the old lighting out instead."
    )

    def options_schema(self):
        return _SCHEMA

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(False, INDEXED_UNAVAILABLE_REASON)
        return Availability(True)

    def _kernel(self, values, document, progress=None):
        """The radius-0 stepped kernel, or None when the run changes nothing."""
        if document.palette is not None:
            return None
        old, new, strength, width, wrap = (
            option.clamp(values.get(option.name, option.default)) for option in _SCHEMA
        )
        if old == new and strength == 100:
            return None
        pixels = document.layers[document.active_index].pixels
        if not (pixels[..., 3] != 0).any():
            return None
        lock = threading.Lock()
        cache = []

        def fields():
            with lock:
                if not cache:
                    cache.append(shading_fields(
                        pixels, old_angle=old, new_angle=new, strength=strength / 100,
                        width=width, wrap=wrap, progress=progress,
                    ))
            return cache[0]

        def pointwise(window, rect, step=1):
            return relit(window, rect, step, cache[0])

        shifted = None
        if progress is not None:
            shifted = _ShiftedProgress(progress, prepass_steps(pixels.shape[0]))
        inner = tiled(pointwise, radius=0, edge=_EDGE, progress=shifted)

        def kernel(window, rect, step=1):
            fields()
            return inner(window, rect) if step == 1 else inner(window, rect, step)

        return kernel

    def preview_window(self, values, document):
        if document.palette is not None:
            return None
        kernel = self._kernel(values, document)
        if kernel is None:
            pixels = document.layers[document.active_index].pixels
            return lambda rect, step=1: pixels[
                rect.y : rect.bottom : step, rect.x : rect.right : step
            ].copy()
        return kernel_preview(document, kernel, radius=0, edge=_EDGE)

    def apply(self, document, values, progress: Progress) -> bool:
        commit = CommitProgress(progress)
        kernel = self._kernel(values, document, commit)
        if kernel is None:
            return False
        return apply_kernel(document, kernel, radius=0, edge=_EDGE, description="Relight",
                            before_write=commit.before_write)


__all__ = ["RelightOperation"]
