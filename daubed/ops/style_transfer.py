"""Style Transfer: rebuild the active layer out of another image's texture.

The algorithm is `core/texture_transfer.py`'s quilting; this module is the
document-shaped wrapper: which pixels may be written, what the match is scored
on, what the copy is made of, and how the result reaches history.

Not a registry `Operation`: its input is another image's pixels, taken as a
`SourceSnapshot` a dialog owns, which cannot be a stored value. So it has no
presets, cannot be recorded in a macro and is not what Repeat Last Effect
repeats. This is the headless half, so preview and Apply share one result.

**Only visible pixels inside the selection are written, and a truecolour
pixel's alpha never.** A transparent pixel's hidden colour is not scored on
either, so it cannot steer what its visible neighbours get. Visible means
alpha above 0, or on an indexed image a palette entry that is drawn at all:
a fully transparent index is never written and never copied. A partly
transparent entry is copied like any other index, so there a pixel takes the
transparency of the entry it is given, which is the one way transparency
can change.

**Indexed: indices are copied, so the source must be on the same palette.**
The quilt only ever copies style pixels, which on an indexed image means
copying indices, and an index means the same colour only under a
byte-identical palette. Any other source is refused rather than quantised.
A selection is fine here, as it is for Smart Fill: only indices that already
exist in the source are written and the palette is untouched. Colours and
Strength are truecolour only, since either would need colours in between.

**Truecolour, after the quilt:** Colours "Original" keeps each pixel's own
colour and moves it by the quilt's change in brightness, Strength mixes the
result with the original, and a feathered selection blends by coverage.

**One quilt per render, shared by preview and Apply.** A quilt cannot be
windowed (every block reads the blocks before it) and costs tens of seconds
at 512 square, so the first `render(rect)` or `ensure` runs it over the whole
layer and everything after crops or commits that one result. Apply calls
`ensure` on the render the dialog last previewed, so a finished preview is
never quilted again. A run cancelled part-way holds nothing, and the result
is assigned once under a lock: the preview worker and Apply are different
threads.

**History is a pixel diff**, as Smart Fill's: the changed pixels and their
original values, over their bounds.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

from daubed.core import texture_transfer
from daubed.core.geometry import Rect, bounding_rect_of_mask
from daubed.core.history import commands
from daubed.core.image_source import SourceSnapshot
from daubed.core.layer import layer_refusal
from daubed.core.options import ChoiceOption, IntOption
from daubed.core.palette_ops import luma_values
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.selection import pack_mask
from daubed.core.stamp import blend_through
from daubed.core.texture_transfer import (
    DEFAULT_PASSES,
    DEFAULT_PATCH_SIZE,
    DEFAULT_SEED,
    DEFAULT_STRUCTURE,
    PASSES_RANGE,
    PATCH_SIZE_RANGE,
    SEED_RANGE,
    STRUCTURE_RANGE,
    NoStylePatch,
    estimate_blocks,
    has_style_patch,
)

DESCRIPTION = "Style Transfer"

COLOURS_STYLE = "style"
COLOURS_ORIGINAL = "original"
COLOURS_CHOICES = ((COLOURS_STYLE, "Style"), (COLOURS_ORIGINAL, "Original"))

PALETTE_REASON = (
    "On an indexed image the style source must use the same palette, so that "
    "only palette indices are copied. Use a layer of this image, an image on "
    "the same palette, or Image > Convert to Truecolour first."
)
NO_PATCH_REASON = (
    "The style source has no fully visible area as large as one patch. "
    "Lower Patch size or choose another source."
)
TRUECOLOUR_ONLY_REASON = (
    "Not on an indexed image: it would need colours the palette does not have."
)
TARGET_CHANGED_REASON = "The active target changed. Reopen Style Transfer."

OPTIONS = (
    IntOption(
        name="patch_size",
        label="Patch size",
        minimum=PATCH_SIZE_RANGE[0],
        maximum=PATCH_SIZE_RANGE[1],
        default=DEFAULT_PATCH_SIZE,
        suffix=" px",
        tip=(
            "The width of the square patches copied from the style. Smaller "
            "follows the image's shapes; larger keeps more of the style's texture."
        ),
        slider=True,
    ),
    IntOption(
        name="structure",
        label="Structure",
        minimum=STRUCTURE_RANGE[0],
        maximum=STRUCTURE_RANGE[1],
        default=DEFAULT_STRUCTURE,
        suffix=" %",
        tip=(
            "How strongly patches are chosen to follow this image's light and "
            "dark. Lower lets neighbouring patches agree with each other "
            "instead, which reads more like the style and less like the image."
        ),
        slider=True,
    ),
    IntOption(
        name="passes",
        label="Passes",
        minimum=PASSES_RANGE[0],
        maximum=PASSES_RANGE[1],
        default=DEFAULT_PASSES,
        tip=(
            "How many times the image is rebuilt, each time with patches two "
            "thirds the size of the last. More passes follow finer detail and "
            "take longer."
        ),
        slider=True,
    ),
    ChoiceOption(
        name="colours",
        label="Colours",
        choices=COLOURS_CHOICES,
        default=COLOURS_STYLE,
        tip=(
            "Style copies the style's own colours. Original keeps this image's "
            "colours and takes only the style's light and dark."
        ),
    ),
    IntOption(
        name="strength",
        label="Strength",
        minimum=0,
        maximum=100,
        default=100,
        suffix=" %",
        tip="How far to move each pixel toward the result. Lower blends it with the original.",
        slider=True,
    ),
    IntOption(
        name="seed",
        label="Seed",
        minimum=SEED_RANGE[0],
        maximum=SEED_RANGE[1],
        default=DEFAULT_SEED,
        tip=(
            "Which random sample of the style to search. Has no effect on a "
            "small style, where every patch is tried."
        ),
        slider=True,
    ),
)


@dataclass(frozen=True)
class Settings:
    patch_size: int = DEFAULT_PATCH_SIZE
    structure: int = DEFAULT_STRUCTURE
    passes: int = DEFAULT_PASSES
    colours: str = COLOURS_STYLE
    strength: int = 100
    seed: int = DEFAULT_SEED


def settings_from(values: Mapping) -> Settings:
    """`values` clamped through `OPTIONS`, missing names at their defaults."""
    return Settings(**{
        option.name: option.clamp(values.get(option.name, option.default)) for option in OPTIONS
    })


def style_transfer_refusal(document) -> str:
    """Why Style Transfer cannot write to `document`'s active layer, or "".
    Says nothing about a selection: see the module docstring."""
    return layer_refusal(document.active_layer, document)


def source_refusal(document, snapshot: SourceSnapshot) -> str:
    """Why `snapshot` cannot be the style for `document`, or ""."""
    palette = document.palette
    if palette is None:
        return ""
    entries = np.asarray(palette.entries, dtype=np.uint8)
    if snapshot.palette_entries is None or not np.array_equal(snapshot.palette_entries, entries):
        return PALETTE_REASON
    return ""


def patch_refusal(snapshot: SourceSnapshot, patch_size: int) -> str:
    """Why `snapshot` offers nothing to copy at `patch_size`, or "". One
    pass over the style's alpha, so a dialog can ask on every change."""
    return "" if has_style_patch(snapshot.rgba[:, :, 3] > 0, patch_size) else NO_PATCH_REASON


def _keep_colours(original: np.ndarray, quilt: np.ndarray) -> np.ndarray:
    """`original` RGB moved by the quilt's change in luma, one amount for all
    three channels, so each pixel keeps its own colour."""
    delta = luma_values(quilt) - luma_values(original)
    return np.clip(np.floor(original + delta[..., None] + 0.5), 0, 255).astype(np.uint8)


def _mix(original: np.ndarray, result: np.ndarray, strength: int) -> np.ndarray:
    """`original` moved `strength` percent of the way to `result`, half up."""
    mixed = original.astype(np.int32) * (100 - strength) + result.astype(np.int32) * strength
    return ((mixed + 50) // 100).astype(np.uint8)


class StyleTransferRender:
    """`render(rect)` for a `WindowPreview`, and the result Apply commits.

    Built for one document state, snapshot and `Settings`; a change to any
    of them is a new render. Nothing is computed until `ensure` or the first
    call."""

    def __init__(self, document, snapshot: SourceSnapshot, settings: Settings) -> None:
        self.document = document
        self.layer = document.active_layer
        self.snapshot = snapshot
        self.settings = settings
        self._pixels = self.layer.pixels
        self._palette = document.palette
        self._selection = document.selection
        self._lock = threading.Lock()
        self._done = False
        self._result = None

    @property
    def finished(self) -> bool:
        with self._lock:
            return self._done

    def ensure(self, progress: Progress = NULL_PROGRESS):
        """The whole layer's final pixels, or None when nothing changes.
        Computed once; a `Cancelled` raised part-way leaves nothing held."""
        with self._lock:
            if self._done:
                return self._result
        result = self._compute(progress)
        with self._lock:
            if not self._done:
                self._result, self._done = result, True
            return self._result

    def __call__(self, rect: Rect) -> np.ndarray:
        result = self.ensure(NULL_PROGRESS)
        source = self._pixels if result is None else result
        return source[rect.slices()].copy()

    def _writable(self) -> tuple[np.ndarray, np.ndarray | None]:
        """The pixels a quilt may write, and the selection's coverage if feathered."""
        pixels, palette = self._pixels, self._palette
        visible = palette.opaque_lut[pixels] if palette is not None else pixels[:, :, 3] > 0
        selection = self._selection
        if selection is None:
            return visible, None
        rect = self.document.rect
        if selection.coverage is not None:
            coverage = selection.filled_coverage_window(rect)
            return visible & (coverage > 0), coverage
        return visible & selection.to_mask(self.document.size), None

    def _compute(self, progress: Progress):
        settings, snapshot = self.settings, self.snapshot
        pixels, palette = self._pixels, self._palette
        indexed = palette is not None
        if not indexed and settings.strength == 0:
            return None
        writable, coverage = self._writable()
        if not writable.any():
            return None
        style_rgb = snapshot.rgba[:, :, :3]
        try:
            quilt = texture_transfer.transfer(
                palette.lut_straight[pixels][:, :, :3] if indexed else pixels[:, :, :3],
                writable,
                snapshot.indices[:, :, None] if indexed else style_rgb,
                style_rgb,
                snapshot.rgba[:, :, 3] > 0,
                patch_size=settings.patch_size,
                structure=settings.structure,
                passes=settings.passes,
                seed=settings.seed,
                progress=progress,
            )
        except NoStylePatch:
            # Answered as "unchanged": the dialog refuses this before OK.
            return None
        result = pixels.copy()
        if indexed:
            result[writable] = quilt[:, :, 0][writable]
            return result
        original = pixels[:, :, :3][writable]
        rgb = quilt[writable]
        if settings.colours == COLOURS_ORIGINAL:
            rgb = _keep_colours(original, rgb)
        if settings.strength < 100:
            rgb = _mix(original, rgb, settings.strength)
        result[:, :, :3][writable] = rgb
        return result if coverage is None else blend_through(pixels, result, coverage)


def style_transfer_render(
    document, snapshot: SourceSnapshot, settings: Settings
) -> StyleTransferRender:
    """The render for `document`'s active layer as it is now. Raises
    `ValueError` if `snapshot` cannot be its style."""
    if reason := source_refusal(document, snapshot):
        raise ValueError(reason)
    return StyleTransferRender(document, snapshot, settings)


def apply_style_transfer(
    document,
    render: StyleTransferRender,
    *,
    progress: Progress = NULL_PROGRESS,
    before_write: Callable[[], None] | None = None,
) -> bool:
    """Record `render`'s result on `document`. Returns whether anything changed.

    `before_write` runs after the quilt and before anything is written, so a
    cancel or a refusal raised there leaves the document untouched. Raises
    `ValueError` if the document refuses or is no longer what `render` was
    built for.
    """
    if reason := style_transfer_refusal(document):
        raise ValueError(reason)
    layer = document.active_layer
    if render.document is not document or render.layer is not layer:
        raise ValueError(TARGET_CHANGED_REASON)
    if reason := source_refusal(document, render.snapshot):
        raise ValueError(reason)
    result = render.ensure(progress)
    if before_write is not None:
        before_write()
    if result is None:
        return False
    changed = result != layer.pixels
    if changed.ndim == 3:
        changed = changed.any(axis=2)
    if not changed.any():
        return False
    bounds = bounding_rect_of_mask(changed)
    sub = changed[bounds.slices()]
    target = layer.pixels[bounds.slices()]
    original = target[sub].copy()
    target[sub] = result[bounds.slices()][sub]
    # touch() before recording, which does not touch: the compositor's
    # ordering rule (touch, then let the window invalidate).
    layer.touch()
    packed = None if sub.all() else pack_mask(sub)
    commands.record_pixel_diff(
        document, bounds, packed, original, document.active_index, description=DESCRIPTION,
    )
    return True


__all__ = [
    "COLOURS_CHOICES",
    "COLOURS_ORIGINAL",
    "COLOURS_STYLE",
    "DESCRIPTION",
    "NO_PATCH_REASON",
    "OPTIONS",
    "PALETTE_REASON",
    "TARGET_CHANGED_REASON",
    "TRUECOLOUR_ONLY_REASON",
    "Settings",
    "StyleTransferRender",
    "apply_style_transfer",
    "estimate_blocks",
    "patch_refusal",
    "settings_from",
    "source_refusal",
    "style_transfer_refusal",
    "style_transfer_render",
]
