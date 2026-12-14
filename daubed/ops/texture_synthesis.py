"""Synthesise Texture: a new image of a chosen size, quilted from a sample.

The algorithm is `core/texture_synthesis.py`; this module is the document
side: what the sample is, what refuses, and the new document the result
becomes.

**The sample is read, never written.** It is the active layer's visible
pixels, narrowed by the selection when there is one (a feathered selection
counts any coverage above 0), cropped to the bounds of what is left. A
locked or hidden layer is a fine sample, so the write refusals other effects
share do not apply; a selected layer group is refused, since it has no
pixels of its own. Layer opacity and blend mode are not applied: the sample
is the layer's own pixels.

**The result is a new image**, one layer at the chosen size, never an edit
of this one: a layer cannot be larger than its canvas, and growing the
canvas to hold it would be an edit. It carries this image's palette when
indexed (only the sample's indices are copied, so the palette is untouched),
its save bit depth, resolution and colour profile, and no sprite offsets.

Not a registry `Operation`: its output is a document, not a layer edit, so
it has no presets and cannot be recorded in a macro.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from daubed.core import texture_synthesis
from daubed.core.document import Document
from daubed.core.geometry import Size, bounding_rect_of_mask
from daubed.core.layer import Layer
from daubed.core.options import ChoiceOption, IntOption
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.quilting import Candidates
from daubed.core.texture_synthesis import (
    DEFAULT_PATCH_SIZE,
    DEFAULT_SEED,
    DEFAULT_SIZE,
    DEFAULT_VARIATION,
    PATCH_SIZE_RANGE,
    SAMPLE_MAX,
    SEED_RANGE,
    SIZE_RANGE,
    VARIATION_RANGE,
    estimate_blocks,
    estimate_seconds,
    layout_refused,
)

DESCRIPTION = "Synthesise Texture"
LAYER_NAME = "Texture"

TILE_BOTH = "both"
TILE_HORIZONTAL = "horizontal"
TILE_VERTICAL = "vertical"
TILE_NONE = "none"
TILE_CHOICES = (
    (TILE_BOTH, "Both"),
    (TILE_HORIZONTAL, "Horizontal"),
    (TILE_VERTICAL, "Vertical"),
    (TILE_NONE, "None"),
)

NO_SAMPLE_REASON = "There is nothing visible to use as the sample."
SAMPLE_TOO_LARGE_REASON = (
    f"Select an area at most {SAMPLE_MAX} x {SAMPLE_MAX} as the sample."
)
NO_PATCH_REASON = (
    "The sample has no fully visible area as large as one patch. "
    "Lower Patch size or select a larger area."
)

OPTIONS = (
    IntOption(
        name="width",
        label="Width",
        minimum=SIZE_RANGE[0],
        maximum=SIZE_RANGE[1],
        default=DEFAULT_SIZE,
        suffix=" px",
        tip="The width of the new texture.",
        slider=True,
    ),
    IntOption(
        name="height",
        label="Height",
        minimum=SIZE_RANGE[0],
        maximum=SIZE_RANGE[1],
        default=DEFAULT_SIZE,
        suffix=" px",
        tip="The height of the new texture.",
        slider=True,
    ),
    IntOption(
        name="patch_size",
        label="Patch size",
        minimum=PATCH_SIZE_RANGE[0],
        maximum=PATCH_SIZE_RANGE[1],
        default=DEFAULT_PATCH_SIZE,
        suffix=" px",
        tip=(
            "The width of the square patches copied from the sample. Larger "
            "keeps bigger features whole; on a regular pattern such as bricks, "
            "a patch spanning a whole course keeps the courses lined up."
        ),
        slider=True,
    ),
    IntOption(
        name="variation",
        label="Variation",
        minimum=VARIATION_RANGE[0],
        maximum=VARIATION_RANGE[1],
        default=DEFAULT_VARIATION,
        suffix=" %",
        tip=(
            "How far from the best-matching patch a pick may stray. 0 always "
            "takes the best match, which can repeat the sample; higher mixes "
            "it up more, at some cost to how well patches join."
        ),
        slider=True,
    ),
    IntOption(
        name="seed",
        label="Seed",
        minimum=SEED_RANGE[0],
        maximum=SEED_RANGE[1],
        default=DEFAULT_SEED,
        tip="Which of the near-best patches are picked. Has no effect at Variation 0.",
        slider=True,
    ),
    ChoiceOption(
        name="tile",
        label="Tile on",
        choices=TILE_CHOICES,
        default=TILE_BOTH,
        tip=(
            "Which edges join up when the texture is repeated: the right edge "
            "continues into the left for Horizontal, the bottom into the top "
            "for Vertical."
        ),
    ),
)


@dataclass(frozen=True)
class Settings:
    width: int = DEFAULT_SIZE
    height: int = DEFAULT_SIZE
    patch_size: int = DEFAULT_PATCH_SIZE
    variation: int = DEFAULT_VARIATION
    seed: int = DEFAULT_SEED
    tile: str = TILE_BOTH

    @property
    def wrap_x(self) -> bool:
        return self.tile in (TILE_BOTH, TILE_HORIZONTAL)

    @property
    def wrap_y(self) -> bool:
        return self.tile in (TILE_BOTH, TILE_VERTICAL)


def settings_from(values: Mapping) -> Settings:
    """`values` clamped through `OPTIONS`, missing names at their defaults."""
    return Settings(**{
        option.name: option.clamp(values.get(option.name, option.default)) for option in OPTIONS
    })


@dataclass(frozen=True, eq=False)
class Sample:
    """What gets copied (`(h, w, C)` uint8: one plane of indices, or RGBA),
    its `(h, w, 3)` RGB to score on, and which pixels a patch may hold."""

    pixels: np.ndarray
    scoring: np.ndarray
    valid: np.ndarray

    @property
    def size(self) -> Size:
        return Size(self.valid.shape[1], self.valid.shape[0])


def sample_from(document) -> Sample:
    """The active layer's visible pixels inside the selection, cropped to
    their bounds. Empty arrays when nothing is left."""
    pixels = document.active_layer.pixels
    palette = document.palette
    valid = palette.opaque_lut[pixels] if palette is not None else pixels[:, :, 3] > 0
    selection = document.selection
    if selection is not None:
        if selection.coverage is not None:
            valid = valid & (selection.filled_coverage_window(document.rect) > 0)
        else:
            valid = valid & selection.to_mask(document.size)
    if not valid.any():
        empty = np.zeros((0, 0), dtype=bool)
        return Sample(np.zeros((0, 0, 1), np.uint8), np.zeros((0, 0, 3), np.uint8), empty)
    crop = bounding_rect_of_mask(valid).slices()
    picked = pixels[crop]
    if palette is not None:
        copied = picked[:, :, None].copy()
        scoring = np.ascontiguousarray(palette.lut_straight[picked][:, :, :3])
    else:
        copied = picked.copy()
        scoring = np.ascontiguousarray(picked[:, :, :3])
    return Sample(copied, scoring, valid[crop].copy())


def group_refusal(document) -> str:
    """Why the active row cannot be a sample without reading any pixels, or
    "": a selected layer group has none of its own."""
    from daubed.core.layer_tree import active_group

    if document.layer_groups and (group := active_group(document)) is not None:
        return f'"{group.name}" is a layer group. Select a layer to use as the sample.'
    return ""


def synthesis_refusal(document, sample: Sample | None = None) -> str:
    """Why `document` offers no sample, or "". Pass `sample` when it is
    already taken, to save taking it again."""
    if reason := group_refusal(document):
        return reason
    sample = sample if sample is not None else sample_from(document)
    if sample.valid.size == 0:
        return NO_SAMPLE_REASON
    if max(sample.valid.shape) > SAMPLE_MAX:
        return SAMPLE_TOO_LARGE_REASON
    return ""


def patch_refusal(sample: Sample, patch_size: int) -> str:
    """Why `sample` offers nothing to copy at `patch_size`, or ""."""
    return "" if candidate_count(sample, patch_size) else NO_PATCH_REASON


def candidate_count(sample: Sample, patch_size: int) -> int:
    """How many patches of `patch_size` lie wholly in the sample's valid pixels."""
    return Candidates(sample.valid, patch_size).count


def layout_refusal(settings: Settings) -> str:
    """Why `settings` cannot tile, or "": a tiled extent too short for its
    patch leaves some patch nothing new to place."""
    for wrap, name, extent, axis in (
        (settings.wrap_x, "Width", settings.width, "horizontally"),
        (settings.wrap_y, "Height", settings.height, "vertically"),
    ):
        if wrap and layout_refused(extent, settings.patch_size):
            return (
                f"{name} {extent} is too small to tile {axis} at Patch size "
                f"{settings.patch_size}. Raise {name}, lower Patch size, or "
                "change Tile on."
            )
    return ""


def estimate(sample: Sample, settings: Settings) -> tuple[int, float]:
    """`(work, seconds)`: blocks times candidates, and roughly how long."""
    blocks = estimate_blocks(settings.height, settings.width, settings.patch_size,
                             settings.wrap_x, settings.wrap_y)
    candidates = candidate_count(sample, settings.patch_size)
    return blocks * candidates, estimate_seconds(blocks, candidates, settings.patch_size)


def synthesise_document(
    document,
    settings: Settings,
    *,
    sample: Sample | None = None,
    progress: Progress = NULL_PROGRESS,
) -> Document:
    """The new one-layer document. Raises `ValueError` with a sentence for
    the user when `document` or `settings` refuse."""
    sample = sample if sample is not None else sample_from(document)
    for reason in (
        synthesis_refusal(document, sample),
        patch_refusal(sample, settings.patch_size),
        layout_refusal(settings),
    ):
        if reason:
            raise ValueError(reason)
    out = texture_synthesis.synthesise(
        sample.pixels,
        sample.scoring,
        sample.valid,
        settings.height,
        settings.width,
        patch_size=settings.patch_size,
        variation=settings.variation,
        seed=settings.seed,
        wrap_x=settings.wrap_x,
        wrap_y=settings.wrap_y,
        progress=progress,
    )
    indexed = document.palette is not None
    result = Document(
        size=Size(settings.width, settings.height),
        kind=document.kind,
        layers=[Layer(pixels=out[:, :, 0].copy() if indexed else out, name=LAYER_NAME)],
        palette=document.palette,
        save_bit_depth=document.save_bit_depth,
        resolution=document.resolution,
        color_profile=document.color_profile,
    )
    result.validate()
    return result


__all__ = [
    "DESCRIPTION",
    "LAYER_NAME",
    "NO_PATCH_REASON",
    "NO_SAMPLE_REASON",
    "OPTIONS",
    "SAMPLE_TOO_LARGE_REASON",
    "TILE_BOTH",
    "TILE_CHOICES",
    "TILE_HORIZONTAL",
    "TILE_NONE",
    "TILE_VERTICAL",
    "Sample",
    "Settings",
    "candidate_count",
    "estimate",
    "group_refusal",
    "layout_refusal",
    "patch_refusal",
    "sample_from",
    "settings_from",
    "synthesis_refusal",
    "synthesise_document",
]
