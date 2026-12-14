"""Make a still image's greyscale brightmap from the pixels it would save.

A brightmap is a separate image: black leaves a pixel lit normally, and grey
through white adds increasing brightness. The source's alpha scales that
brightness, not the brightmap's opacity. Indexed images keep their literal
indices until the final lookup, so entries that share RGB can light differently.
"""

from __future__ import annotations

import colorsys
import re
from collections.abc import Iterable
from dataclasses import dataclass
from operator import index
from typing import Literal

import numpy as np

from daubed.core.document import Document, SourceInfo, save_flatten
from daubed.core.frames import is_animation
from daubed.core.geometry import align_to_grid
from daubed.core.histogram import luma_levels
from daubed.core.layer import Layer, PixelKind
from daubed.core.options import IntOption
from daubed.core.palette import LUT_SIZE, Palette
from daubed.core.selection import Selection

OPTIONS = (
    IntOption(
        "cutoff", "Cutoff", 0, 255, 200,
        tip="Pixels at or above this brightness get the full White Level.", slider=True,
    ),
    IntOption(
        "softness", "Softness", 0, 128, 0,
        tip="How far below Cutoff the ramp from black starts.", slider=True,
    ),
    IntOption(
        "level", "White Level", 1, 255, 255,
        tip="The brightest value the brightmap may reach.", slider=True,
    ),
)
_CUTOFF, _SOFTNESS, _LEVEL = OPTIONS


@dataclass(frozen=True)
class BrightmapAnswer:
    mode: Literal["indices", "brightness", "selection"] = "brightness"
    indices: tuple[int, ...] = ()
    cutoff: int = _CUTOFF.default
    softness: int = _SOFTNESS.default
    level: int = _LEVEL.default


def refusal(document: Document | None, answer: BrightmapAnswer) -> str:
    """Return the reason this answer cannot run, or an empty string."""
    if document is None:
        return "Open an image to make a brightmap."
    if is_animation(document):
        return "Make Brightmap works on a still image"
    if answer.mode == "indices":
        if document.kind is not PixelKind.INDEX8 or document.palette is None:
            return "Palette indices require an indexed image."
        if not answer.indices:
            return "Choose at least one palette index."
        if not any(0 <= i < len(document.palette) for i in answer.indices):
            return "None of the chosen indices are in this palette."
    elif answer.mode == "selection":
        if document.selection is None or document.selection.bounds.is_empty:
            return "Make a selection first."
    elif answer.mode != "brightness":
        return "Choose a brightmap mode."
    return ""


def _scaled_levels(
    alpha: np.ndarray, level: int, weight: np.ndarray | int = 1, maximum: int = 1
) -> np.ndarray:
    """Apply alpha and any coverage/ramp weight, rounding the final byte half up."""
    numerator = np.multiply(alpha, weight, dtype=np.uint16 if maximum == 1 else np.uint32)
    denominator = 255 * maximum
    numerator *= level
    numerator += denominator // 2
    numerator //= denominator
    return numerator.astype(np.uint8)


def _brightness_levels(rgba: np.ndarray, answer: BrightmapAnswer, level: int) -> np.ndarray:
    luma = luma_levels(rgba[..., :3])
    alpha = rgba[..., 3]
    cutoff = _CUTOFF.clamp(answer.cutoff)
    softness = _SOFTNESS.clamp(answer.softness)
    if not softness:
        return _scaled_levels(alpha, level, luma >= cutoff)
    luma -= cutoff - softness
    np.clip(luma, 0, softness, out=luma)
    return _scaled_levels(alpha, level, luma.astype(np.uint8), softness)


def _selection_levels(
    document: Document, selection: Selection, flat: np.ndarray | None, step: int, level: int
) -> np.ndarray:
    image_rect = document.rect
    shape = ((image_rect.h + step - 1) // step, (image_rect.w + step - 1) // step)
    out = np.zeros(shape, dtype=np.uint8)
    overlap = align_to_grid(image_rect.intersect(selection.bounds), image_rect, step)
    if overlap.is_empty:
        return out
    # Align before cropping so a nonzero selection origin cannot shift the samples.
    pixels = save_flatten(document, overlap) if flat is None else flat[overlap.slices()]
    sampled = pixels[::step, ::step]
    palette = document.palette
    alpha = palette.lut_straight[sampled, 3] if palette is not None else sampled[..., 3]
    coverage = selection.sampled_coverage_inside(overlap, step)
    if coverage is None:
        levels = _scaled_levels(alpha, level)
    else:
        levels = _scaled_levels(alpha, level, coverage, 1 if coverage.dtype == bool else 255)
    y, x = overlap.y // step, overlap.x // step
    out[y : y + levels.shape[0], x : x + levels.shape[1]] = levels
    return out


def brightmap_levels(
    document: Document, answer: BrightmapAnswer, flat: np.ndarray | None = None, *, step: int = 1
) -> np.ndarray:
    """Return a uint8 grey plane, or raise ValueError with the refusal reason.

    Pass the full, unsampled ``save_flatten(document)`` as ``flat`` to reuse it
    across previews. A positive ``step`` returns exactly the pixels at
    ``[::step, ::step]`` of the full answer, without computing intervening levels.
    """
    reason = refusal(document, answer)
    if reason:
        raise ValueError(reason)
    step = index(step)
    if step < 1:
        raise ValueError("Brightmap sampling requires a positive step.")
    level = _LEVEL.clamp(answer.level)
    if answer.mode == "selection":
        assert document.selection is not None
        return _selection_levels(document, document.selection, flat, step, level)

    pixels = (save_flatten(document) if flat is None else flat)[::step, ::step]
    palette = document.palette
    if palette is None:
        return _brightness_levels(pixels, answer, level)

    lut = np.zeros(LUT_SIZE, dtype=np.uint8)
    if answer.mode == "indices":
        selected = np.zeros(len(palette), dtype=bool)
        selected[[i for i in answer.indices if 0 <= i < len(palette)]] = True
        lut[: len(palette)] = _scaled_levels(palette.alphas, level, selected)
    else:
        lut[: len(palette)] = _brightness_levels(palette.entries, answer, level)
    return lut[pixels]


def brightmap_document(document: Document, answer: BrightmapAnswer) -> Document:
    """Build a new opaque image whose grey pixels save as an 8-bit grey PNG."""
    levels = brightmap_levels(document, answer)
    pixels = np.empty((*levels.shape, 4), dtype=np.uint8)
    pixels[..., :3] = levels[..., None]
    pixels[..., 3] = 255
    return Document(
        size=document.size,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Brightmap")],
        source=SourceInfo(color_type=0, bit_depth=8),
    )


def hot_indices(palette: Palette) -> tuple[int, ...]:
    """A starting set of bright, saturated reds, oranges and yellows."""
    hot = []
    for i, entry in enumerate(palette.entries):
        rgb = (int(channel) for channel in entry[:3])
        hue, saturation, value = colorsys.rgb_to_hsv(*rgb)
        # HSV arithmetic can put an exact byte-colour boundary a few ulps past it.
        degrees = round(hue * 360, 10)
        if (degrees <= 65 or degrees >= 345) and saturation >= 0.6 and value >= 0.85 * 255:
            hot.append(i)
    return tuple(hot)


def parse_index_ranges(text: str) -> tuple[int, ...]:
    """Parse comma- or space-separated runs, preserving all absolute byte indices.

    A saved answer can be used across several palettes. An index missing from
    this particular palette is ignored at lookup time, not deleted from the answer.
    """
    text = text.strip()
    if not text:
        return ()
    indices: set[int] = set()
    text = re.sub(r"(?<=[0-9])\s*-\s*(?=-?[0-9])", "-", text)
    for token in re.split(r"\s*,\s*|\s+", text):
        match = re.fullmatch(r"(-?[0-9]+)(?:-(-?[0-9]+))?", token)
        if match is None:
            raise ValueError("Enter palette indices or ranges such as 161, 173-178.")
        first = int(match[1])
        last = int(match[2]) if match[2] is not None else first
        if not (0 <= first < LUT_SIZE and 0 <= last < LUT_SIZE):
            raise ValueError(f"Palette indices must be between 0 and {LUT_SIZE - 1}.")
        if first > last:
            raise ValueError(f"Range {token} is reversed. Put the lower index first.")
        indices.update(range(first, last + 1))
    return tuple(sorted(indices))


def format_index_ranges(indices: Iterable[int]) -> str:
    """Write sorted, deduplicated indices with adjacent entries collapsed."""
    runs: list[tuple[int, int]] = []
    for i in sorted(set(map(index, indices))):
        if runs and i == runs[-1][1] + 1:
            runs[-1] = runs[-1][0], i
        else:
            runs.append((i, i))
    return ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in runs)
