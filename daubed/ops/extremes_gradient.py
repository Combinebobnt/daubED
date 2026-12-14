"""Reshade one layer along paths through its visible, selected pixels.

A preview lazily renders the same complete write region as Apply, then crops
it. Cropping before finding the extrema or flooding would make the colours
depend on where the canvas is panned. No distance fields survive the render.
"""

from __future__ import annotations

import numpy as np

from daubed.core import extremes_gradient
from daubed.core.geometry import Rect, bounding_rect_of_mask
from daubed.core.gradient_map import BLACK_TO_WHITE, evaluate_ramp
from daubed.core.history import commands
from daubed.core.options import ChoiceOption, GradientOption, IndexOption, IntOption, OptionState
from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled
from daubed.core.selection import pack_mask
from daubed.core.stamp import stipple_mask
from daubed.ops.base import CATEGORY_STYLIZE, MENU_EFFECTS, Operation
from daubed.ops.kernel import masked_candidate, write_rect_for

_INDEX_FIELDS = ("index_low", "index_high")
_INDEX_TIP = (
    "Choose an endpoint in the palette. The ramp only uses entries with the same "
    "alpha as each source pixel. If none match, that pixel keeps its index."
)
_INDEXED_OUTPUT = "Indexed images use Low index and High index instead."
_SCHEMA = (
    ChoiceOption(
        "metric",
        "Find extremes by",
        (("luma", "Luminosity"), ("alpha", "Alpha")),
        "luma",
        tip="Use the darkest and lightest pixels, or the least and most opaque.",
    ),
    IntOption(
        "ramp_rate",
        "Ramp rate",
        0,
        200,
        100,
        slider=True,
        tip="Lower confines the highlights; higher widens them. 100 is linear.",
    ),
    IntOption(
        "strength",
        "Strength",
        0,
        100,
        100,
        suffix=" %",
        slider=True,
        tip="Mix with the original colours, or use ordered coverage on indexed images.",
    ),
    IntOption(
        "tolerance",
        "Extreme tolerance",
        0,
        32,
        4,
        slider=True,
        tip="Include pixels within this many levels of either extreme. Zero uses exact matches.",
    ),
    IntOption(
        "dark_anchor",
        "Dark anchoring",
        0,
        100,
        100,
        suffix=" %",
        slider=True,
        tip="100 anchors the ramp to both extremes; 0 uses radial falloff.",
    ),
    IntOption(
        "radial_source",
        "Radial source",
        0,
        100,
        0,
        suffix=" %",
        slider=True,
        tip="At 0 the radial term follows the high end; at 100 it follows the low end.",
    ),
    ChoiceOption(
        "output",
        "Truecolour ramp",
        (("sampled", "Sampled colours"), ("gradient", "Custom gradient")),
        "sampled",
        tip="Make a ramp from the average colours at the extremes, or use your own stops.",
    ),
    GradientOption(
        "gradient",
        "Gradient",
        BLACK_TO_WHITE,
        midpoints=True,
        tip="Edit the stops and midpoint diamonds. The ramp never changes source alpha.",
    ),
    IndexOption("index_low", "Low index", 0, 255, 0, tip=_INDEX_TIP),
    IndexOption("index_high", "High index", 0, 255, 15, tip=_INDEX_TIP),
)


def _effective(values, palette):
    settings = {opt.name: opt.clamp(values.get(opt.name, opt.default)) for opt in _SCHEMA}
    if settings["dark_anchor"] == 100:
        # Even an algebraically unused float32 input can move a hard stop by a rounding step.
        settings["radial_source"] = 0
    if palette is not None:
        for name in _INDEX_FIELDS:
            settings[name] = min(settings[name], len(palette) - 1)
        settings["metric"] = "luma"
        settings["output"] = "sampled"
    return settings


def _index_ramps(palette, low, high):
    step = 1 if high >= low else -1
    by_alpha = {}
    for index in range(low, high + step, step):
        if alpha := int(palette.lut_straight[index, 3]):
            by_alpha.setdefault(alpha, []).append(index)
    return {alpha: np.array(indices, dtype=np.uint8) for alpha, indices in by_alpha.items()}


def _bands(rect):
    rows = max(1, 65536 // rect.w)
    for start in range(0, rect.h, rows):
        yield slice(start, min(rect.h, start + rows))


def _render(pixels, rect, selection, palette, settings, progress):
    check_cancelled()
    strength = settings["strength"]
    if rect.is_empty or not strength:
        return None
    ramps = None if palette is None else _index_ramps(
        palette, settings["index_low"], settings["index_high"],
    )
    if ramps == {}:
        return None

    source = pixels[rect.slices()]
    analysis = extremes_gradient.analyze(
        source, None if selection is None else selection.sampled_coverage_inside(rect, 1),
        settings["metric"], settings["tolerance"],
        palette_rgba=None if palette is None else palette.lut_straight,
        report=(None if progress is NULL_PROGRESS else
                lambda fraction, note: progress.report(int(750 * fraction), 1000, note)),
    )
    if analysis is None:
        return None

    result = np.empty_like(source)
    custom = settings["output"] == "gradient"
    precise = custom or palette is not None
    linear = precise and settings["ramp_rate"] == 100
    anchor, radial = settings["dark_anchor"], settings["radial_source"]
    for band in _bands(rect):
        check_cancelled()
        progress.report(750 + 225 * band.start // rect.h, 1000, "Shading ramp")
        if linear:
            reached = (analysis.dist_low[band] >= 0) | (analysis.dist_high[band] >= 0)
        else:
            u = analysis.scalar_rows(band.start, band.stop, settings["ramp_rate"],
                                     anchor, radial, precise=precise)
            reached = u >= 0
        before = source[band]
        candidate = result[band]
        candidate[...] = before
        band_rect = Rect(rect.x, rect.y + band.start, rect.w, len(before))
        if not reached.any():
            continue
        if palette is None:
            if custom:
                samples = (analysis.linear_samples(band, reached, anchor, radial, 255) if linear
                           else 255.0 * u[reached])
                rgb = evaluate_ramp(settings["gradient"], samples)[:, :3]
            else:
                rgb = analysis.sampled_rgb(u[reached])
            if strength < 100:
                original = before[:, :, :3][reached].astype(np.float32)
                rgb = np.rint(original + (rgb - original) * np.float32(strength / 100))
            candidate[:, :, :3][reached] = rgb
        else:
            if strength < 100:
                reached &= stipple_mask(np.broadcast_to(strength / 100, reached.shape),
                                        band_rect.x, band_rect.y)
            alphas = palette.lut_straight[before, 3]
            for alpha in np.unique(alphas[reached]):
                ramp = ramps.get(alpha)
                if ramp is None:
                    continue
                use = reached & (alphas == alpha)
                if linear:
                    rank = analysis.linear_samples(band, use, anchor, radial, len(ramp), ranks=True)
                else:
                    rank = np.minimum((u[use] * len(ramp)).astype(np.intp), len(ramp) - 1)
                candidate[use] = ramp[rank]
        # The graph already clips hard selections; feather coverage blends once.
        if selection is not None and selection.coverage is not None:
            candidate[...] = masked_candidate(before, candidate, selection, band_rect)
    check_cancelled()
    return result


class ExtremesGradientOperation(Operation):
    name = "extremes_gradient"
    title = "Extremes Gradient..."
    menu = MENU_EFFECTS
    category = CATEGORY_STYLIZE
    icon = "effect-extremes-gradient"
    help_page = "09-changing-the-whole-image"
    status_tip = "Shade between extremes along the shape of the layer or selection."
    presets = True
    preview_default = False
    long_running = True
    dialog_sections = (
        ("Falloff", ("radial_source",)),
        ("Output", ("output", *_INDEX_FIELDS)),
        ("Gradient", ("gradient",)),
    )
    palette_bounded_indices = _INDEX_FIELDS

    def options_schema(self):
        return _SCHEMA

    def option_state(self, name, document=None):
        palette = None if document is None else document.palette
        settings = _effective(self.options, palette)
        value = settings[name]
        if palette is not None:
            if name == "metric":
                return OptionState(False, value, "Indexed images find extremes by luminosity.")
            if name in ("output", "gradient"):
                return OptionState(False, value, _INDEXED_OUTPUT)
        elif document is not None and name in _INDEX_FIELDS:
            return OptionState(False, value, "Ramp indices are only used on indexed images.")
        if name == "radial_source" and settings["dark_anchor"] == 100:
            return OptionState(False, value, "Radial source has no effect at 100% Dark anchoring.")
        if name == "gradient" and settings["output"] != "gradient":
            return OptionState(False, value, "Choose Custom gradient to edit the stops.")
        return OptionState(True, value)

    def dialog_section_reason(self, title, values, document):
        if title == "Gradient":
            return self.option_state_at("gradient", values, document).reason
        return ""

    def preview_window(self, values, document):
        pixels = document.active_layer.pixels
        selection, palette = document.selection, document.palette
        write = write_rect_for(document.rect, selection)
        settings = _effective(values, palette)
        result = None
        complete = False

        def render(rect):
            nonlocal result, complete
            overlap = rect.intersect(write)
            if not overlap.is_empty and not complete:
                result = _render(pixels, write, selection, palette, settings, NULL_PROGRESS)
                complete = True
            if result is None or overlap.is_empty:
                return pixels[rect.slices()].copy()
            shaded = result[overlap.translated(-write.x, -write.y).slices()]
            if overlap == rect:
                # Preview consumers read this view, never mutate it.
                return shaded
            cropped = pixels[rect.slices()].copy()
            cropped[overlap.translated(-rect.x, -rect.y).slices()] = shaded
            return cropped

        return render

    def apply(self, document, values, progress: Progress) -> bool:
        index = document.active_index
        layer = document.layers[index]
        selection, palette = document.selection, document.palette
        rect = write_rect_for(document.rect, selection)
        result = _render(
            layer.pixels, rect, selection, palette, _effective(values, palette), progress
        )
        if result is None:
            return False

        original = layer.pixels[rect.slices()]
        changed = np.empty(original.shape[:2], dtype=bool)
        for band in _bands(rect):
            check_cancelled()
            different = result[band] != original[band]
            changed[band] = different.any(axis=2) if different.ndim == 3 else different
        local = bounding_rect_of_mask(changed)
        if local.is_empty:
            return False
        bounds = local.translated(rect.x, rect.y)
        changed = changed[local.slices()]
        target = layer.pixels[bounds.slices()]
        count = np.count_nonzero(changed)
        packed = None if count == changed.size else pack_mask(changed)
        stored = np.empty((count, *target.shape[2:]), dtype=target.dtype)
        # A whole-image boolean gather can allocate two integer coordinates per changed pixel.
        offset = 0
        for band in _bands(bounds):
            check_cancelled()
            progress.report(975 + 24 * band.start // bounds.h, 1000, "Collecting undo pixels")
            part = (target[band].reshape((-1, *target.shape[2:])) if packed is None
                    else target[band][changed[band]])
            stored[offset:offset + len(part)] = part
            offset += len(part)
        progress.report(1000, 1000, "Preparing edit")
        check_cancelled()
        target[...] = result[local.slices()]
        layer.touch()
        commands.record_pixel_diff(
            document, bounds, packed, stored, index, description="Extremes Gradient"
        )
        return True
