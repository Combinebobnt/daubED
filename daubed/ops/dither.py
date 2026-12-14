"""Dither an RGBA layer without converting its document or attaching a palette.

Threshold patterns can sample the visible grid directly. Diffusion starts at
the write rect's top left and follows the same scan for preview and commit;
starting again at every viewport edge would change the result when panning.
"""

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.history import commands
from daubed.core.options import (
    ChoiceOption,
    ColourOption,
    IntOption,
    RgbListOption,
    validate_rgb_list,
)
from daubed.core.progress import NULL_PROGRESS, ProgressSpan, check_cancelled
from daubed.core.stamp import blend_through
from daubed.ops.base import CATEGORY_STYLIZE, MENU_EFFECTS, Availability, Operation

_METHODS = (
    ("bayer2", "Bayer 2 x 2"), ("bayer4", "Bayer 4 x 4"), ("bayer8", "Bayer 8 x 8"),
    ("blue_noise", "Blue Noise"), ("floyd-steinberg", "Floyd-Steinberg"),
    ("atkinson", "Atkinson"), ("dots", "Halftone Dots"), ("lines", "Halftone Lines"),
)
_TARGETS = (
    ("rgb", "RGB Levels"), ("luma", "Luma Levels"), ("two", "Two Colours"),
    ("former", "Former Palette"), ("loaded", "Loaded Palette"),
)
_DIFFUSION = {"floyd-steinberg", "atkinson"}
# Full-resolution diffusion can take seconds and hold several RGBA-sized buffers.
_OPT_IN_DIFFUSION_PIXELS = 4_000_000
INDEXED_REASON = "Dither is only available for truecolour images."
FORMER_REASON = "This image has no usable former palette."
LOADED_REASON = "Choose a palette with at least one non-transparent colour."


def palette_colours(palette):
    """The distinct RGB entries of a palette, skipping alpha zero in file order."""
    if palette is None:
        return ()
    return tuple(dict.fromkeys((r, g, b) for r, g, b, a in palette.entries.tolist() if a))


def _write_rect(document):
    selection = document.selection
    return document.rect if selection is None else selection.bounds.intersect(document.rect)


class _RenderProgress:
    """Reserve the last part of a layer's progress for blending and snapshots."""

    def __init__(self, progress):
        self.progress = progress

    def report(self, done, total, note=""):
        self.progress.report(900 * done // max(1, total), 1000, note)


def _render(source, selection, rect, params, step=1, progress=NULL_PROGRESS):
    from daubed.core.dither import dither_rgba

    check_cancelled()
    progress.report(0, 1000)
    pixels = source[rect.slices()][::step, ::step]
    coverage = None if selection is None else selection.sampled_coverage_inside(rect, step)
    candidate = dither_rgba(
        pixels, coverage, x=rect.x, y=rect.y, step=step,
        progress=_RenderProgress(progress), **params,
    )
    if coverage is not None and coverage.dtype == np.uint8:
        # Bound scratch even when the entire selection is partly covered.
        height, width = coverage.shape
        band = max(1, 65536 // width)
        for y in range(0, height, band):
            check_cancelled()
            progress.report(900 + 99 * y // height, 1000, "Blending selection")
            rows = slice(y, y + band)
            candidate[rows] = blend_through(pixels[rows], candidate[rows], coverage[rows])
    check_cancelled()
    progress.report(999, 1000)
    return candidate


def _relative(rect, container):
    return rect.translated(-container.x, -container.y)


def _preview_render(source, selection, write, params, pointwise):
    completed = None

    def render(window, step=1):
        nonlocal completed
        check_cancelled()
        if not pointwise and step != 1:
            raise ValueError("Diffusion must be rendered before sampling.")
        original = source[window.slices()][::step, ::step]
        overlap = write.intersect(window)
        if overlap.is_empty:
            return original
        if pointwise:
            # Keep the first sample on the requested grid, not the selection edge.
            x = overlap.x + (window.x - overlap.x) % step
            y = overlap.y + (window.y - overlap.y) % step
            if x >= overlap.right or y >= overlap.bottom:
                return original
            region = Rect(x, y, overlap.right - x, overlap.bottom - y)
            pixels = _render(source, selection, region, params, step)
        else:
            if completed is None:
                result = _render(source, selection, write, params)
                check_cancelled()
                completed = result
            region = overlap
            pixels = completed[_relative(overlap, write).slices()]

        if pixels.shape == original.shape:
            return pixels
        result = original.copy()
        dx, dy = (region.x - window.x) // step, (region.y - window.y) // step
        h, w = pixels.shape[:2]
        result[dy:dy + h, dx:dx + w] = pixels
        return result

    return render


class DitherOperation(Operation):
    name = "dither"
    icon = "effect-dither"
    title = "Dither..."
    menu = MENU_EFFECTS
    category = CATEGORY_STYLIZE
    dialog = "dither"
    long_running = True
    presets = True
    help_page = "09-changing-the-whole-image"
    status_tip = "Reduce colours with a dither pattern while keeping the image truecolour."

    schema = (
        ChoiceOption(
            "method",
            "Method",
            _METHODS,
            "bayer4",
            tip="Choose an ordered screen, error diffusion, or a halftone pattern.",
        ),
        ChoiceOption(
            "target",
            "Target",
            _TARGETS,
            "rgb",
            tip="Choose what the pixels can become. Luma changes brightness while retaining hue "
                "where possible.",
        ),
        IntOption(
            "levels",
            "Levels",
            2,
            64,
            4,
            slider=True,
            tip="Number of brightness levels for luma or for each RGB channel, not a total colour "
                "limit.",
        ),
        ColourOption(
            "colour_a",
            "First colour",
            (0, 0, 0, 255),
            tip="First RGB colour. Swatch alpha is ignored.",
        ),
        ColourOption(
            "colour_b",
            "Second colour",
            (255, 255, 255, 255),
            tip="Second RGB colour. Swatch alpha is ignored.",
        ),
        RgbListOption(
            "palette",
            "Palette",
            default=(),
            tip="Load RGB colours from a palette file. Fully transparent entries are skipped.",
        ),
        IntOption(
            "strength",
            "Dither Strength",
            0,
            100,
            100,
            suffix="%",
            slider=True,
            tip="0% still quantizes to the target, but without a pattern or error propagation.",
        ),
        IntOption(
            "period",
            "Period",
            2,
            64,
            8,
            suffix=" px",
            slider=True,
            tip="Halftone repeat distance in image pixels, measured from the image origin.",
        ),
        IntOption(
            "angle",
            "Angle",
            0,
            179,
            0,
            suffix="\N{DEGREE SIGN}",
            slider=True,
            tip="Clockwise screen angle of the halftone. Lines are horizontal at 0 degrees.",
        ),
        ChoiceOption(
            "alpha",
            "Alpha",
            (("preserve", "Preserve"), ("binary", "Dither to 1 Bit")),
            "preserve",
            tip="Keep alpha or dither it separately to transparent or opaque. "
            "Feathered edges can still contain intermediate colours or alpha.",
        ),
    )

    def options_schema(self):
        return self.schema

    def availability(self, document):
        return (
            Availability(False, INDEXED_REASON)
            if document.palette is not None
            else Availability(True)
        )

    def can_open(self, document):
        return super().can_run(document, {})

    def can_run(self, document, values=None):
        values = self.options if values is None else values
        ready = super().can_run(document, values)
        if not ready.enabled:
            return ready
        target = values.get("target", "rgb")
        if target == "former" and not palette_colours(document.former_palette):
            return Availability(False, FORMER_REASON)
        if target == "loaded":
            colours = values.get("palette", ())
            reason = validate_rgb_list(colours)
            if reason is not None or not colours:
                return Availability(False, reason or LOADED_REASON)
        return ready

    def _params(self, document, values):
        fields = {
            option.name: option.clamp(values.get(option.name, option.default))
            for option in self.schema
        }
        target = fields["target"]
        if target in {"rgb", "luma"}:
            colours = ()
        else:
            if target == "two":
                colours = (fields["colour_a"][:3], fields["colour_b"][:3])
            elif target == "former":
                colours = palette_colours(document.former_palette)
            else:
                colours = fields["palette"]
            target = "palette"
        return dict(
            method=fields["method"], target=target, levels=fields["levels"], palette=colours,
            strength=fields["strength"], period=fields["period"], angle=fields["angle"],
            binary_alpha=fields["alpha"] == "binary",
        )

    def is_pointwise_window(self, values, document):
        return values.get("method", "bayer4") not in _DIFFUSION or values.get("strength", 100) == 0

    def preview_needs_opt_in(self, document, values):
        if document is None or self.is_pointwise_window(values, document):
            return False
        rect = _write_rect(document)
        return rect.w * rect.h >= _OPT_IN_DIFFUSION_PIXELS

    def preview_window(self, values, document):
        if not self.can_run(document, values).enabled:
            return None
        return _preview_render(
            document.active_layer.pixels, document.selection, _write_rect(document),
            self._params(document, values), self.is_pointwise_window(values, document),
        )

    def apply(self, document, values, progress):
        ready = self.can_run(document, values)
        if not ready.enabled:
            raise ValueError(ready.reason)
        return bool(self.apply_layer_batch(
            document, [document.active_index], values, progress, describe=lambda _: "Dither",
        ))

    def apply_layer_batch(self, document, members, values, progress, *, describe):
        """Prepare a preflighted batch without moving the active layer or history."""
        write = _write_rect(document)
        if write.is_empty or not members:
            return 0
        params = self._params(document, values)
        patches = []
        for n, index in enumerate(members):
            source = document.layers[index].pixels
            candidate = _render(
                source, document.selection, write, params,
                progress=ProgressSpan(progress, n, len(members)),
            )
            if not np.array_equal(candidate, source[write.slices()]):
                patches.append((index, write, candidate))

        total = len(members) * 1000

        def checkpoint(final):
            check_cancelled()
            progress.report(total if final else total - 1, total, "Preparing undo")

        if patches:
            description = "Dither" if len(patches) == 1 else describe(len(patches))
            commands.commit_pixel_rects(
                document, patches, description=description, checkpoint=checkpoint,
            )
        else:
            checkpoint(True)
        return len(patches)


OPERATION = DitherOperation
