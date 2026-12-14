"""Mix straight RGB bytes in palette or pixel space, leaving alpha alone.

Each matrix row reads the original triple. Chunk the numeric work over
spatial axes so a strided view into RGBA never needs to be flattened into a
whole-image copy. Luminosity restoration follows the rounded, clipped mix
and pairs it with the original luma of exactly that chunk.
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np

from daubed.core.options import BoolOption, ChoiceOption, IntOption, OptionState
from daubed.core.palette_ops import luma_values
from daubed.core.progress import check_cancelled
from daubed.core.tone_curve import rescale_to_luma
from daubed.ops.base import CATEGORY_COLOUR, MENU_ADJUSTMENTS, WRITES_PALETTE_ON_INDEXED, Operation
from daubed.ops.palette_space import apply_rgb_transform, refuse_indexed_selection, unchanged

_CHANNELS = ("red", "green", "blue")
_CHANNEL_CHOICES = tuple((channel, channel.title()) for channel in _CHANNELS)
_MODES = (("mix", "Mix"), ("swap", "Swap"), ("copy", "Copy"),
          ("extract", "Extract"), ("invert", "Invert"))
# Below rescale_to_luma's limit, and small enough to keep its float scratch cache-local.
_MIX_CHUNK = 1 << 15


def _row_options(output, defaults):
    return tuple(
        IntOption(
            f"{output}_{term}", f"{output.title()} output: {term.title()}",
            -200, 200, default, suffix=" %",
            tip=("Add this percentage of 255 to the output."
                 if term == "constant" else
                 f"Add this percentage of the original {term} channel to the output."),
        )
        for term, default in zip((*_CHANNELS, "constant"), defaults)
    )


_COLOUR_ROWS = (
    _row_options("red", (100, 0, 0, 0)),
    _row_options("green", (0, 100, 0, 0)),
    _row_options("blue", (0, 0, 100, 0)),
)
_GREY_ROW = _row_options("grey", (30, 59, 11, 0))


def _chunk_slices(shape):
    samples = math.prod(shape)
    if samples <= _MIX_CHUNK:
        yield ()
        return
    for axis, length in enumerate(shape):
        samples //= length
        if samples <= _MIX_CHUNK:
            break
    step = _MIX_CHUNK // samples
    for prefix in np.ndindex(shape[:axis]):
        for start in range(0, length, step):
            yield prefix + (slice(start, start + step),)


def _mix(rgb, rows, monochrome, preserve_luminosity):
    out = np.empty(rgb.shape, dtype=np.uint8)
    for region in _chunk_slices(rgb.shape[:-1]):
        check_cancelled()
        original = rgb[region]
        # Planar scratch makes each channel's multiply and luma pass contiguous.
        red, green, blue = np.moveaxis(original, -1, 0).astype(np.int32, order="C")
        total = np.empty_like(red)
        term = np.empty_like(total)
        mixed = np.empty((len(rows), *red.shape), dtype=np.uint8)
        for index, row in enumerate(rows):
            np.multiply(red, row[0], out=total)
            np.multiply(green, row[1], out=term)
            total += term
            np.multiply(blue, row[2], out=term)
            total += term
            total += row[3] * 255 + 50
            total //= 100
            np.clip(total, 0, 255, out=total)
            mixed[index] = total
        if monochrome:
            out[region] = mixed[0, ..., None]
        else:
            candidate = np.moveaxis(mixed, 0, -1)
            if preserve_luminosity:
                candidate = rescale_to_luma(candidate, lambda _old: luma_values(original))
            out[region] = candidate
    return out


def _invert(rgb, source):
    out = rgb.copy()
    out[..., source] = 255 - rgb[..., source]
    return out


def _transform(values):
    mode = values.get("mode", "mix")
    if mode == "mix":
        monochrome = bool(values.get("monochrome", False))
        rows = (_GREY_ROW,) if monochrome else _COLOUR_ROWS
        weights = np.array(
            [
                [option.clamp(values.get(option.name, option.default)) for option in row]
                for row in rows
            ],
            dtype=np.int32,
        )
        return partial(
            _mix,
            rows=weights,
            monochrome=monochrome,
            preserve_luminosity=not monochrome and bool(values.get("preserve_luminosity", False)),
        )

    source = _CHANNELS.index(values.get("source", "red"))
    if mode == "invert":
        return partial(_invert, source=source)
    if mode == "extract":
        order = [source] * 3
    elif mode in ("swap", "copy"):
        destination = _CHANNELS.index(values.get("destination", "blue"))
        if source == destination:
            return unchanged
        order = list(range(3))
        order[destination] = source
        if mode == "swap":
            order[source] = destination
    else:
        raise ValueError(f"unknown channel mixer mode {mode!r}")
    return lambda rgb: rgb[..., order]


class ChannelMixerOperation(Operation):
    name = "channel_mixer"
    icon = "adjust-channel-mixer"
    title = "Channel Mixer..."
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    writes = WRITES_PALETTE_ON_INDEXED
    dialog = "channel_mixer"
    help_page = "09-changing-the-whole-image"
    presets = True
    status_tip = (
        "Mix, swap, copy, extract or invert RGB channels. Recolours the whole palette on an "
        "indexed image."
    )

    def options_schema(self):
        return (
            ChoiceOption("mode", "Mode", _MODES, "mix", tip=(
                "Mix with signed weights, swap two channels, copy one channel into another, "
                "extract a channel as grey in place, or invert one channel. Alpha stays unchanged."
            )),
            BoolOption("monochrome", "Monochrome", False,
                       tip="Use the Grey output for all three channels."),
            BoolOption("preserve_luminosity", "Preserve luminosity", False, tip=(
                "Rescale the mixed colour to the original brightness. A colour too "
                "bright to fit pales toward grey; rounding can still miss by a step."
            )),
            ChoiceOption("source", "Source", _CHANNEL_CHOICES, "red",
                         tip="The original channel to swap, copy, extract or invert."),
            ChoiceOption("destination", "Destination", _CHANNEL_CHOICES, "blue",
                         tip="The other channel to swap with, or the channel to write the copy "
                             "into."),
            *(option for row in _COLOUR_ROWS for option in row),
            *_GREY_ROW,
        )

    def option_state(self, name, document=None):
        if name == "preserve_luminosity" and self.option("monochrome"):
            return OptionState(False, self.option(name), "Only available in colour Mix.")
        return super().option_state(name, document)

    def availability(self, document):
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        return _transform(values)

    def apply(self, document, values) -> bool:
        if not self.can_run(document, values).enabled:
            return False
        return apply_rgb_transform(document, _transform(values), description="Channel Mixer")


__all__ = ["ChannelMixerOperation"]
