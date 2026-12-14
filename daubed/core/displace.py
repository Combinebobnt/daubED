"""Displacement read from a map image: its fields, and the inverse map.

A map pixel says how far the pixel under it moves. Its value is weighed by
its alpha as `(value - 128) * alpha`, an int16 numerator over `128 * 255`:
grey 128 and any fully transparent pixel are exactly "stay put", black is a
full step one way and white 127/128 of a step the other. Dividing by 127.5
instead would move mid grey a quarter pixel at a 64 px amount, enough to
flip a nearest read.

**The fields stay int16 numerators**, 2 bytes a map pixel, and one array
serves both axes when the map is read by brightness. Interpolation happens
on the taps a tile gathers, so no map-sized float plane is ever built. The
map is read over row bands. The brightness reading rounds as the histogram's
luma row does, which done in one piece costs over 40 bytes a pixel in
passing; red and green would cost a second copy of each field.

**The map is anchored to the canvas.** Stretched, its rectangle is scaled
over the canvas and reads past its edge repeat the edge; tiled, it repeats
1:1 from the top-left. Both read bilinearly, which at 1:1 returns the exact
value. A destination reads `(x - horizontal * fx, y - vertical * fy)`, so a
white map moves pixels right and down by the amount.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Size
from daubed.core.histogram import luma_levels

CHANNELS_BRIGHTNESS = "brightness"
CHANNELS_RED_GREEN = "red_green"
FIT_STRETCH = "stretch"
FIT_TILE = "tile"

#: What a field entry is divided by to give a fraction of the amount.
FIELD_SCALE = 128 * 255
#: Map pixels per luma band, bounding the float scratch at a few megabytes.
BAND_PIXELS = 1 << 16


def _numerator(values: np.ndarray, alpha: np.ndarray, out: np.ndarray) -> None:
    np.multiply(values.astype(np.int16) - 128, alpha, out=out)


def displacement_fields(rgba: np.ndarray, channels: str) -> tuple[np.ndarray, np.ndarray]:
    """The horizontal and vertical int16 fields of a straight RGBA map: the
    same array twice for Brightness, red and green apart otherwise."""
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8 or not rgba.size:
        raise ValueError("a displacement map must be a non-empty uint8 RGBA plane")
    if channels not in (CHANNELS_BRIGHTNESS, CHANNELS_RED_GREEN):
        raise ValueError(f"unknown map reading: {channels!r}")
    height, width = rgba.shape[:2]
    alpha = rgba[..., 3]
    rows = max(1, BAND_PIXELS // width)
    bands = [slice(top, top + rows) for top in range(0, height, rows)]
    if channels == CHANNELS_RED_GREEN:
        fields = np.empty((2, height, width), dtype=np.int16)
        for band in bands:
            for field, channel in zip(fields, (0, 1)):
                _numerator(rgba[band, :, channel], alpha[band], field[band])
        return fields[0], fields[1]
    field = np.empty((height, width), dtype=np.int16)
    for band in bands:
        _numerator(luma_levels(rgba[band, :, :3]), alpha[band], field[band])
    return field, field


def _taps(coord, size: int, wrap: bool):
    coord = np.asarray(coord, dtype=np.float64) - 0.5
    low = np.floor(coord)
    fraction = coord - low
    low = low.astype(np.int64)
    if wrap:
        return low % size, (low + 1) % size, fraction
    return np.clip(low, 0, size - 1), np.clip(low + 1, 0, size - 1), fraction


def sample_field(field: np.ndarray, u, v, *, wrap: bool) -> np.ndarray:
    """`field` read bilinearly at pixel-edge coordinates, as float64. `u` and
    `v` broadcast against each other; taps past the field wrap or clamp."""
    x0, x1, fx = _taps(u, field.shape[1], wrap)
    y0, y1, fy = _taps(v, field.shape[0], wrap)
    top = field[y0, x0] * (1 - fx) + field[y0, x1] * fx
    bottom = field[y1, x0] * (1 - fx) + field[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def displace_mapper(fx: np.ndarray, fy: np.ndarray, size: Size, horizontal, vertical, fit: str):
    """The inverse map for `sample_warp`, or None when nothing would move:
    both amounts zero, or no non-zero entry in any field an amount uses."""
    if fit not in (FIT_STRETCH, FIT_TILE):
        raise ValueError(f"unknown map size: {fit!r}")
    if fx.shape != fy.shape:
        raise ValueError("the two displacement fields must be one size")
    moves_x = bool(horizontal) and bool(fx.any())
    moves_y = bool(vertical) and bool(fy.any())
    if not (moves_x or moves_y):
        return None
    wrap = fit == FIT_TILE
    map_height, map_width = fx.shape
    width, height = size.w, size.h

    def mapper(x, y):
        # Multiply before dividing: a whole-pixel shift then comes out exact.
        mu, mv = (x, y) if wrap else (x * map_width / width, y * map_height / height)
        u, v, read = x, y, None
        if moves_x:
            read = sample_field(fx, mu, mv, wrap=wrap)
            u = x - horizontal * read / FIELD_SCALE
        if moves_y:
            # Read by brightness, one field serves both axes: sample it once.
            if read is None or fy is not fx:
                read = sample_field(fy, mu, mv, wrap=wrap)
            v = y - vertical * read / FIELD_SCALE
        return u, v

    return mapper


__all__ = [
    "BAND_PIXELS",
    "CHANNELS_BRIGHTNESS",
    "CHANNELS_RED_GREEN",
    "FIELD_SCALE",
    "FIT_STRETCH",
    "FIT_TILE",
    "displace_mapper",
    "displacement_fields",
    "sample_field",
]
