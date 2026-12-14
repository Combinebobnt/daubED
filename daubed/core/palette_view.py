"""Display-time palette views: an index-to-index table applied when drawing.

A Doom COLORMAP row is literally `uint8[256]`, and a palette cycle is a
permutation of a run of indices, so both are one shape: a **remap**, a
256-entry table sending each index to the index whose colour it shows as.
Remaps compose (`compose(cycle, light)[i] == light[cycle[i]]`), and neither
is ever an edit: the document keeps its indices, nothing is recorded, and
the compositor's buffer stays a truthful picture of the document. Only the
canvas draws through a remap.

**Colour comes from the remapped index, alpha from the original one.**
Whether a pixel is covered was already decided by the document palette when
the stack was flattened, so a remap must not change it. Doom's own COLORMAP
sends the usual transparent index, 247, to an opaque colour, so expanding through
`lut_premul[remap]` would both paint every hole and punch one wherever an
opaque index happens to land on 247.
"""

from __future__ import annotations

import numpy as np

from daubed.core.palette import LUT_SIZE, Palette

#: The remap that changes nothing.
IDENTITY = np.arange(LUT_SIZE, dtype=np.uint8)
IDENTITY.flags.writeable = False


def as_remap(remap) -> np.ndarray:
    """`remap` as a read-only `uint8[256]` copy. Raises on any other shape,
    since a short table would leave indices with no colour at all."""
    table = np.array(remap, dtype=np.uint8, copy=True)
    if table.shape != (LUT_SIZE,):
        raise ValueError(f"a remap is {LUT_SIZE} indices, got shape {table.shape}")
    table.flags.writeable = False
    return table


def compose(*remaps) -> np.ndarray:
    """The remaps applied left to right: `compose(a, b)[i] == b[a[i]]`.
    With none, the identity."""
    result = IDENTITY
    for remap in remaps:
        result = as_remap(remap)[result]
    return as_remap(result)


def display_entries(palette: Palette, remap) -> np.ndarray:
    """`(len(palette), 4)` straight RGBA: each entry's colour taken from the
    entry `remap` sends it to, its alpha kept. A target past the palette's
    end reads as black, since the padded LUT holds zeros there."""
    table = as_remap(remap)
    n = len(palette)
    entries = np.array(palette.lut_straight[table[:n]], copy=True)
    entries[:, 3] = palette.entries[:, 3]
    return entries


def display_palette(palette: Palette, remap) -> Palette:
    """A palette whose own LUTs draw `palette` through `remap`, for a cache
    that takes a palette rather than a LUT. Its `opaque_lut` equals the
    original's, since every alpha is kept."""
    return Palette(
        entries=display_entries(palette, remap), trns_length=palette.trns_length
    )


def display_lut(palette: Palette, remap) -> np.ndarray:
    """`uint32[256]` premultiplied ARGB: what `palette.lut_premul` would be
    if every index showed the colour `remap` sends it to, keeping its own
    alpha. Equal to `palette.lut_premul` for the identity."""
    return display_palette(palette, remap).lut_premul


# ----------------------------------------------------------------------
# Computed light: a software renderer's fogged or coloured-light table
# ----------------------------------------------------------------------

#: Light rows a computed table has, as the software renderer builds them.
COMPUTED_ROWS = 32

#: Indices the renderer's nearest-colour search never lands on. Its best
#: colour search runs over 1..254, so 0 and 255 are never chosen.
NEVER_CHOSEN = frozenset({0, 255})

_computed_cache: dict[tuple, np.ndarray] = {}
_COMPUTED_CACHE_SIZE = 8


# Reproduces the white-light case of `FDynamicColormap::BuildLights` in
# UZDoom's `src/rendering/swrenderer/r_swcolormaps.cpp`, GPL-3.0-or-later
# (code written prior to 2026 also BSD-3-Clause), whose header carries:
#
# Copyright 1998-2016 Marisa Heit
# Copyright 2017-2025 GZDoom Maintainers and Contributors
# Copyright 2025-2026 UZDoom Maintainers and Contributors
def computed_light_table(
    palette: Palette, fade_rgb, rows: int = COMPUTED_ROWS
) -> np.ndarray:
    """`uint8[rows, 256]`: the light table a Doom-family software renderer
    computes for a sector fading to `fade_rgb`, rather than reading one from
    a COLORMAP lump.

    Row `l` blends every palette colour towards the fade with weight
    `a = l * 8` out of 256, per channel in integers,
    `(fade * a + base * (256 - a)) >> 8`, then maps each result to its
    nearest palette index by squared RGB distance over indices 1..254, the
    first minimum winning. That is UZDoom's `FDynamicColormap::BuildLights`
    (`DoBlending` then `ColorMatcher.Pick`), transcribed. `nearest_indices`
    breaks ties the same way, since `argmin` returns the first minimum over
    candidates in ascending order.

    A 256-entry palette only: a shorter one leaves remap targets with no
    colour. Cached on the palette's contents and the fade, so a palette edit
    computes afresh.
    """
    if len(palette) != 256:
        raise ValueError(
            f"a computed light table needs a 256-colour palette, not {len(palette)}"
        )
    fade = tuple(int(c) for c in fade_rgb)
    key = (palette.entries.tobytes(), palette.trns_length, fade, rows)
    cached = _computed_cache.get(key)
    if cached is not None:
        return cached
    base = palette.entries[:, :3].astype(np.int64)
    weights = (np.arange(rows, dtype=np.int64) * 8)[:, None, None]
    blended = (np.array(fade, dtype=np.int64) * weights + base * (256 - weights)) >> 8
    table = palette.nearest_indices(
        blended, exclude=NEVER_CHOSEN, exclude_transparent=False
    )
    table = np.ascontiguousarray(table, dtype=np.uint8)
    table.flags.writeable = False
    if len(_computed_cache) >= _COMPUTED_CACHE_SIZE:
        _computed_cache.pop(next(iter(_computed_cache)))
    _computed_cache[key] = table
    return table


# ----------------------------------------------------------------------
# Palette cycle: an authoring aid for an animated flat or texture
# ----------------------------------------------------------------------


def cycle_remap(first: int, last: int, phase: int, direction: int = 1) -> np.ndarray:
    """The remap showing the run of indices `first..last` rotated by `phase`.

    With `n = last - first + 1`, index `i` in the run shows as
    `first + ((i - first) + direction * phase) mod n`, and every other index
    as itself, so `n` steps return the identity. No Doom-family engine cycles
    a palette (animated flats are separate lumps swapped in turn), so this is
    for designing such an animation as a rotation before drawing its frames.
    Transparent indices in the run need no special case: alpha comes from the
    original index.
    """
    if not 0 <= first <= last <= 255:
        raise ValueError(f"a cycle runs over 0 <= first <= last <= 255, not {first}..{last}")
    if direction not in (1, -1):
        raise ValueError(f"direction is 1 or -1, not {direction}")
    n = last - first + 1
    remap = np.arange(256, dtype=np.int64)
    remap[first : last + 1] = first + (remap[first : last + 1] - first + direction * phase) % n
    return as_remap(remap.astype(np.uint8))
