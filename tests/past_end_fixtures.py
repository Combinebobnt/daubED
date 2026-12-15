"""Indexed documents holding a pixel index at or past the end of a short
palette, and the checks the codecs with a colour table share over them. Not a
test module itself.

Paint tools cannot make such a pixel; it only arrives from a malformed file.
It displays as transparent (the LUTs are padded to 256), and a format with a
colour table writes a table long enough to cover it, padded with opaque black.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from tools.corpus_roundtrip import template_pattern

SIZE = Size(6, 4)


def make_palette(n: int, transparent: int | None = 5) -> Palette:
    """`n` distinct opaque entries, with alpha 0 at `transparent` (not 0, so a
    `np.zeros` fixture cannot pass by accident)."""
    entries = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        entries[i] = (i * 11 % 256, (255 - i * 9) % 256, i * 5 % 256, 255)
    if transparent is not None:
        entries[transparent, 3] = 0
    return Palette(entries=entries, trns_length=n if transparent is not None else None)


def past_end_pixels(n: int, past: int, size: Size = SIZE) -> np.ndarray:
    """Indices cycling over the palette, with `past` at two places."""
    pixels = (np.arange(size.w * size.h) % n).astype(np.uint8).reshape(size.h, size.w)
    pixels[0, 0] = past
    pixels[size.h // 2, size.w // 2] = past
    return pixels


def past_end_doc(
    n: int,
    past: int,
    *,
    bit_depth: int = 8,
    transparent: int | None = 5,
    size: Size = SIZE,
    armed: bool = False,
) -> Document:
    """An indexed document over an `n`-entry palette holding index `past`.
    `armed` puts it through the conversion opening it as truecolour runs, with
    save-back on, so the writeback path is the one that saves it."""
    doc = Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=past_end_pixels(n, past, size), name="Background")],
        palette=make_palette(n, transparent),
        save_bit_depth=bit_depth,
    )
    if armed:
        commands.convert_to_rgba(doc, restore_on_save=True)
        assert doc.kind is PixelKind.RGBA8 and doc.restore_indexed_on_save
    return doc


def check_covering_table(
    reload: Callable[[Document], Document], warning: str, bit_depth: int, n: int, past: int,
    armed: bool,
) -> None:
    """Saved and reloaded, the table is the original's RGB followed by opaque
    black up to `past`, the indices are exact, and the reader's short-table
    `warning` is absent."""
    doc = past_end_doc(n, past, bit_depth=bit_depth, armed=armed)
    original = make_palette(n)
    pixels = past_end_pixels(n, past)

    reloaded = reload(doc)

    pattern = template_pattern(warning)
    assert not [w for w in reloaded.warnings if pattern.fullmatch(w)]
    entries = reloaded.palette.entries
    assert len(entries) == past + 1
    assert np.array_equal(entries[:n, :3], original.entries[:, :3])
    assert np.array_equal(entries[n:], np.tile([0, 0, 0, 255], (past + 1 - n, 1)))
    assert np.array_equal(reloaded.layers[0].pixels, pixels)


#: (bit depth, palette length, past-end index): an 8-bit table short of its
#: index, and a 4-bit one a single entry short of its depth's 16.
COVERING_CASES = [(8, 40, 45), (4, 15, 15)]
