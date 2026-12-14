"""Document <- Build Engine tile file bridge. One direction only: a tile file
is read and never written, the same shape as `spr_doc.py`, so there is
deliberately no `save`, `losses` or `refusal`.

**One tile per open.** An `.art` file holds a few hundred unrelated tiles of
differing sizes (walls, sprites, font glyphs, HUD pieces), so layering them on
one canvas would composite them into noise, and hiding all but one is not an
option because a hidden layer is a skipped frame in this program. `tile=`
names which one by its global number, the one Mapster32 and a game's `.con`
or `.def` files use. The window asks for it (`LOAD_OPTIONS`) whenever the
file has more than one tile with pixels; an open that does not ask (the
command line, a script) gets the first, with one warning saying so.

**`offsets` is the face-sprite anchor**, measured right and down from the
tile's top-left, which is what a Doom picture's offsets mean too. The engine
centres a sprite on its anchor horizontally (the left half rounded down for
an odd width) and stands it on the anchor's row, then shifts the picture left
by the tile's x offset and up by its y offset, so the anchor sits at
`(width >> 1) + xoff, height + yoff`. Carried for every tile, wall textures
included: nothing here can tell the two apart, and walls ignore it.

**The palette is MIPTEX's seam.** The file holds no palette, so a load lands
on a placeholder grey ramp and `NEEDS_PALETTE_ATTACH` has the window offer
one straight afterward, starting beside the `.art` file, where the game's
`PALETTE.DAT` usually is. Entry 255 is see-through, the engine's convention
for masked walls and sprites, and an attach keeps that alpha.

**At most one warning per load, and none for an ordinary open.** The
animation, the high `picanm` bits and every other tile are always dropped,
and the picker shows them before the choice; the help page says so instead,
since a warning on every load would hide the placeholder-ramp hint.
"""

from __future__ import annotations

import os
from pathlib import Path

from daubed.core.document import Document
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.io.art_codec import ArtError, ArtTile, decode_art, tile_pixels
from daubed.io.spr_doc import placeholder_palette

EXTENSION = ".art"
FORMAT_NAME = "Build Engine tile file"
WRITABLE = False
CANNOT_WRITE = (
    "daubED reads Build Engine tile files but does not write them. Choose "
    "another format."
)

#: Same seam as `miptex_doc.NEEDS_PALETTE_ATTACH`.
NEEDS_PALETTE_ATTACH = True

#: The window asks which tile; see `MainWindow._load_options_for`.
LOAD_OPTIONS: tuple[str, ...] = ("tile",)

FIRST_OF = (
    "Opened tile {number}, the first of {count} tiles in this file; File > Open "
    "asks which one."
)
NO_PIXELS = "this tile file contains no tiles with pixels"


def layer_name(stem: str, tile: ArtTile) -> str:
    return f"{stem} tile {tile.number}"


def anchor(tile: ArtTile) -> Point:
    """The face-sprite anchor, right and down from the tile's top-left."""
    return Point((tile.width >> 1) + tile.xoff, tile.height + tile.yoff)


def document_from_tile(
    data: bytes, tile: ArtTile, stem: str, warnings: list[str]
) -> Document:
    doc = Document(
        size=Size(tile.width, tile.height),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=tile_pixels(data, tile), name=layer_name(stem, tile))],
        palette=placeholder_palette(),
        save_bit_depth=8,
        active_index=0,
        source=None,
        offsets=anchor(tile),
        warnings=warnings,
    )
    doc.validate()
    return doc


def load(path: str | os.PathLike, *, tile: int | None = None) -> Document:
    """Read one tile of a Build Engine tile file into an editable Document:
    the tile numbered `tile`, or the first with pixels when None."""
    path = Path(path)
    data = path.read_bytes()
    art = decode_art(data)
    nonempty = art.nonempty()
    if not nonempty:
        raise ArtError(NO_PIXELS)
    warnings: list[str] = []
    if tile is None:
        chosen = nonempty[0]
        if len(nonempty) > 1:
            warnings.append(FIRST_OF.format(number=chosen.number, count=len(nonempty)))
    else:
        chosen = art.tile(int(tile))
    return document_from_tile(data, chosen, path.stem, warnings)
