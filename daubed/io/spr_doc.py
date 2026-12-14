"""Document <- Quake sprite bridge. One direction only: a sprite is read and
never written, the same shape as `dds_doc.py`, so there is deliberately no
`save`, `losses` or `refusal`.

**Every frame becomes one layer on one canvas.** A sprite's frames differ in
size, but each is placed against the sprite's own origin, so they all fit on
the union of their rectangles, padded with the transparent index. Frame 0 is
the bottom layer, in file order, with a group's frames flattened in place.
Every layer stays visible: a hidden layer is a skipped frame in this
program, so hiding them to declutter the view would change what an animated
export holds. Frame View and onion skin are the way to look at one frame.

**`offsets` is the sprite origin's place on that canvas**, measured right and
down from the top-left, which is what a Doom picture's offsets mean too.

**Delays only for a sprite that is one plain group.** That is an animation the
engine plays by itself; anything else is single frames picked by game code
or angled frames picked by view angle, so no layer gets a delay. A group's
intervals are cumulative end times, turned into per-frame delays here.

**The palette is MIPTEX's seam.** The file holds no palette, so a load lands
on a placeholder grey ramp and `NEEDS_PALETTE_ATTACH` has the window offer
Quake's `palette.lmp` straight afterward. Entry 255 is see-through, since the
engine always draws a sprite's index 255 as a hole, and an attach keeps that
alpha.

**At most one warning per load, and none for an ordinary file.** The window
shows only the last warning, in the place it would otherwise say the sprite
opened on a placeholder ramp, so a warning on every load would hide that.
What is always dropped (the bounding radius and beam length) is in the help
page instead.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Point, Size
from daubed.core.layer import FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io.spr_codec import (
    ANGLED,
    ANGLED_COUNT,
    DEFAULT_TYPE,
    GROUP,
    SYNC_DEFAULT,
    SYNC_RANDOM,
    TRANSPARENT_INDEX,
    TYPE_NAMES,
    SprFile,
    SprFrame,
    cumulative_delays_ms,
    decode_spr,
)

EXTENSION = ".spr"
FORMAT_NAME = "Quake sprite"
WRITABLE = False
CANNOT_WRITE = (
    "daubED reads Quake sprites but does not write them. Choose another format."
)

#: Same seam as `miptex_doc.NEEDS_PALETTE_ATTACH`.
NEEDS_PALETTE_ATTACH = True

#: The one warning sentence, listing each clause that applies.
OPENED_BUT = "Opened this Quake sprite, but {items}."
GROUP_TIMING_MIXED = (
    "its frame groups' timing is not kept, since only a sprite that is one "
    "group opens as an animation"
)
GROUP_TIMING_INVALID = (
    "its frame group's timing is not kept, since its intervals are not rising "
    "positive times of a usable length"
)
ANGLED_DROPPED = (
    "which view angle picks each angled frame is not kept (each angle is its own layer)"
)
ANGLED_COUNT_WRONG = (
    "{groups} not of {count} frames, which Quake refuses"
)
TYPE_DROPPED = "its {name} orientation is not kept"
TYPE_UNKNOWN = "its sprite type {value}, which Quake does not define, is not kept"
SYNC_DROPPED = "its random animation start is not kept"
SYNC_UNKNOWN = "its sync type {value}, which Quake does not define, is not kept"


def placeholder_palette() -> Palette:
    """A grey ramp, opaque except entry 255, the index Quake draws as a hole."""
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, :3] = np.linspace(0, 255, 256).astype(np.uint8)[:, None]
    entries[:, 3] = 255
    entries[TRANSPARENT_INDEX, 3] = 0
    return Palette(entries=entries, trns_length=TRANSPARENT_INDEX + 1)


def layer_name(frame: SprFrame) -> str:
    if frame.kind == GROUP:
        return f"frame {frame.entry}, group frame {frame.position}"
    if frame.kind == ANGLED:
        return f"frame {frame.entry}, angle {frame.position}"
    return f"frame {frame.entry}"


def _delays(spr: SprFile) -> tuple[list[int] | None, list[str]]:
    """Per-layer delays when the file is one plain group, and the clauses the
    load's one warning sentence lists."""
    kinds = spr.entry_kinds()
    items: list[str] = []
    delays = None
    if kinds == [GROUP]:
        delays = cumulative_delays_ms([f.interval for f in spr.frames])
        if delays is None:
            items.append(GROUP_TIMING_INVALID)
    elif GROUP in kinds:
        items.append(GROUP_TIMING_MIXED)
    if ANGLED in kinds:
        items.append(ANGLED_DROPPED)
        counts = Counter(f.entry for f in spr.frames)
        wrong = [e for e, k in enumerate(kinds) if k == ANGLED and counts[e] != ANGLED_COUNT]
        if len(wrong) == 1:
            groups = f"entry {wrong[0]} is an angled group"
        elif wrong:
            groups = f"{len(wrong)} angled groups are"
        if wrong:
            items.append(ANGLED_COUNT_WRONG.format(groups=groups, count=ANGLED_COUNT))
    if spr.sprite_type != DEFAULT_TYPE:
        name = TYPE_NAMES.get(spr.sprite_type)
        items.append(
            TYPE_DROPPED.format(name=name)
            if name is not None
            else TYPE_UNKNOWN.format(value=spr.sprite_type)
        )
    if spr.sync_type == SYNC_RANDOM:
        items.append(SYNC_DROPPED)
    elif spr.sync_type != SYNC_DEFAULT:
        items.append(SYNC_UNKNOWN.format(value=spr.sync_type))
    return delays, items


def document_from_spr(spr: SprFile) -> Document:
    layout = spr.layout
    delays, items = _delays(spr)
    layers = []
    for i, frame in enumerate(spr.frames):
        pixels = np.full((layout.height, layout.width), TRANSPARENT_INDEX, dtype=np.uint8)
        col = frame.origin_x - layout.left
        row = layout.top - frame.origin_y
        pixels[row : row + frame.height, col : col + frame.width] = frame.pixels
        layers.append(
            Layer(
                pixels=pixels,
                name=layer_name(frame),
                frame=None if delays is None else FrameInfo(delay_ms=delays[i]),
            )
        )
    doc = Document(
        size=Size(layout.width, layout.height),
        kind=PixelKind.INDEX8,
        layers=layers,
        palette=placeholder_palette(),
        save_bit_depth=8,
        active_index=0,
        source=None,
        offsets=Point(-layout.left, layout.top),
        warnings=[OPENED_BUT.format(items="; ".join(items))] if items else [],
    )
    doc.validate()
    return doc


def load(path: str | os.PathLike) -> Document:
    """Read a Quake sprite, every frame a layer, into an editable Document."""
    return document_from_spr(decode_spr(Path(path).read_bytes()))
