"""Documents carrying a frame delay or loop count, and the check every still
codec's `losses` runs against them. Not a test module itself.

A still format has no place for either, so a one-layer document carrying one
is told `png_doc.ANIMATION_DATA_LOST`, through `png_doc.still_timing_loss`. A
stack is the window's flatten warning to describe, and a still GIF's loop 1 and
delay 0 are what a still already means, so neither is.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import apng_doc, png_doc

SIZE = Size(3, 2)

#: Square and a multiple of 16, so a Doom flat and a Quake MIPTEX take it too.
INDEXED_SIZE = Size(16, 16)


def timing_doc(
    layers: int = 1,
    delay: int | None = None,
    loop: int | None = None,
    *,
    indexed: bool = False,
) -> Document:
    """An opaque document of `layers` layers, each with `delay` (None for no
    frame info at all), and `loop` as its loop count. Truecolour, or
    `indexed` over an opaque 256-entry palette, which every writable codec
    can hold, the lumps included."""
    frame = None if delay is None else FrameInfo(delay_ms=delay)
    if indexed:
        size = INDEXED_SIZE
        entries = np.zeros((256, 4), dtype=np.uint8)
        entries[:, :3] = np.arange(256, dtype=np.uint8)[:, None]
        entries[:, 3] = 255
        palette = Palette(entries=entries)
        pixels = [np.full((size.h, size.w), 7, dtype=np.uint8) for _ in range(layers)]
    else:
        size, palette = SIZE, None
        pixels = [np.full((size.h, size.w, 4), 200, dtype=np.uint8) for _ in range(layers)]
    return Document(
        size=size,
        kind=PixelKind.INDEX8 if indexed else PixelKind.RGBA8,
        layers=[
            Layer(pixels=p, name=f"Frame {i + 1}", frame=frame) for i, p in enumerate(pixels)
        ],
        palette=palette,
        loop_count=loop,
    )


def one_frame_apng(
    tmp_path: Path, delay: int = 70, loop: int = 0, *, indexed: bool = False
) -> Document:
    """A one-frame APNG, reopened: its `acTL` and `fcTL` stay in
    `doc.source`, which is what a codec naming source chunks reads."""
    path = tmp_path / f"one_{delay}_{loop}_{int(indexed)}.apng"
    apng_doc.save(timing_doc(delay=delay, loop=loop, indexed=indexed), path)
    doc = apng_doc.load(path)
    assert len(doc.layers) == 1
    assert {"acTL", "fcTL"} <= {name for name, _ in doc.source.ancillary}
    return doc


def check_still_timing(
    losses: Callable[[Document], tuple[str, ...]],
    tmp_path: Path,
    *,
    names_source_chunks: bool,
    indexed: bool = False,
    refusal: Callable[[Document], str | None] | None = None,
) -> None:
    """The four document shapes, plus a one-frame APNG with and without a
    delay. The APNG's timing is said as the timing sentence, even at delay 0
    and loop 1 since its chunks are still dropped, and a codec that names the
    source's chunks (`names_source_chunks`) leaves `acTL` and `fcTL` out of
    that list, so the loss is said once.

    `indexed` builds every document indexed, for a codec with no truecolour
    form; given `refusal`, each one-layer document is checked writable first,
    since a refused document's losses are never shown."""

    def drops_for(doc: Document) -> tuple[str, ...]:
        if refusal is not None and len(doc.layers) == 1:
            assert refusal(doc) is None
        return losses(doc)

    sentence = png_doc.ANIMATION_DATA_LOST
    assert drops_for(timing_doc(delay=70, indexed=indexed)).count(sentence) == 1
    assert drops_for(timing_doc(loop=0, indexed=indexed)).count(sentence) == 1
    assert sentence not in drops_for(timing_doc(delay=0, loop=1, indexed=indexed))
    assert sentence not in drops_for(timing_doc(layers=2, delay=70, loop=0, indexed=indexed))

    for apng in (
        one_frame_apng(tmp_path, indexed=indexed),
        one_frame_apng(tmp_path, delay=0, loop=1, indexed=indexed),
    ):
        drops = drops_for(apng)
        assert drops.count(sentence) == 1
        assert not any("acTL" in drop or "fcTL" in drop for drop in drops)
    if names_source_chunks:
        # A stack keeps naming its chunks: the flatten warning does not.
        path = tmp_path / f"three_{int(indexed)}.apng"
        apng_doc.save(timing_doc(layers=3, delay=70, loop=0, indexed=indexed), path)
        drops = losses(apng_doc.load(path))
        assert sentence not in drops
        assert any("acTL" in drop for drop in drops)
