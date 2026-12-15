"""Document <-> GIF bridge: composition, disposal and palette unification.

Two tiers, the split `gif_codec.py`'s own docstring lays out: that module is
a pure reader/writer of what a GIF file stores; this one is where every
interpretation lives, in the exact shape `bmp_doc.py`'s own docstring
describes for BMP. `_write_plan(doc, flat=None)` is the one decision about
how a document becomes a GIF, so `losses()` and the real save read one
predicate and cannot describe a file the encoder does not actually write.

**Disposal and inter-frame rectangles are recomputed, never preserved**,
exactly the amendment `apng_doc.py`'s own module docstring explains for
APNG: `Document.validate()` requires every layer to be exactly the
document's size, so a frame that was a delta rectangle on load is composed
to a full canvas before it ever becomes a `Layer`, and every frame this
module writes is a complete picture, `disposal=2` throughout. The fidelity
bar is the rendered frame sequence, its timing and the loop count, not the
byte-for-byte block stream.

**Unify the palette before composing, not after.** An earlier draft of this
module composed each frame to RGBA first and re-indexed the composed
picture afterward; that reintroduces a colour-keyed lookup, which can
collapse two originally distinct indices that happen to share an RGBA
value, exactly the punch-holes-by-colour-proximity failure `AGENTS.md`'s
indices-are-authoritative rule exists to prevent. So `_unify_palettes` runs
first, producing either a merged `Palette` plus a per-frame index remap
table, or a truecolour verdict; composition then either remaps and
pastes indices (mirroring `apng_codec._compose_frames`'s indexed rule:
topmost non-transparent index wins) or pastes RGBA (only on the
truecolour path).

**Palette unification, in order** (the branch most worth reading closely):

1. Every frame's effective palette (its own colour table plus the alpha its
   own transparent index implies) is byte-identical to every other frame's:
   indexed on that shared palette, indices untouched.
2. Palettes differ. If any *single* contributing frame's own pixels
   reference two colour-table positions with the identical RGBA quadruple,
   this branch is not attempted at all, regardless of anything else about
   the frames: fall straight to branch 3. Otherwise, seed the merged table
   with every position of frame 0's own table verbatim, duplicates included
   (so frame 0's index numbers are the ones that survive unchanged), and for
   each later frame's entries, either match an existing merged slot holding
   the identical RGBA value or append a new one. If the merged table stays
   within 256 entries: indexed on the merged palette, with a warning that
   indices were remapped.
3. The merge is not attempted (a referenced duplicate was found) or the
   merged table would exceed 256 entries: truecolour, with a warning.

The guard in step 2 covers *referenced* entries only. A colour table is
always a power-of-two size, so any frame whose colour count is not one
carries padding entries and two or more identical pads are normal; no pixel
maps through a pad, so folding it costs no index identity. What the guard
exists for is a *used* duplicate: real Doom palettes hold byte-identical
duplicate entries, and the transparent index (usually 247, which repeats the black at
index 0) can duplicate an opaque colour, so refusing to merge
when a frame actually uses two identical entries is the same discipline
`core.convert.to_indexed`'s `MatchStrategy.EXACT` already follows, applied
one level up.

**A merged palette can carry more than one fully-transparent index** (a
frame's own `(r,g,b,0)` and another frame's unrelated `(r,g,b,255)` are
already distinct slots by construction, but two *different* frames can each
contribute their own alpha-0 entry). `Document` tolerates that; a GIF frame
cannot, since a Graphic Control Extension names exactly one transparent
index. `losses()` names it and `document_to_gif` picks the palette's lowest
transparent index as the one GIF actually gets.

**The logical-screen background index is preserved as a stored value, and is
deliberately not what composition paints against.** `_compose_indexed` keeps
choosing the palette's lowest transparent index as its background. Browsers
and Pillow both let a frame's own transparency win over the background colour
for disposal 2, so composing against the file's stored field would make this
program's rendering disagree with every viewer that matters. The field is
carried through save and `.daub` because it is a value the file names, not
because anything here draws with it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from daubed.core.color_profile import COLOR_CHUNK_TYPES, profile_loss
from daubed.core.convert import writeback_to_source_palette
from daubed.core.document import Document
from daubed.core.frames import frame_group_losses, frame_sequence
from daubed.core.geometry import Size
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io.apng_doc import arrived_from_animation
from daubed.io.atomic import write_bytes
from daubed.io.gif_codec import (
    DISPOSAL_BACKGROUND,
    DISPOSAL_PREVIOUS,
    GifError,
    GifFrame,
    GifImage,
    GifRefusal,
    color_table_size,
    decode,
    encode,
)

#: The extension, and what the program calls a file carrying it.
EXTENSION = ".gif"
FORMAT_NAME = "GIF image"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

#: A layer that never carried its own delay exports at this default, the
#: same convention `apng_doc.DEFAULT_DELAY_MS` uses, unless it is the only
#: frame: that one is written at 0.
DEFAULT_DELAY_MS = 100

OFFSETS_LOST = (
    "the sprite offsets this image carries have no place in a GIF and will "
    "not be saved"
)
METADATA_LOST = (
    "the metadata this image arrived with ({chunks}) has no GIF equivalent "
    "and will not be saved"
)
PARTIAL_ALPHA_LOST = (
    "GIF has exactly one fully-transparent index and nothing in between, so "
    "this image's partly-transparent colours will be saved as solid colour"
)
MULTIPLE_TRANSPARENT_LOST = (
    "a GIF frame has exactly one transparent index; this image's other "
    "transparent palette entries will be saved as solid colour"
)
OPACITY_BLEND_LOST = (
    "per-layer opacity and blend mode have no meaning once a layer becomes "
    "an animation frame and will not be saved"
)
DISPOSAL_RECOMPUTED_WARNING = (
    "this animation's frame disposal and inter-frame rectangle optimisation "
    "are recomputed on save, not preserved: every frame is written as a "
    "complete picture, which is larger but plays back identically"
)
#: Padding is forced by the format (a GIF colour table is always a power of
#: two, 2..256 entries), not a choice this program makes, but it is still a
#: change worth naming: `palette.py`'s own docstring records that real files
#: often carry a PLTE shorter than 256 (and so often not a power of
#: two), and "rewriting those is exactly the helpful-rewrite class this
#: project exists to prevent" for any format that has a choice about it.
PALETTE_PADDED_WARNING = (
    "a GIF colour table must be a power-of-two size, so this palette will "
    "be padded with unused colour slots when saved"
)
PALETTE_REMAPPED_WARNING = (
    "this animation's frames used different colour tables; they have been "
    "merged into one shared palette and some indices were remapped"
)
PALETTE_TRUECOLOUR_WARNING = (
    "this animation's frames used colour tables that could not be merged "
    "into one indexed palette; it was opened as truecolour"
)
TRUECOLOUR_REFUSED = (
    "this image is truecolour and GIF has no way to guess a palette for it. "
    "Use Image > Convert to Indexed first"
)
PALETTE_OUTGROWN_REFUSED = (
    "this image now uses colours outside the palette it was opened with, and "
    "GIF has no truecolour form; Image > Convert to Indexed names the colours "
    "that do not fit"
)
ALL_HIDDEN_REFUSED = (
    "every layer in this document is hidden; there is nothing to "
    "export as an animation frame"
)


# ----------------------------------------------------------------------
# Palette unification
# ----------------------------------------------------------------------


def _frame_effective_table(frame: GifFrame) -> np.ndarray:
    """This frame's own colour table as (N,4) straight RGBA, alpha derived
    solely from whether a given position is *this frame's own* transparent
    index. `N` is padded up to cover the largest index this frame's own
    pixels actually use, defensively: a malformed file whose LZW min code
    size exceeds its declared colour table length could otherwise index
    past the end of this array. Extra padding entries are opaque black,
    following the same "pad rather than remap" precedent
    `bmp_codec._read_palette`'s docstring gives for a short colour table.
    """
    n = len(frame.palette) // 3
    if frame.indices.size:
        n = max(n, int(frame.indices.max()) + 1)
    table = np.zeros((n, 4), dtype=np.uint8)
    declared = len(frame.palette) // 3
    table[:declared, :3] = np.frombuffer(frame.palette, dtype=np.uint8).reshape(-1, 3)
    table[:, 3] = 255
    if frame.transparent_index is not None and 0 <= frame.transparent_index < n:
        table[frame.transparent_index, 3] = 0
    return table


def _referenced_mask(frame: GifFrame, table: np.ndarray) -> np.ndarray:
    """Which entries of `table` this frame's own pixels actually index.

    No special case for the transparent index: `_frame_effective_table`
    already gives it alpha 0 and every other entry alpha 255, so within one
    frame it can never form an RGBA duplicate with anything else, referenced
    or not.
    """
    return np.bincount(frame.indices.ravel(), minlength=table.shape[0]) > 0


def _has_duplicate_rgba(table: np.ndarray, referenced: np.ndarray) -> bool:
    _uniq, counts = np.unique(table[referenced], axis=0, return_counts=True)
    return bool((counts > 1).any())


def _palette_from_rgba_table(table: np.ndarray) -> Palette:
    non_opaque = np.flatnonzero(table[:, 3] != 255)
    trns_length = int(non_opaque[-1]) + 1 if non_opaque.size else None
    return Palette(entries=table, trns_length=trns_length)


@dataclass(frozen=True)
class _Unification:
    """The outcome of unifying every frame's own colour table into one
    document-level answer: either a shared `Palette` plus a per-frame
    (own index -> merged index) lookup table, or a verdict that no shared
    indexed palette exists.
    """

    truecolour: bool
    palette: Palette | None
    frame_luts: list[np.ndarray] | None  # each (256,) uint8, per source frame
    warnings: tuple[str, ...]


def _unify_palettes(frames: list[GifFrame]) -> _Unification:
    tables = [_frame_effective_table(f) for f in frames]

    first = tables[0]
    if all(t.shape == first.shape and np.array_equal(t, first) for t in tables[1:]):
        palette = _palette_from_rgba_table(first)
        identity = np.arange(256, dtype=np.uint8)
        return _Unification(False, palette, [identity for _ in frames], ())

    if any(_has_duplicate_rgba(t, _referenced_mask(f, t)) for f, t in zip(frames, tables)):
        return _Unification(True, None, None, (PALETTE_TRUECOLOUR_WARNING,))

    merged_keys: dict[tuple[int, int, int, int], int] = {}
    merged_list: list[tuple[int, int, int, int]] = []
    frame_luts: list[np.ndarray] = []
    for frame_number, table in enumerate(tables):
        lut = np.zeros(256, dtype=np.uint8)
        for i in range(table.shape[0]):
            key = (int(table[i, 0]), int(table[i, 1]), int(table[i, 2]), int(table[i, 3]))
            merged_i = merged_keys.get(key)
            if frame_number == 0 and merged_i is not None:
                # Frame 0 seeds every position verbatim, duplicate padding
                # included, so its index numbers survive the merge unchanged.
                lut[i] = len(merged_list)
                merged_list.append(key)
                continue
            if merged_i is None:
                if len(merged_list) >= 256:
                    return _Unification(True, None, None, (PALETTE_TRUECOLOUR_WARNING,))
                merged_i = len(merged_list)
                merged_keys[key] = merged_i
                merged_list.append(key)
            lut[i] = merged_i
        frame_luts.append(lut)

    merged_entries = np.array(merged_list, dtype=np.uint8)
    palette = _palette_from_rgba_table(merged_entries)
    return _Unification(False, palette, frame_luts, (PALETTE_REMAPPED_WARNING,))


# ----------------------------------------------------------------------
# Composition
# ----------------------------------------------------------------------


def _compose_indexed(
    frames: list[GifFrame],
    frame_luts: list[np.ndarray],
    width: int,
    height: int,
    palette: Palette,
) -> list[tuple[np.ndarray, int]]:
    """Remap each frame's stored indices through its own lookup table onto
    the unified palette's index space, then paste it onto a running canvas
    per its disposal: topmost non-transparent index wins, the same OVER
    rule `apng_codec._compose_frames` implements for indexed PNG frames.
    """
    opaque_lut = palette.opaque_lut
    background_index = 0
    transparent = np.flatnonzero(~opaque_lut)
    if transparent.size:
        background_index = int(transparent[0])

    canvas = np.full((height, width), background_index, dtype=np.uint8)
    composed: list[tuple[np.ndarray, int]] = []
    for frame, lut in zip(frames, frame_luts):
        region = (slice(frame.y, frame.y + frame.height), slice(frame.x, frame.x + frame.width))
        mapped = lut[frame.indices]
        previous_region = canvas[region].copy()

        opaque_mask = opaque_lut[mapped]
        np.copyto(canvas[region], mapped, where=opaque_mask)

        composed.append((canvas.copy(), frame.delay_ms))

        if frame.disposal == DISPOSAL_BACKGROUND:
            canvas[region] = background_index
        elif frame.disposal == DISPOSAL_PREVIOUS:
            canvas[region] = previous_region
        # Unspecified / do-not-dispose: leave the canvas as rendered.

    return composed


def _compose_truecolour(
    frames: list[GifFrame], width: int, height: int
) -> list[tuple[np.ndarray, int]]:
    """The branch-3 twin of `_compose_indexed`: paste each frame's own
    colours directly as RGBA, since no shared index space exists to remap
    through."""
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    composed: list[tuple[np.ndarray, int]] = []
    for frame in frames:
        region = (slice(frame.y, frame.y + frame.height), slice(frame.x, frame.x + frame.width))
        table = _frame_effective_table(frame)
        rgba = table[frame.indices]
        previous_region = canvas[region].copy()

        if frame.transparent_index is not None:
            opaque_mask = frame.indices != frame.transparent_index
            np.copyto(canvas[region], rgba, where=opaque_mask[..., None])
        else:
            canvas[region] = rgba

        composed.append((canvas.copy(), frame.delay_ms))

        if frame.disposal == DISPOSAL_BACKGROUND:
            canvas[region] = 0
        elif frame.disposal == DISPOSAL_PREVIOUS:
            canvas[region] = previous_region

    return composed


# ----------------------------------------------------------------------
# GIF -> Document
# ----------------------------------------------------------------------


def document_from_gif(img: GifImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded GIF: one layer per frame,
    bottom-first, each carrying its delay. `path` is accepted for symmetry
    with the other codecs' `document_from_*` functions and unused: a GIF
    load carries no `SourceInfo`, the same precedent `bmp_doc.py`'s
    docstring gives for BMP (`SourceInfo`'s fields are PNG's own, and this
    format is neither PNG nor born from it).
    """
    unification = _unify_palettes(img.frames)
    warnings = list(unification.warnings)

    if not unification.truecolour:
        assert unification.palette is not None and unification.frame_luts is not None
        composed = _compose_indexed(
            img.frames, unification.frame_luts, img.width, img.height, unification.palette
        )
        kind = PixelKind.INDEX8
        palette = unification.palette
    else:
        composed = _compose_truecolour(img.frames, img.width, img.height)
        kind = PixelKind.RGBA8
        palette = None

    layers = [
        Layer(
            pixels=np.ascontiguousarray(pixels),
            name=f"Frame {i + 1}",
            frame=FrameInfo(delay_ms=delay),
        )
        for i, (pixels, delay) in enumerate(composed)
    ]

    doc = Document(
        size=Size(img.width, img.height),
        kind=kind,
        layers=layers,
        palette=palette,
        save_bit_depth=8,
        active_index=0,
        source=None,
        warnings=warnings,
        loop_count=img.loop_count,
        background_index=_resolve_background_index(img, unification),
        # A single frame is a still picture with no inter-frame disposal.
        from_animated_gif=len(img.frames) > 1,
    )
    doc.validate()
    return doc


def _resolve_background_index(img: GifImage, unification: _Unification) -> int | None:
    """The stored background index expressed in the unified palette's index
    space, or None wherever that translation is not unambiguous.

    Four conditions, each ruling out a case where the answer would be a guess:
    a truecolour verdict leaves no shared index space at all; a file with no
    global colour table has no meaningful value here per the spec; an index
    past the end of the table names nothing; and a frame 0 carrying its own
    local table makes the global one a different table that frame 0's LUT says
    nothing about.

    Under those conditions the LUT is identity at that index in both surviving
    branches, so the value comes through unchanged. It is routed through the
    LUT anyway: that states the intent, and it stays correct if the seeding
    rule ever changes.

    No warning. The field is inert in every viewer that matters, so announcing
    it would be noise in a list users read for real losses.
    """
    if unification.truecolour:
        return None
    if img.global_palette is None:
        return None
    if not 0 <= img.background_index < len(img.global_palette) // 3:
        return None
    if not img.frames or img.frames[0].palette != img.global_palette:
        return None
    assert unification.frame_luts is not None  # non-truecolour always has them
    return int(unification.frame_luts[0][img.background_index])


# ----------------------------------------------------------------------
# Document -> GIF
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class GifWritePlan:
    """How a document becomes a GIF, decided once and read by both
    `losses()` and the real save, the same arrangement `bmp_doc.BmpWritePlan`
    uses and for the same reason.
    """

    indexed: bool
    palette: Palette | None
    drops: tuple[str, ...]
    indices: list[np.ndarray] | None = field(default=None, compare=False, repr=False)


def _effective_palette(doc: Document) -> Palette | None:
    """The palette this document would save through, mirroring
    `bmp_doc._effective_palette`: a document the *program* converted to
    truecolour on open still saves back into the palette it came from."""
    if (
        doc.restore_indexed_on_save
        and doc.kind is PixelKind.RGBA8
        and doc.former_palette is not None
    ):
        return doc.former_palette
    if doc.kind is PixelKind.INDEX8:
        return doc.palette
    return None


def _frame_delay(layer: Layer, lone: bool) -> int:
    if layer.frame is not None:
        return layer.frame.delay_ms
    # A lone frame with no delay of its own is written at 0, as a still GIF is.
    return 0 if lone else DEFAULT_DELAY_MS


def _write_plan(
    doc: Document,
    flat_layers: list[np.ndarray] | None = None,
    export_layers: list[Layer] | None = None,
) -> GifWritePlan:
    """The one decision about how `doc` becomes a GIF.

    `flat_layers` is only needed to attempt the writeback into a document's
    former palette; `losses(doc)` calls this with `flat_layers=None`, and
    every entry in `drops` is answerable from the document's palette,
    offsets and provenance alone, per the same discipline
    `bmp_doc._write_plan`'s own docstring states. Also mirrors that
    docstring's caveat: for a document being written back into the palette
    it was opened out of, `drops` assumes the writeback will succeed; if the
    content has since outgrown that palette the save actually refuses
    instead (GIF has no truecolour write path to fall back to the way BMP
    does), which is the safe direction for `losses()` to have been wrong in.
    """
    source_palette = _effective_palette(doc)
    indexed = source_palette is not None
    indices: list[np.ndarray] | None = None

    if flat_layers is not None and indexed and doc.kind is PixelKind.RGBA8:
        # `export_layers` is positionally parallel to `flat_layers`: the save
        # path builds one from the other. Naming each frame's layer is what
        # lets a frame come back on the indices it arrived on; `losses()`
        # passes neither and falls back to first-match, which cannot change
        # what it reports.
        paired = (
            export_layers
            if export_layers is not None and len(export_layers) == len(flat_layers)
            else [None] * len(flat_layers)
        )
        writebacks = [
            writeback_to_source_palette(doc, flat, layer=layer)
            for flat, layer in zip(flat_layers, paired)
        ]
        if not writebacks or any(wb is None for wb in writebacks):
            indexed = False
            source_palette = None
        else:
            indices = [wb.indices for wb in writebacks]
            source_palette = writebacks[0].palette
    elif flat_layers is not None and indexed:
        indices = flat_layers

    drops: list[str] = []
    if doc.offsets is not None:
        drops.append(OFFSETS_LOST)
    if doc.source is not None:
        # The colour chunks are left to the profile sentence, so the loss is
        # said once.
        names = sorted(
            {
                name
                for name, _payload in doc.source.ancillary
                if name not in COLOR_CHUNK_TYPES
            }
        )
        if names:
            drops.append(METADATA_LOST.format(chunks=", ".join(names)))
    profile = profile_loss(doc.color_profile)
    if profile is not None:
        drops.append(profile)
    if source_palette is not None:
        if len(source_palette.transparent_indices) > 1:
            drops.append(MULTIPLE_TRANSPARENT_LOST)
        if source_palette.has_partial_alpha:
            drops.append(PARTIAL_ALPHA_LOST)
        if color_table_size(len(source_palette)) != len(source_palette):
            drops.append(PALETTE_PADDED_WARNING)
    visible = (
        export_layers if export_layers is not None else [doc.layers[i] for i in frame_sequence(doc)]
    )
    if any(layer.opacity != 1.0 or layer.blend_mode is not BlendMode.NORMAL for layer in visible):
        drops.append(OPACITY_BLEND_LOST)
    drops.extend(frame_group_losses(doc))
    # The source file's disposal, not the document's loop count: see the
    # predicate's docstring for why the two differ.
    if arrived_from_animation(doc):
        drops.append(DISPOSAL_RECOMPUTED_WARNING)

    return GifWritePlan(
        indexed=indexed, palette=source_palette, drops=tuple(drops), indices=indices
    )


def document_to_gif(doc: Document) -> GifImage:
    """Render a Document to the `GifImage` the codec writes: hidden layers
    skipped, every visible one becoming a full-canvas frame on one shared
    palette, `disposal=2` (restore to background) throughout.

    With complete frames, disposal 1 (do-not-dispose) would let a previous
    frame show through a later frame's transparent pixels; 2 is what
    actually plays back correctly for a fully-composed frame with a
    transparent index, the same reasoning `apng_doc.py`'s module docstring
    gives for writing every APNG frame `dispose_op=NONE` there (APNG's
    NONE and GIF's disposal values are not the same numbering: APNG's
    "correct choice for a complete frame" is *not* disposing, GIF's is
    clearing to background, because GIF has no OVER blend to fall back on
    for a fully-opaque frame with no per-pixel transparency of its own).
    """
    doc.sync_save_bit_depth()
    doc.validate()
    reason = refusal(doc)
    if reason is not None:
        raise GifRefusal(reason)

    export_layers = [doc.layers[i] for i in frame_sequence(doc)]

    if doc.kind is PixelKind.INDEX8:
        assert doc.palette is not None  # guaranteed by validate()
        palette = doc.palette
        frame_indices = [np.ascontiguousarray(layer.pixels) for layer in export_layers]
    else:
        flats = [np.ascontiguousarray(layer.pixels) for layer in export_layers]
        plan = _write_plan(doc, flats, export_layers)
        if not plan.indexed or plan.indices is None or plan.palette is None:
            raise GifRefusal(PALETTE_OUTGROWN_REFUSED)
        palette = plan.palette
        frame_indices = plan.indices

    if len(palette) > 256:
        raise GifError("a GIF palette holds at most 256 colours")

    # Sized to cover an index past the palette's end too, which the padding
    # writes as opaque black; the armed path's writeback can restore one.
    largest = max((int(f.max()) for f in frame_indices if f.size), default=0)
    table_size = color_table_size(max(len(palette), largest + 1))
    padded = np.zeros((table_size, 4), dtype=np.uint8)
    padded[: len(palette)] = palette.entries
    padded_rgb = np.ascontiguousarray(padded[:, :3]).tobytes()

    transparent_index = palette.transparent_index

    gif_frames = [
        GifFrame(
            x=0,
            y=0,
            width=doc.size.w,
            height=doc.size.h,
            palette=padded_rgb,
            indices=indices,
            disposal=DISPOSAL_BACKGROUND,
            delay_ms=_frame_delay(layer, lone=len(export_layers) == 1),
            transparent_index=transparent_index,
        )
        for indices, layer in zip(frame_indices, export_layers)
    ]

    # The stored value wins where it is still meaningful, else today's answer.
    # `len(palette)`, not the padded table size: the padding slots are opaque
    # black filler the format forces, so an index into them names no real
    # colour. And a palette reorder moves the colour out from under the index;
    # PNG re-derives the permuted palette and compares, but that needs
    # `doc.source.loaded_palette` and a GIF load deliberately sets
    # `source=None`, so any renumbering edit (reorder, remap, convert to
    # indexed) drops back to the safe value instead of naming an unrelated colour.
    background_index = transparent_index if transparent_index is not None else 0
    if (
        doc.background_index is not None
        and doc.palette_order_since_load is None
        and not doc.indices_renumbered_since_load
        and 0 <= doc.background_index < len(palette)
    ):
        background_index = doc.background_index

    # No loop count loops an animation forever but leaves a still as play-once,
    # which the encoder writes as no loop block at all.
    loop_count = doc.loop_count
    if loop_count is None:
        loop_count = 0 if len(gif_frames) > 1 else 1

    return GifImage(
        width=doc.size.w,
        height=doc.size.h,
        background_index=background_index,
        loop_count=loop_count,
        frames=gif_frames,
    )


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` to `.gif` would not carry across. Empty means
    nothing.

    Part of the codec contract (`load`, `save`, `FORMAT_NAME`, `losses`,
    `refusal`), mandatory rather than optional for the reason every codec
    here shares: an optional hook would let this one claim losslessness by
    omission. Answered from field reads alone, never a pixel scan, and
    never a flatten: a genuinely truecolour document (which cannot be saved
    at all) still gets a real, non-raising answer here, since that refusal
    belongs to `refusal()`, not to this description of what a save carries.
    """
    return _write_plan(doc).drops


def refusal(doc: Document) -> str | None:
    """The one sentence naming why `doc` cannot be saved as a GIF, or None.

    From the document alone, like `losses`. Content outgrowing the palette a
    document goes back into needs its pixels, so that refusal stays in `save`.
    """
    if not frame_sequence(doc):
        return ALL_HIDDEN_REFUSED
    if _effective_palette(doc) is None:
        return TRUECOLOUR_REFUSED
    return None


def load(path: str | os.PathLike) -> Document:
    """Read a GIF file into an editable Document."""
    path = Path(path)
    return document_from_gif(decode(path.read_bytes()), path=str(path))


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a GIF file, atomically."""
    write_bytes(Path(path), encode(document_to_gif(doc)))
