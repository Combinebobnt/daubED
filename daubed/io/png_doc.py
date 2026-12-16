"""Document <-> PNG bridge: builds a core.Document from a decoded PNG and vice versa.

This is where a file's identity is either preserved or quietly destroyed, so
the rules it enforces are worth stating outright:

- **The colour type is chosen, not inherited and not guessed.** An RGB file
  opened and saved untouched stays RGB; one painted with alpha is promoted to
  RGBA and the promotion is recorded in `doc.warnings`. See
  `core.document.choose_color_type`.
- **A promotion drops the chunks it invalidates.** `sBIT`'s payload length is
  colour-type-dependent, so carrying it verbatim across a promotion emits a
  malformed PNG. `core.document.INVALIDATED_BY` says which chunks go.
- **A document that arrived from an animated file loses the animation when
  saved to plain `.png`.** `acTL`/`fcTL`/`fdAT` chunks were dropped because
  plain PNG cannot hold animation; the file is written as a single still and
  a warning names what went. `losses()` reports this without flattening.
- **Chunk order is reconstructed, never assumed.** A document built in memory
  rather than loaded from a file has no recorded order at all, and driving
  reconstruction straight off an empty one emits an indexed PNG with no PLTE:
  a file nothing can open. Synthesised order is spec-valid by construction.
- **Saving is atomic.** Temp file in the destination directory, fsync, then
  os.replace. A crash mid-save must never truncate the user's existing file.

Grayscale (colour types 0 and 4) has no document kind of its own: the model is
indexed-or-RGBA, and a grayscale buffer is shaped exactly like an indexed one,
so leaving it to shape inference would build a palette-less indexed document
and save an unopenable file. It is expanded to RGBA for editing instead, and
written back as greyscale at its source depth while it is still grey (8-bit
if a painted level has no exact sample there). Painted with colour, it saves
as truecolour and the colour-type warning says so. A brightmap is the usual
greyscale file in a sprite set.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from daubed import perf_trace
from daubed.core.color_profile import (
    COLOR_CHUNK_TYPES,
    ColorProfile,
    is_srgb_equivalent,
    png_chunks_for,
    profile_from_png_chunks,
)
from daubed.core.convert import writeback_to_source_palette
from daubed.core.document import (
    INVALIDATED_BY,
    Document,
    SourceInfo,
    choose_color_type,
    is_all_grey,
    save_flatten,
)
from daubed.core.frames import is_animation
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.layer_tree import ancestors
from daubed.core.palette import Palette
from daubed.core.resolution import Resolution
from daubed.io import std_chunks
from daubed.io.apng_codec import has_animation
from daubed.io.atomic import write_bytes
from daubed.io.ext_chunks import (
    GRAB_CHUNK_TYPE,
    PHYS_CHUNK_TYPE,
    build_grab,
    build_phys,
)
from daubed.io.png_chunks import Chunk, PngError, read_chunks
from daubed.io.png_codec import (
    CHANNELS_BY_COLOR_TYPE,
    IDAT_MARKER,
    PngImage,
    decode,
    drop_trailing_idat_marker,
    encode,
    idat_index,
)

#: What the program calls a PNG. The file dialog's labels are derived from
#: each codec's own name rather than written out again per dialog, so this is
#: the only place it is spelled.
FORMAT_NAME = "PNG image"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

# Ancillary chunks the PNG spec requires before PLTE ...
BEFORE_PLTE = frozenset({"cHRM", "gAMA", "iCCP", "sBIT", "sRGB"})
# ... and ones that must come after PLTE (if present) but before IDAT.
AFTER_PLTE_BEFORE_IDAT = frozenset({"bKGD", "hIST", "tRNS"})

#: One entry in the reconstructed chunk sequence: either the literal string
#: "PLTE"/"tRNS"/"IDAT" marking where the codec places those (no "IDAT" means
#: the image data follows every slot), or an (name, payload)
#: pair for an ancillary chunk. Payloads travel in the slot rather than being
#: referenced by index into a parallel list, so nothing can desynchronise when
#: a chunk is inserted or dropped partway through.
Slot = str | tuple[str, bytes]


# ----------------------------------------------------------------------
# PNG -> Document
# ----------------------------------------------------------------------


def _expand_grayscale(pixels: np.ndarray, bit_depth: int, has_alpha: bool):
    """Widen a grayscale (or grayscale+alpha) buffer to straight RGBA8.

    Sub-8-bit grayscale is scaled to the full 0..255 range rather than left
    as small numbers, which would render as near-black.
    """
    if has_alpha:
        gray = pixels[:, :, 0]
        alpha = pixels[:, :, 1]
    else:
        gray = pixels
        alpha = np.full(pixels.shape[:2], 255, dtype=np.uint8)

    if bit_depth < 8:
        max_val = (1 << bit_depth) - 1
        gray = (gray.astype(np.uint16) * 255 // max_val).astype(np.uint8)

    out = np.empty((*gray.shape, 4), dtype=np.uint8)
    out[:, :, 0] = gray
    out[:, :, 1] = gray
    out[:, :, 2] = gray
    out[:, :, 3] = alpha
    return out


def _narrow_grayscale(
    flat: np.ndarray, color_type: int, source_depth: int
) -> tuple[np.ndarray, int]:
    """The inverse of `_expand_grayscale`: an all-grey RGBA buffer back to
    greyscale samples, reading R as the grey level.

    Type 0 keeps `source_depth` when every level has an exact sample there
    (the sub-8-bit step, 255 // max, is an exact integer at 1, 2 and 4 bits),
    otherwise it is promoted to 8, never to RGB. Type 4 is 8-bit by spec.
    """
    if color_type == 4:
        return np.ascontiguousarray(flat[:, :, [0, 3]]), 8
    grey = flat[:, :, 0]
    if source_depth < 8:
        step = 255 // ((1 << source_depth) - 1)
        if not (grey % step).any():
            return np.ascontiguousarray(grey // step), source_depth
    return np.ascontiguousarray(grey), 8


#: How the colour-type-change warning starts. Named because the save path
#: clears any previous copy before deciding whether to state it again, and
#: matching on the whole message would not find one naming a different pair.
COLOUR_TYPE_CHANGED_PREFIX = "colour type changed from "

#: Said on load *and* on save. On load because that is when the information
#: is lost; on save because that is when the lossy file gets written, and a
#: warning shown once at open time is gone by then.
TRNS_DROPPED_WARNING = (
    "this file declares a transparent colour with a tRNS chunk on colour type "
    "{color_type}, which this program does not carry through. The pixels are "
    "opaque here and will be saved opaque"
)

#: Said on every save to plain PNG: it has no frame concept, so an animated
#: source always loses its animation chunks here, independent of any colour
#: type or bit depth decision. Re-stated by exact message rather than by
#: prefix like the colour type warning above, because what is present in
#: `doc.source.ancillary` does not change between saves.
ANIMATION_DROPPED_WARNING = (
    "this file carries animation chunks ({chunks}) that plain PNG cannot "
    "hold; they are dropped and the file is saved as a single still image"
)


#: Said before a save, where the colour-type-change warning above is said only
#: after one: an RGB source whose layers now carry alpha (an Eraser stroke, say)
#: or sit below full opacity is promoted to RGBA by `choose_color_type`, and the
#: prompt should say so. A layer at 50 % gives partly transparent pixels, not
#: fully transparent ones, hence both.
RGB_GAINS_ALPHA_WARNING = (
    "this file is RGB, with no alpha channel, and the image now has "
    "transparent or partly transparent pixels, so it will be saved as RGBA "
    "instead"
)

#: The same for a greyscale source (colour type 0), which gains alpha as
#: type 4, or as RGBA if colour was painted too: "an alpha channel" is true
#: of both.
GREY_GAINS_ALPHA_WARNING = (
    "this file is greyscale, with no alpha channel, and the image now has "
    "transparent or partly transparent pixels, so it will be saved with an "
    "alpha channel instead"
)

#: Said for a one-layer document carrying a frame delay or loop count (a
#: one-frame GIF, say) saved as a still, through `still_timing_loss` by every
#: still codec but this one. A stack is left to the window's flatten warning.
#: This module's own `losses` says `ANIMATION_DROPPED_WARNING` instead when the
#: source's animation chunks are there to name.
ANIMATION_DATA_LOST = (
    "this image carries animation data (a frame delay or a loop count), "
    "which a still image has no place for, so it will not be saved"
)

#: Said before and after a save that leaves out a greyscale `iCCP` because
#: the image no longer goes out greyscale: a one-channel profile cannot
#: describe colour or palette samples.
GREY_PROFILE_DROPPED = (
    "this image is no longer saved as greyscale, so its greyscale colour "
    "profile cannot describe it and is left out of the file"
)
#: The other direction: an RGB profile on an image that goes out greyscale
#: (assigned from an `.icc` file, say). The PNG spec forbids an RGB `iCCP` on
#: colour types 0 and 4, and readers discard one. Not said for an
#: sRGB-equivalent profile, which is written as an `sRGB` chunk instead.
RGB_PROFILE_ON_GREY_DROPPED = (
    "this image is saved as greyscale, and a PNG cannot attach an RGB colour "
    "profile to greyscale samples, so its colour profile is left out of the "
    "file"
)


def still_drops_timing(doc: Document) -> bool:
    """Whether a still save of one-layer `doc` loses timing worth naming:
    a loop count other than play-once, or a nonzero delay. A still GIF
    loads with loop 1 and delay 0, which a still image already means."""
    if len(doc.layers) >= 2 or not is_animation(doc):
        return False
    return doc.loop_count not in (None, 1) or any(
        layer.frame is not None and layer.frame.delay_ms > 0 for layer in doc.layers
    )


def still_timing_loss(doc: Document) -> str | None:
    """`ANIMATION_DATA_LOST` when a still save of `doc` drops its timing, or
    None: the one rule every other still codec asks, WebP's still save
    included.

    One layer only, since a stack is the window's flatten warning to describe.
    A one-frame APNG counts whenever its `acTL`/`fcTL` are present, even at
    delay 0 and loop 1: those chunks are what the save drops, and a codec that
    names its source chunks leaves them out (`still_timing_chunks`) so the
    loss is said once, as timing, rather than as two bare chunk names.
    """
    if len(doc.layers) >= 2:
        return None
    if _animation_chunks(doc) or still_drops_timing(doc):
        return ANIMATION_DATA_LOST
    return None


def still_timing_chunks(doc: Document) -> tuple[str, ...]:
    """The source chunks `still_timing_loss`'s sentence already covers, for a
    codec naming its source chunks to leave out. Empty whenever that
    sentence is not said, so a stack's chunks are still named as before."""
    return _animation_chunks(doc) if still_timing_loss(doc) is not None else ()


#: The sentence for each source colour type that has no alpha channel.
GAINS_ALPHA_WARNINGS = {2: RGB_GAINS_ALPHA_WARNING, 0: GREY_GAINS_ALPHA_WARNING}


def _gains_alpha_warning(doc: Document) -> str | None:
    """The sentence for a truecolour document opened from an RGB or greyscale
    PNG that can gain alpha. Check visible leaves for pixel alpha, layer or
    ancestor opacity, and whether the group tree hides the entire stack.
    Never flatten: `losses` runs on every save. This can warn even when the
    flattened stack is opaque (an erased layer under an opaque one).
    """
    if doc.kind is not PixelKind.RGBA8 or doc.source is None:
        return None
    warning = GAINS_ALPHA_WARNINGS.get(doc.source.color_type)
    if warning is None:
        return None
    has_visible_layer = False
    for layer in doc.layers:
        if not layer.visible:
            continue
        groups = ancestors(doc.layer_groups, layer.group_uid)
        if any(not group.visible for group in groups):
            continue
        has_visible_layer = True
        if (
            layer.opacity < 1.0
            or any(group.opacity < 1.0 for group in groups)
            or bool((layer.pixels[:, :, 3] != 255).any())
        ):
            return warning
    # An all-hidden group tree saves transparent. Keep the groupless warning unchanged.
    return warning if doc.layer_groups and not has_visible_layer else None


def _saves_greyscale(doc: Document, frames: Sequence[Layer] | None = None) -> bool:
    """Whether a PNG save of `doc` would write colour type 0 or 4, for
    `losses`, which may not flatten: `choose_color_type`'s rule with
    `is_all_grey` asked of each visible layer instead of the flattened stack.

    Every blend mode is separable, so layers that are all grey composite to
    grey and the answer True is exact. False can be wrong the other way: a
    coloured layer hidden under an opaque grey one reads as colour here
    though the save goes out grey. A document armed to save back onto its
    remembered palette counts as indexed, which it is whenever its colours
    still fit that palette.

    `frames` is a multi-frame APNG's layers, each written as it is, so for
    them the answer is exact (bar the same palette caveat).
    """
    if doc.kind is not PixelKind.RGBA8 or doc.source is None:
        return False
    if doc.source.color_type not in (0, 4):
        return False
    if doc.restore_indexed_on_save and doc.former_palette is not None:
        return False
    if frames is not None:
        return all(is_all_grey(layer.pixels) for layer in frames)
    for layer in doc.layers:
        if not layer.visible or layer.opacity == 0.0:
            continue
        groups = ancestors(doc.layer_groups, layer.group_uid)
        if any(not group.visible or group.opacity == 0.0 for group in groups):
            continue
        if not is_all_grey(layer.pixels):
            return False
    return True


def _animation_chunks(doc: Document) -> tuple[str, ...]:
    """The animation chunk types actually present in `doc`'s source, if any.

    Shared between the save path and `losses()` so the two cannot end up
    naming different chunks for the same document. Answerable from the
    document alone, with no flatten.
    """
    if doc.source is None:
        return ()
    kinds = INVALIDATED_BY["flattened to a still"]
    return tuple(sorted({name for name, _ in doc.source.ancillary if name in kinds}))


def document_from_png(img: PngImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded PNG, keeping enough
    provenance to write the file back the way it came in."""
    warnings = list(img.warnings)
    save_bit_depth = img.bit_depth

    if img.color_type == 3:
        if img.palette is None:
            raise PngError("indexed PNG has no palette")
        palette = Palette.from_rgb_bytes(img.palette, img.trns)
        pixels = np.ascontiguousarray(img.pixels)
        kind = PixelKind.INDEX8
    else:
        palette = None
        kind = PixelKind.RGBA8
        save_bit_depth = 8
        if img.trns:
            # A non-indexed tRNS declares one colour (an RGB triple, or a
            # grey level) fully transparent wherever it appears. Legal PNG,
            # and **practically no real sprite uses it**, which is why
            # supporting it properly is not worth the alpha-compositing
            # special case it would need everywhere. What is not acceptable is
            # dropping it in silence: that is precisely the class of loss this
            # program exists to prevent, and saving becomes routine now that
            # there is a Save.
            warnings.append(TRNS_DROPPED_WARNING.format(color_type=img.color_type))
        if img.color_type == 6:
            pixels = np.ascontiguousarray(img.pixels)
        elif img.color_type == 2:
            pixels = np.empty((img.height, img.width, 4), dtype=np.uint8)
            pixels[:, :, :3] = img.pixels
            pixels[:, :, 3] = 255
        elif img.color_type in (0, 4):
            pixels = _expand_grayscale(
                img.pixels, img.bit_depth, has_alpha=img.color_type == 4
            )
        else:
            raise PngError(f"unsupported colour type {img.color_type}")

    source = SourceInfo(
        color_type=img.color_type,
        bit_depth=img.bit_depth,
        chunk_order=tuple(img.chunk_order),
        ancillary=tuple((c.type, c.data) for c in img.ancillary),
        normalized=img.normalized,
        path=path,
        loaded_palette=palette,
    )
    # The chunks stay in `ancillary` as well, in their slots: the profile is
    # the typed view over them, as `resolution` is over `pHYs`.
    color_profile, profile_warnings = profile_from_png_chunks(
        source.ancillary, greyscale=img.color_type in (0, 4)
    )
    warnings.extend(profile_warnings)

    doc = Document(
        size=Size(img.width, img.height),
        kind=kind,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=save_bit_depth,
        active_index=0,
        offsets=Point(*img.grab) if img.grab is not None else None,
        resolution=img.phys,
        color_profile=color_profile,
        source=source,
        warnings=warnings,
    )
    doc.validate()
    return doc


# ----------------------------------------------------------------------
# Document -> PNG
# ----------------------------------------------------------------------


def _rebuild_slots(
    source: SourceInfo | None,
    dropped: set[str],
    ancillary: Sequence[tuple[str, bytes]] | None = None,
) -> list[Slot]:
    """Reconstruct the recorded chunk sequence as a list of slots.

    `ancillary` overrides the payloads without touching the pairing logic, for
    a caller that has rewritten some of them (a palette reorder remapping bKGD
    and hIST). It must be the same sequence in the same order, since the
    pairing walks it in step with the recorded order.

    A slot is either the string "PLTE"/"tRNS"/"IDAT", a marker for where the
    codec should place those, or an (name, payload) pair for an ancillary chunk.

    Payloads travel *in* the slots rather than being referenced by index into a
    parallel list. An earlier version indexed into a separately-built ancillary
    list, which desynchronised the moment anything was inserted or dropped
    partway through, quietly reordering later chunks.

    Walks the recorded order the way the encoder does, pairing each
    non-PLTE/tRNS entry with the next ancillary chunk **by name**, so a file
    carrying two chunks of the same type keeps both, in place. An entry whose
    name is not the next payload's was stripped from `ancillary` by an edit
    that left the recorded order alone (a resize drops `pHYs`, a colour
    profile change the colour chunks), so it is skipped. Pairing by position
    instead shifted every later payload one slot earlier, which wrote a `bKGD`
    ahead of `PLTE`, an order the PNG spec forbids. Anything the recorded
    order does not account for is kept, just ahead of the image data.
    """
    if source is None:
        return []
    payloads = source.ancillary if ancillary is None else tuple(ancillary)
    surviving = [(n, d) for n, d in payloads if n not in dropped]
    if not source.chunk_order:
        return list(surviving)

    slots: list[Slot] = []
    original = list(payloads)
    position = 0
    for entry in source.chunk_order:
        if entry in ("PLTE", "tRNS", IDAT_MARKER):
            slots.append(entry)
        elif position < len(original) and original[position][0] == entry:
            name, data = original[position]
            position += 1
            if name not in dropped:
                slots.append((name, data))
    leftover: list[Slot] = [
        (name, data) for name, data in original[position:] if name not in dropped
    ]
    end = idat_index(slots)
    return slots[:end] + leftover + slots[end:]


def _remap_for_reorder(
    doc: Document, written_palette: Palette | None
) -> tuple[tuple[tuple[str, bytes], ...] | None, frozenset[str]]:
    """bKGD/hIST rewritten for a palette that is a permutation of the loaded
    one, or `(None, ...)` when it is not: the caller then keeps them verbatim
    for a recolour in place (`_recoloured_in_place`) and drops them otherwise.

    **The document's carried order is verified here, never trusted.** Nothing
    clears `palette_order_since_load` when some other palette command changes
    the entries, on purpose: a discipline every future palette edit has to
    remember is one that rots silently. So this re-derives the permuted
    palette from the order and compares it against what is actually about to
    be written. A stale order cannot match, and falls back to the drop.

    The `loaded_palette is not None` half of the guard is a reachable crash,
    not padding: open a truecolour PNG (no PLTE, so no loaded palette),
    convert it to indexed, sort, and save.
    """
    from daubed.core import palette_reorder  # local: core.convert imports io

    order = doc.palette_order_since_load
    loaded = doc.source.loaded_palette if doc.source is not None else None
    if order is None or loaded is None or written_palette is None:
        return None, frozenset()
    if len(order) != len(loaded):
        return None, frozenset()
    if palette_reorder.permuted_palette(loaded, order) != written_palette:
        return None, frozenset()

    return std_chunks.remap_palette_chunks(
        doc.source.ancillary,
        lut=palette_reorder.index_lut(order),
        order=order,
        entries=len(loaded),
    )


def _recoloured_in_place(doc: Document, written_palette: Palette | None) -> bool:
    """Whether the palette differs from the loaded one only in its colours, so
    bKGD and hIST, which name indices rather than colours, still hold verbatim.

    Same entry count and no edit since load that renumbered the indices
    (`Document.indices_renumbered_since_load`). The background "meaning" the
    old colour is not a reading the chunk supports: bKGD is an index, so a
    recoloured entry recolours the background with it, the way it recolours
    every pixel on that index.
    """
    loaded = doc.source.loaded_palette if doc.source is not None else None
    return (
        loaded is not None
        and written_palette is not None
        and len(written_palette) == len(loaded)
        and not doc.indices_renumbered_since_load
    )


def _ahead_of_palette(slots: Sequence[Slot]) -> int:
    """Where a newly added chunk the spec wants before PLTE goes: ahead of the
    palette and of anything that must follow it, and always before the image
    data, so a chunk kept after IDAT (a misplaced `bKGD`) is no anchor."""
    end = idat_index(slots)
    return next(
        (
            i
            for i, slot in enumerate(slots[:end])
            if slot in ("PLTE", "tRNS")
            or (not isinstance(slot, str) and slot[0] in AFTER_PLTE_BEFORE_IDAT)
        ),
        end,
    )


def _insert_palette_slots(
    slots: list[Slot],
    needs_plte: bool,
    needs_trns: bool,
) -> list[Slot]:
    """Add or remove the PLTE/tRNS markers so the result is spec-valid.

    This is the fix for the defect where a Document that never came from a
    file (an empty recorded order) produced an indexed PNG with no PLTE
    chunk at all, which nothing can open.

    A recorded PLTE position is **kept where it was**, and a position is only
    computed when there isn't one. Recomputing unconditionally reorders files
    that are already correct: a chunk the spec doesn't constrain relative to
    PLTE (pHYs, grAb, tEXt) would be treated as belonging before it, silently
    moving PLTE later in a good share of real files.

    A recorded tRNS position is kept the same way and for the same reason:
    the spec only orders tRNS after PLTE and before the image data, so a chunk
    it does not constrain (grAb, tEXt) can sit between PLTE and tRNS. A
    recorded tRNS that breaks that order (ahead of PLTE, after the image data,
    or a second one) is repaired by putting a single tRNS right after PLTE.
    """
    without = [s for s in slots if s not in ("PLTE", "tRNS")]
    if not needs_plte:
        return without

    if "PLTE" in slots:
        if (
            needs_trns
            and slots.count("tRNS") == 1
            and slots.index("PLTE") < slots.index("tRNS") < idat_index(slots)
        ):
            # One recorded tRNS in a spec-valid place keeps it.
            return list(slots)
        # Otherwise keep PLTE where it was and put one tRNS straight after it.
        kept: list[Slot] = [s for s in slots if s != "tRNS"]
        if needs_trns:
            kept.insert(kept.index("PLTE") + 1, "tRNS")
        return kept

    end = idat_index(without)
    position = next(
        (
            i
            for i, slot in enumerate(without[:end])
            if not isinstance(slot, str) and slot[0] in AFTER_PLTE_BEFORE_IDAT
        ),
        end,
    )
    inserted: list[Slot] = ["PLTE"]
    if needs_trns:
        inserted.append("tRNS")
    return without[:position] + inserted + without[position:]


def _apply_offsets(slots: list[Slot], offsets: Point | None) -> list[Slot]:
    """Make the grAb chunk agree with the document's offsets.

    Updated where it already sits if the file had one; inserted ahead of the
    palette if it did not; removed entirely if the offsets were cleared.
    Operating on slots rather than on a bare chunk list is what lets "ahead of
    the palette" mean anything: the PLTE marker has to already be in view.
    """
    payload = build_grab(offsets.x, offsets.y) if offsets is not None else None

    for i, slot in enumerate(slots):
        if not isinstance(slot, str) and slot[0] == GRAB_CHUNK_TYPE:
            updated = list(slots)
            if payload is None:
                del updated[i]
            else:
                updated[i] = (GRAB_CHUNK_TYPE, payload)
            return updated

    if payload is None:
        return slots

    # grAb is a private chunk the spec doesn't order relative to PLTE, but
    # real files mostly carry it first, before PLTE, so a
    # newly-added one goes there too rather than trailing at the end.
    position = _ahead_of_palette(slots)
    return slots[:position] + [(GRAB_CHUNK_TYPE, payload)] + slots[position:]


def _apply_resolution(slots: list[Slot], resolution: Resolution | None) -> list[Slot]:
    """Make the pHYs chunk agree with the document's resolution.

    `_apply_offsets`' arrangement exactly, for the same reason: the field is
    authoritative at save time, and the verbatim ancillary entry exists to
    carry the chunk's recorded *position*. Operating on slots rather than a
    bare chunk list is what keeps a recorded PLTE position intact, which
    matters because the spec does not order pHYs relative to PLTE.

    **Refusing beats rounding**, so a resolution `pHYs` cannot express (a
    non-metre unit, or a value with a denominator) raises rather than writing
    an approximation. Re-raised as `PngError` because that is what a caller
    saving a PNG catches; `build_phys` itself is format-neutral and raises
    `ValueError`, matching `build_grab` beside it.
    """
    payload = None
    if resolution is not None:
        try:
            payload = build_phys(resolution)
        except ValueError as exc:
            raise PngError(str(exc)) from exc

    for i, slot in enumerate(slots):
        if not isinstance(slot, str) and slot[0] == PHYS_CHUNK_TYPE:
            updated = list(slots)
            if payload is None:
                del updated[i]
            else:
                updated[i] = (PHYS_CHUNK_TYPE, payload)
            return updated

    if payload is None:
        return slots

    position = _ahead_of_palette(slots)
    return slots[:position] + [(PHYS_CHUNK_TYPE, payload)] + slots[position:]


def _iccp_left_out(
    profile: ColorProfile | None, *, greyscale: bool, as_read: bool
) -> bool:
    """Whether a PNG save leaves `profile`'s ICC profile out because the
    samples it goes out with cannot carry it: a greyscale profile on colour
    or palette samples, or an RGB one on greyscale samples, which the PNG
    spec forbids. `greyscale` says the save writes colour type 0 or 4.

    `as_read` says `profile` is still the one the source's chunks state. An
    RGB `iCCP` a greyscale file arrived with then goes back verbatim: the
    file broke the rule before daubED saw it, and an untouched round trip
    writes what it read. Only a profile assigned since is held to it.
    """
    if profile is None:
        return False
    space = profile.color_space
    if space == "GRAY":
        return not greyscale
    return space == "RGB" and greyscale and not as_read


def profile_left_out(
    profile: ColorProfile | None, *, greyscale: bool, as_read: bool = False
) -> str | None:
    """The sentence for an ICC profile `_iccp_left_out` drops, or None. None
    as well for an sRGB-equivalent RGB profile on greyscale samples: that one
    goes out as an `sRGB` chunk, which says the same thing."""
    if not _iccp_left_out(profile, greyscale=greyscale, as_read=as_read):
        return None
    if profile.color_space == "GRAY":
        return GREY_PROFILE_DROPPED
    if is_srgb_equivalent(profile):
        return None
    return RGB_PROFILE_ON_GREY_DROPPED


def _insert_colour_chunks(slots: list[Slot], chunks: dict[str, bytes]) -> list[Slot]:
    """`slots` with each of `chunks` not already there inserted ahead of the
    palette, where the spec wants all four colour chunks."""
    present = {slot[0] for slot in slots if not isinstance(slot, str)}
    missing = [(name, data) for name, data in chunks.items() if name not in present]
    if not missing:
        return slots
    position = _ahead_of_palette(slots)
    return slots[:position] + missing + slots[position:]


def _apply_color_profile(
    slots: list[Slot],
    profile: ColorProfile | None,
    parsed: ColorProfile | None,
    *,
    greyscale: bool,
) -> tuple[list[Slot], str | None]:
    """Make the colour chunks agree with the document's colour profile.

    `parsed` is the profile the source's own chunks state. **When the field
    still equals it, every colour chunk stays verbatim in its slot**, so a
    malformed `iCCP` or a duplicate `gAMA` survives a round trip, with one
    exception: an `iCCP` the profile does not carry (a CMYK one, or a
    greyscale one on a colour image) goes, since the open already said it
    was not kept. Only a changed field rewrites: a chunk the new profile
    states replaces the first of its type in that slot, the rest of that type
    go, and a chunk with no slot yet is inserted ahead of the palette, where
    the spec wants all four.

    `greyscale` says the image goes out as colour type 0 or 4. An ICC profile
    those samples cannot carry (`_iccp_left_out`) is left out, and an
    sRGB-equivalent RGB one is stated by an `sRGB` chunk in its place; the
    RGB case only arises for a changed field, so only the rewrite does that.
    Returns the slots and `profile_left_out`'s sentence, or None.
    """
    as_read = profile == parsed
    left_out = _iccp_left_out(profile, greyscale=greyscale, as_read=as_read)
    said = profile_left_out(profile, greyscale=greyscale, as_read=as_read)

    def is_color(slot: Slot) -> bool:
        return not isinstance(slot, str) and slot[0] in COLOR_CHUNK_TYPES

    if as_read:
        carried = profile is not None and profile.iccp_payload is not None
        if carried and not left_out:
            return list(slots), None
        return [s for s in slots if not (is_color(s) and s[0] == "iCCP")], said

    stand_in: dict[str, bytes] = {}
    if left_out and said is None and profile.srgb_intent is None:
        stand_in["sRGB"] = bytes((0,))
    wanted = png_chunks_for(profile, include_iccp=not left_out)
    wanted.update(stand_in)
    updated: list[Slot] = []
    for slot in slots:
        if not is_color(slot):
            updated.append(slot)
        elif slot[0] in wanted:
            updated.append((slot[0], wanted.pop(slot[0])))
    return _insert_colour_chunks(updated, wanted), said


def _restate(doc: Document, message: str) -> None:
    """Append `message` as said by this save, dropping any earlier copy.

    Removed and re-appended rather than skipped when already present: the
    window reports only the warning objects a save put into `doc.warnings`,
    so a condition that holds on every save has to be said on every save. A
    skip would also leave a load-time copy as the only one, and the save
    would then say nothing about the lossy file it just wrote.
    """
    doc.warnings[:] = [w for w in doc.warnings if w != message]
    doc.warnings.append(message)


def _save_consequences(
    doc: Document,
    *,
    color_type: int,
    bit_depth: int,
    written_palette: Palette | None,
    trns_bytes: bytes | None,
    frame_arrays: Sequence[np.ndarray],
    extra_dropped: Iterable[str] = (),
) -> tuple[list[str], list[Chunk]]:
    """Everything a PNG-family save does once the colour type and bit depth
    are decided: warnings, dropped chunks, the channel guard, slot rebuild.

    Shared by `document_to_png` and `apng_doc`'s multi-frame branch, which
    decide the colour type differently but must agree on what follows from
    it. That branch used to re-derive this by hand and drifted from it twice.
    Returns `(chunk_order, ancillary)`.
    """
    source_type = doc.source.color_type if doc.source is not None else None

    if color_type != 3 and doc.source is not None and source_type != 3:
        # `chunk_order`, not `ancillary`: tRNS is a slot the writer fills from
        # the palette rather than a payload carried verbatim, so it never
        # appears in the ancillary list: checking there looks right and
        # silently never fires.
        carried = "tRNS" in doc.source.chunk_order
        if carried:
            _restate(doc, TRNS_DROPPED_WARNING.format(color_type=source_type))

    # Both rules read what is actually being written, never `doc.save_bit_depth`:
    # `validate()` pins that to 8 for a truecolour document, so a 4-bit
    # sprite written back through the palette would otherwise look like a depth
    # change and drop sBIT over a change that is not happening.
    #
    # Local to this function and never seeded from `extra_dropped`: the
    # colour-type message names `sorted(dropped)`, and a caller's extras
    # (APNG's own frame markers) are not a consequence of the colour type.
    dropped: set[str] = set()
    # **Re-stated from scratch on every save, not accumulated.** Whether the
    # colour type changes is re-decided each time, so the warning has to be
    # too: a document saved once as truecolour and then undone back onto its
    # palette writes a genuinely indexed file, and a message left over from the
    # earlier save would describe that file as something it is not. Dropping
    # the stale entry also covers what the old dedup was for: a long session
    # cannot accumulate copies of a message that is cleared before it is
    # re-added.
    doc.warnings[:] = [
        w for w in doc.warnings if not w.startswith(COLOUR_TYPE_CHANGED_PREFIX)
    ]
    if source_type is not None and color_type != source_type:
        dropped.update(INVALIDATED_BY["colour type change"])
        doc.warnings.append(
            f"{COLOUR_TYPE_CHANGED_PREFIX}{source_type} to {color_type}; dropped "
            f"{', '.join(sorted(dropped))} (their meaning depends on it)"
        )
    if doc.source is not None and bit_depth != doc.source.bit_depth:
        dropped.update(INVALIDATED_BY["bit depth change"])
        if color_type == 0:
            dropped.update(INVALIDATED_BY["greyscale depth change"])
    # The palette actually being written, not `doc.palette` directly: a
    # restore-on-save writeback saves through `writeback.palette` while the
    # document itself sits truecolour (`doc.palette` is None there), and
    # comparing that None against a real `loaded_palette` would misreport an
    # untouched round trip as an edit. See INVALIDATED_BY's docstring for why
    # bKGD/hIST are the two chunks this can actually invalidate.
    remapped_ancillary = None
    if doc.source is not None and written_palette != doc.source.loaded_palette:
        remapped_ancillary, unmappable = _remap_for_reorder(doc, written_palette)
        if remapped_ancillary is not None:
            dropped.update(unmappable)
        elif not _recoloured_in_place(doc, written_palette):
            dropped.update(INVALIDATED_BY["palette edit"])

    dropped.update(extra_dropped)

    # The second early save-path defect: encode() checks colour type, bit depth and
    # palette presence, but never that the pixel array has the right number of
    # channels. This is the seam that pairs an array with a colour type, so it
    # is where the mismatch has to be caught, otherwise it dies deep inside
    # scanline filtering with an unrelated message.
    expected_channels = CHANNELS_BY_COLOR_TYPE[color_type]
    for i, pixels in enumerate(frame_arrays):
        actual_channels = 1 if pixels.ndim == 2 else pixels.shape[2]
        if actual_channels != expected_channels:
            where = f"frame {i}: " if len(frame_arrays) > 1 else ""
            raise PngError(
                f"{where}colour type {color_type} needs {expected_channels} "
                f"channels, got {actual_channels}: would corrupt on save"
            )

    slots = _rebuild_slots(doc.source, dropped, ancillary=remapped_ancillary)
    slots = _insert_palette_slots(
        slots,
        needs_plte=color_type == 3,
        needs_trns=color_type == 3 and trns_bytes is not None,
    )
    slots = _apply_offsets(slots, doc.offsets)
    slots = _apply_resolution(slots, doc.resolution)
    slots, left_out = _apply_color_profile(
        slots, doc.color_profile, _parsed_profile(doc), greyscale=color_type in (0, 4)
    )
    # Re-stated from scratch, as the colour type warning is: painted back to
    # grey and saved again, the profile is written and the sentence is stale.
    doc.warnings[:] = [
        w for w in doc.warnings if w not in (GREY_PROFILE_DROPPED, RGB_PROFILE_ON_GREY_DROPPED)
    ]
    if left_out is not None:
        doc.warnings.append(left_out)

    chunk_order: list[str] = []
    ordered_ancillary: list[Chunk] = []
    for slot in slots:
        if isinstance(slot, str):
            chunk_order.append(slot)
        else:
            name, data = slot
            chunk_order.append(name)
            ordered_ancillary.append(Chunk(name, data))
    # An edit that dropped every chunk after the image data leaves a bare marker.
    drop_trailing_idat_marker(chunk_order)
    return chunk_order, ordered_ancillary


def document_to_png(doc: Document) -> PngImage:
    """Render a Document to the PngImage the codec writes.

    Also the place the document's own save-time consequences are applied: bit
    depth promotion, colour type choice, and dropping whatever chunks those
    invalidate.
    """
    doc.sync_save_bit_depth()
    doc.validate()

    flat = save_flatten(doc)

    # **Asked before anything reads the colour type, not after.** A document
    # opened as truecolour from an indexed file still writes an indexed file
    # when its palette covers every pixel, and that decides both the colour type
    # and the bit depth, which the dropped-chunk rules below then read. A
    # writeback discovered after them would drop sBIT/hIST/bKGD and record a
    # colour type change that is not happening.
    writeback = writeback_to_source_palette(doc, flat)

    if writeback is not None:
        color_type = 3
        pixels = writeback.indices
        palette_bytes: bytes | None = writeback.palette.to_rgb_bytes()
        trns_bytes = writeback.palette.to_alpha_bytes()
        bit_depth = writeback.bit_depth
        # Nothing to report here. Whether any pixel comes back on a different
        # index was settled when the document was converted, which is the last
        # moment the original indices existed to be compared against.
    else:
        color_type = choose_color_type(doc, flat)
        if color_type == 3:
            if doc.palette is None:
                raise PngError("indexed document has no palette to encode")
            pixels = flat
            palette_bytes = doc.palette.to_rgb_bytes()
            trns_bytes = doc.palette.to_alpha_bytes()
            bit_depth = doc.save_bit_depth
        else:
            palette_bytes = None
            trns_bytes = None
            bit_depth = 8
            if color_type in (0, 4):
                assert doc.source is not None  # only a greyscale source picks 0/4
                pixels, bit_depth = _narrow_grayscale(
                    flat, color_type, doc.source.bit_depth
                )
            else:
                pixels = flat[:, :, :3] if color_type == 2 else flat
                pixels = np.ascontiguousarray(pixels)

    # Unconditional, unlike the helper's drops: a plain PNG has no frame
    # concept at all, so any animation chunks the source carried go regardless
    # of what colour type, bit depth or palette decision this save made.
    animation_chunks = _animation_chunks(doc)
    chunk_order, ordered_ancillary = _save_consequences(
        doc,
        color_type=color_type,
        bit_depth=bit_depth,
        written_palette=writeback.palette if writeback is not None else doc.palette,
        trns_bytes=trns_bytes,
        frame_arrays=[pixels],
        extra_dropped=INVALIDATED_BY["flattened to a still"] if animation_chunks else (),
    )
    # Still-only: an APNG save writes its markers back rather than losing them.
    if animation_chunks:
        _restate(
            doc, ANIMATION_DROPPED_WARNING.format(chunks=", ".join(animation_chunks))
        )

    return PngImage(
        width=doc.size.w,
        height=doc.size.h,
        bit_depth=bit_depth,
        color_type=color_type,
        pixels=pixels,
        palette=palette_bytes,
        trns=trns_bytes,
        ancillary=ordered_ancillary,
        chunk_order=chunk_order,
        grab=(doc.offsets.x, doc.offsets.y) if doc.offsets is not None else None,
        normalized=doc.source.normalized if doc.source is not None else False,
        warnings=list(doc.warnings),
    )


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` to plain PNG would not carry across. Empty means
    nothing.

    Part of the four-member codec contract (`load`, `save`, `FORMAT_NAME`,
    `losses`), which is mandatory rather than optional precisely so a codec
    cannot claim losslessness by never implementing it. PNG is the one codec
    for which the empty answer is usually the true one, for pixels and
    metadata alike, so it is stated rather than omitted. Flattening a layer
    stack is not listed here: that is a property of the save, not of the
    format, and the window asks about it separately.

    **One case where the answer is not empty is a document that arrived from
    an animated file.** A one-frame APNG still has a single layer in
    this program's model and still carries `acTL` in `doc.source.ancillary`,
    so this is answered by asking what animation chunks the source actually
    carries, never by counting layers: a layer-count gate would let exactly
    that one-frame case drop its animation chunks in silence, which is the
    defect this check exists to close.

    **A one-frame document from a GIF or WebP carries no such chunks**, only
    its delay and loop count, so that case asks `is_animation` instead:
    `ANIMATION_DATA_LOST`.

    **Another is an RGB or greyscale source that has gained alpha**, which
    saves with an alpha channel: `GAINS_ALPHA_WARNINGS`.

    **And an ICC profile the saved samples cannot carry** (`profile_loss_for`):
    a greyscale profile once the image no longer saves greyscale, or an RGB
    one assigned to an image that does.
    """
    drops: list[str] = []
    animation_chunks = _animation_chunks(doc)
    if animation_chunks:
        drops.append(
            ANIMATION_DROPPED_WARNING.format(chunks=", ".join(animation_chunks))
        )
    elif still_drops_timing(doc):
        drops.append(ANIMATION_DATA_LOST)
    gains_alpha = _gains_alpha_warning(doc)
    if gains_alpha is not None:
        drops.append(gains_alpha)
    left_out = profile_loss_for(doc)
    if left_out is not None:
        drops.append(left_out)
    return tuple(drops)


def profile_loss_for(doc: Document, frames: Sequence[Layer] | None = None) -> str | None:
    """`profile_left_out`'s sentence for a save of `doc`, decided as the save
    decides it: `_saves_greyscale` for the colour type, and the source's
    parsed chunks for whether the profile is still the one read. Shared with
    `apng_doc.losses`, which passes its frames when it writes two or more."""
    profile = doc.color_profile
    if profile is None or profile.color_space not in ("GRAY", "RGB"):
        return None
    return profile_left_out(
        profile,
        greyscale=_saves_greyscale(doc, frames),
        as_read=profile == _parsed_profile(doc),
    )


def _parsed_profile(doc: Document) -> ColorProfile | None:
    """The profile `doc`'s source chunks state, or None with no source."""
    if doc.source is None:
        return None
    parsed, _ = profile_from_png_chunks(
        doc.source.ancillary, greyscale=doc.source.color_type in (0, 4)
    )
    return parsed


def load(path: str | os.PathLike) -> Document:
    """Read a PNG file into an editable Document.

    Sniffs for `acTL` first and delegates to the animated-PNG path when it is
    there, because a real APNG in the wild is commonly named `.png` rather
    than `.apng`. The `apng_doc` import is function-local rather than at
    module scope to avoid a real import cycle: `apng_doc` reuses this
    module's slot machinery (`_rebuild_slots` and friends), so a module-scope
    import the other way round would close the loop. Precedent for a
    function-local import to avoid exactly this is `png_codec._decode_via_pillow`.
    """
    path = Path(path)
    data = path.read_bytes()
    if has_animation(read_chunks(data)):
        from daubed.io import apng_doc

        return apng_doc.load(path)
    return document_from_png(decode(data), path=str(path))


def refusal(doc: Document) -> str | None:
    """None: PNG writes any document the model can hold."""
    return None


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to a PNG file, atomically.

    The atomic write itself lives in `io/atomic.py` so every format shares one
    implementation of it: a crash mid-save must leave the previous file exactly
    as it was, and that promise is not one to keep twice.
    """
    with perf_trace.inner_phase("flatten"):
        png = document_to_png(doc)
    with perf_trace.inner_phase("encode"):
        data = encode(png)
    write_bytes(Path(path), data)
