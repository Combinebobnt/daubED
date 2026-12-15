"""Adapting another document's layers so this one can hold them.

Qt-free, the same core/ hard rule as everywhere else in this package. Reuses
`clipboard.adapt` for the colour-kind question rather than re-solving it:
Paste already answers "indexed block into truecolour document" and
"truecolour block into indexed document" the same way an import needs to, and
two implementations of that question would only get a chance to disagree.

**A palette-less lump bypasses that colour question** (`by_index=True`). A
Doom picture, flat or Quake texture opens on an invented grey ramp, and its
bytes are indices into whatever palette is in force, so into an indexed
target they land verbatim: the target's palette is the user's own answer to
"which palette". Matching by colour instead would remap them, even against
the right palette, because a Doom palette holds duplicate colours (one of
them the transparent index) and the first match wins.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daubed.core import clipboard, color_profile
from daubed.core.document import Document
from daubed.core.geometry import Point, Size
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.layer_tree import effectively_visible
from daubed.core.palette import Palette

GROUPS_NOT_IMPORTED = (
    "layer groups are not imported: their layers arrive ungrouped, and a "
    "layer group's opacity and blend mode are not applied"
)


@dataclass(frozen=True)
class ImportPlan:
    """What importing one document's layers into another will take."""

    #: Already in the target's kind, at the target's palette, sized `needed_size`
    #: (or the caller's chosen size, once re-planned at it).
    layers: tuple[Layer, ...]
    #: The smallest canvas size that holds `source`'s layers without clipping.
    needed_size: Size
    #: What landing the layers cost, for the status bar. Empty when nothing
    #: was lost.
    losses: tuple[str, ...]


class ImportRefused(Exception):
    """A by-index source uses an index the target's palette does not have.

    Deliberately not a `convert.ConversionRefused`: converting the target to
    truecolour would not give those indices a colour either, so the window
    must not answer this with its truecolour offer.
    """


def _covered(source: Document, pixels: np.ndarray) -> np.ndarray:
    """Pixels a by-index source actually paints. Read from the palette's
    per-index alpha, never from a single transparent index, so a picture's
    reserved gap index, a fence texture's 255 and a gapless flat are one rule.
    An index past a short palette's end paints nothing, as it displays."""
    return source.palette.opaque_lut[pixels]


def check_by_index(source: Document, target: Document) -> None:
    """Raise `ImportRefused` when any painted pixel of `source` indexes past
    `target`'s palette. Nothing downstream checks index range, so this is the
    only guard before an out-of-range palette lookup."""
    if source.kind is not PixelKind.INDEX8 or target.kind is not PixelKind.INDEX8:
        raise ValueError("a by-index import needs an indexed source and target")
    length = len(target.palette)
    for layer in source.layers:
        painted = layer.pixels[_covered(source, layer.pixels)]
        if painted.size and int(painted.max()) >= length:
            raise ImportRefused(
                f"{layer.name!r} uses palette index {int(painted.max())}, this "
                f"image's palette has {length} entries"
            )


def in_palette_of(source: Document, palette: Palette) -> Palette:
    """`source`'s ramp recoloured by `palette`, index for index, alpha
    included, with the ramp's own gaps kept as gaps. Shows by colour exactly
    what a by-index import into a document on `palette` would have shown,
    for a target converted to truecolour mid-import. Indices past `palette`
    keep their grey: `check_by_index` has already refused any painted one."""
    entries = np.array(source.palette.entries, dtype=np.uint8, copy=True)
    take = min(len(palette), len(entries))
    entries[:take] = palette.entries[:take]
    entries[source.palette.entries[:, 3] == 0, 3] = 0
    return Palette(entries=entries, trns_length=len(entries))


@dataclass(frozen=True)
class ImportProfile:
    """What importing `source` into `target` does about their colour tags."""

    #: Convert the source to sRGB before planning it.
    convert: bool
    #: The status note to show, or None when the two are the same space.
    note: str | None


def profile_on_import(
    source: Document, target: Document, *, convert: bool, by_index: bool = False
) -> ImportProfile:
    """Decide what importing `source` into `target` does about colour tags.

    Nothing is done or said when the two read their numbers in the same space,
    or for a by-index source, whose bytes are indices into the target's own
    palette. Under `convert`, a truecolour source with a convertible tag
    converts into a target that reads as sRGB (a `.daub` source too: an import
    never saves it back). An indexed source never converts, since its
    palette's numbers are the asset, and nor does anything going into a
    non-sRGB target, where sRGB numbers would be as wrong as the stored ones.
    """
    ours, theirs = source.color_profile, target.color_profile
    if by_index or color_profile.same_space(ours, theirs):
        return ImportProfile(False, None)
    if ours is not None and not ours.readable:
        return ImportProfile(False, color_profile.IMPORT_UNREADABLE_NOTE)
    if (
        convert
        and source.kind is PixelKind.RGBA8
        and color_profile.convert_unavailable(ours) is None
        and color_profile.is_srgb_equivalent(theirs)
    ):
        return ImportProfile(
            True, color_profile.IMPORT_CONVERTED_NOTE.format(description=ours.description)
        )
    return ImportProfile(
        False,
        color_profile.IMPORT_KEPT_NOTE.format(
            source=color_profile.space_text(ours), target=color_profile.space_text(theirs)
        ),
    )


def _blank_pixels(target: Document, size: Size) -> np.ndarray:
    """A `size`-shaped buffer filled with `target`'s empty value.

    Raises the same `ValueError` `clipboard.empty_value` raises when an
    indexed target has no transparent index: there is nothing meaningful to
    pad or fill an import's canvas with in that case, and the caller is
    expected to have gated on `Document.can_add_blank_layer()` already.
    """
    empty = clipboard.empty_value(target)
    if target.kind is PixelKind.INDEX8:
        return np.full((size.h, size.w), empty, dtype=np.uint8)
    pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    pixels[:, :] = empty
    return pixels


def plan_import(
    source: Document, target: Document, *, size: Size, by_index: bool = False
) -> ImportPlan:
    """Adapt every layer of `source` into layers `target` can hold, on a
    `size`-shaped canvas.

    Raises `convert.ConversionRefused` when `target` is indexed and a source
    colour has no exact entry in its palette. Raises `ValueError` when
    `target` is indexed and has no transparent index to pad with (see
    `clipboard.empty_value`).

    `by_index=True` is for a source still on a lump's placeholder ramp, into
    an indexed target only (`ValueError` otherwise: the window attaches a real
    palette or skips the source first). Indices land verbatim, never matched
    by colour; pixels at an alpha-0 *source* entry stay the target's empty
    value. Raises `ImportRefused` for an index past the target's palette, and
    reports painted pixels landing on an alpha-0 *target* entry as a loss.
    Both look at the whole source, before any clip to `size`: the refusal is
    all-or-nothing, so it is settled before the canvas-fit question is asked.

    `size` is decided by the caller: pass `target.size` to learn whether the
    source fits at all (via the returned `needed_size`), then re-plan at
    whichever size the destination prompt settles on. `needed_size` does not
    depend on `size`, only on the two documents' own extents.
    """
    if by_index:
        check_by_index(source, target)
    losses = []
    if any(group.opacity != 1.0 or group.blend_mode is not None for group in source.layer_groups):
        losses.append(GROUPS_NOT_IMPORTED)
    layers = []
    for layer in source.layers:
        if by_index:
            covered = _covered(source, layer.pixels)
            adapted = clipboard.PixelBlock(
                pixels=layer.pixels,
                kind=PixelKind.INDEX8,
                origin=Point(0, 0),
                palette=target.palette,
                mask=covered,
            )
            landed = layer.pixels[covered]
            holes = landed[target.palette.entries[landed, 3] == 0]
            if holes.size:
                named = ", ".join(str(int(i)) for i in np.unique(holes))
                losses.append(
                    f"{layer.name!r}: {holes.size} pixel(s) use index {named}, "
                    "which is transparent in this image"
                )
        else:
            block = clipboard.PixelBlock(
                pixels=layer.pixels,
                kind=source.kind,
                origin=Point(0, 0),
                palette=source.palette if source.kind is PixelKind.INDEX8 else None,
            )
            adapted = clipboard.adapt(block, target)
        # No `frame=`: an imported layer is new content, not the source's frame.
        canvas = Layer(
            pixels=_blank_pixels(target, size),
            name=layer.name,
            visible=effectively_visible(source, layer),
        )
        clipboard.stamp(canvas, adapted)
        if target.kind is not PixelKind.INDEX8:
            canvas.opacity = layer.opacity
            canvas.blend_mode = layer.blend_mode
        elif layer.opacity != 1.0 or layer.blend_mode is not BlendMode.NORMAL:
            # validate() requires indexed layers at opacity 1.0/Normal, the
            # same rule `_offer_truecolour_paste`'s docstring already argues
            # for: indexed documents do not blend, so there is nowhere for
            # these two settings to go but lost.
            losses.append(
                f"{layer.name!r}: opacity/blend mode flattened, this document "
                "does not blend"
            )
        layers.append(canvas)

    if source.offsets is not None and source.offsets != Point(0, 0):
        # The *source's* offsets, dropped because they describe a different
        # image: importing brings pixels into a document that already has its
        # own `grAb` origin. A Doom sprite editor losing a sprite offset
        # without saying so is exactly the wrong kind of silent.
        offsets = source.offsets
        losses.append(f"sprite offset ({offsets.x}, {offsets.y}) not carried")

    needed_size = Size(
        max(target.size.w, source.size.w), max(target.size.h, source.size.h)
    )
    return ImportPlan(layers=tuple(layers), needed_size=needed_size, losses=tuple(losses))
