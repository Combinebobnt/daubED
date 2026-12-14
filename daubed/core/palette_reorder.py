"""Apply a palette ordering for real: permute the colour table and rewrite
every pixel's index so the image on screen does not move.

The mode-to-order half lives in `core/palette_sort.py`, which is display-only
and moves nothing. This module is the destructive sibling: it consumes an
order and prepares the document edit that bakes it in. Splitting them that
way is the point, since sorting the view and sorting the file are different
features and only one of them belongs on the undo stack.

Nothing here mutates. `Document.validate()` requires every layer's kind to
match the document's and an indexed document to carry a palette, so a document
caught halfway between the old and the new palette is invalid rather than
merely odd. The caller swaps the layers and the scalars in one recorded step,
the same arrangement `core/convert.py` already uses for a colour-kind change.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from daubed.core.history.structural import DocumentScalars
from daubed.core.layer import Layer
from daubed.core.palette import LUT_SIZE, Palette
from daubed.core.palette_sort import inverse_order

RENUMBERED_WARNING = (
    "Every pixel was renumbered: the image is unchanged, the saved bytes are not."
)


@dataclass(frozen=True)
class Reorder:
    """A prepared reorder: the replacement layers and the document scalars.

    Returned as pieces rather than as a new `Document`, for the reason
    `core/convert.Conversion` states: the document being edited has to
    survive, since its undo stack, its clean pointer and every history item
    resolving a layer by uid all live on the object the user is editing.
    """

    layers: list[Layer]
    scalars: DocumentScalars
    warnings: tuple[str, ...] = ()


def index_lut(order) -> np.ndarray:
    """`(256,) uint8` mapping an old palette index to its new one.

    Seeded with `np.arange` and only `[:n]` overwritten, because a layer's
    uint8 pixels may legally hold an index past the end of a short PLTE: real
    files often have a PLTE shorter than 256 entries, and `Palette`'s own
    display LUTs are padded to a full 256 for exactly that case. A zero-filled
    seed would collapse every stray index onto entry 0, turning a preserved
    oddity into visible corruption.
    """
    order = np.asarray(order, dtype=np.intp)
    lut = np.arange(LUT_SIZE, dtype=np.uint8)
    lut[: len(order)] = inverse_order(order).astype(np.uint8)
    return lut


def permuted_palette(palette: Palette, order) -> Palette:
    """The palette with its entries in `order`, tRNS length recomputed.

    Recomputing `trns_length` is the highest-risk detail here, not a tidy-up:
    `to_alpha_bytes` slices `entries[:trns_length, 3]`, so carrying the old
    length across a permutation silently drops the alpha of any non-opaque
    entry that moved past it. Correct in memory, wrong in the file, invisible
    in the app, and it is the transparent-goes-opaque failure this program
    exists to prevent.

    The rule is `with_entries`' rule rather than a second one: extend to cover
    the last non-opaque entry, and answer `None` when none is non-opaque. A
    permutation preserves the alpha multiset, so all-opaque afterwards means
    all-opaque before, and the `None` answer is what `with_entries` already
    gives that same palette today. A tRNS table whose entries are all opaque
    says nothing a missing table does not, so writers leave it out and real
    files practically never reach that branch by this path.
    """
    order = np.asarray(order, dtype=np.intp)
    if len(order) != len(palette):
        raise ValueError(
            f"order has {len(order)} positions for a palette of {len(palette)}"
        )
    entries = np.ascontiguousarray(palette.entries[order], dtype=np.uint8)

    non_opaque = np.flatnonzero(entries[:, 3] != 255)
    if non_opaque.size == 0:
        trns_length = None
    else:
        trns_length = max(palette.trns_length or 0, int(non_opaque[-1]) + 1)
    return Palette(entries=entries, trns_length=trns_length)


def reorder(document, order) -> Reorder | None:
    """Prepare the edit that puts `document`'s palette into `order`.

    `None` for an identity order, so the caller records nothing rather than an
    empty history item. That check doubles as the duplicate-colour guard: a
    palette with two byte-equal entries can permute to a byte-identical
    palette, but `sort_order` breaks ties on the palette index, so byte-equal
    entries keep their relative order and a byte-identical result therefore
    means the permutation was the identity.
    """
    if document.palette is None:
        raise ValueError("only an indexed document has a palette to reorder")

    order = np.asarray(order, dtype=np.intp)
    if np.array_equal(order, np.arange(len(order), dtype=np.intp)):
        return None

    palette = permuted_palette(document.palette, order)
    lut = index_lut(order)
    layers = [layer.replacement(lut[layer.pixels], keep_uid=True) for layer in document.layers]

    warnings = [RENUMBERED_WARNING]
    before = document.palette.trns_length
    after = palette.trns_length
    if before is not None and after is not None and after > before:
        warnings.append(
            f"The transparency table grew from {before} to {after} entries."
        )
    elif before is None and after is not None:
        warnings.append(f"A transparency table of {after} entries was added.")

    previous = document.palette_order_since_load
    if (
        document.source is not None
        and document.source.loaded_palette is not None
        and previous is not None
        and len(previous) != len(order)
    ):
        # A palette replacement broke the mapping. Keep the old hint for undo.
        source_order = None
    else:
        source_order = composed_order(previous, order)

    return Reorder(
        layers=layers,
        # Through `of()` rather than by naming three fields: `DocumentScalars`
        # has no field defaults, so every field it grows would otherwise be a
        # `TypeError` here rather than a value carried through untouched.
        # The save bit depth is deliberately among those carried unchanged:
        # `depth_for` needs `max_index < 2**depth` and `entries <= 2**depth`,
        # and a permutation moves neither the entry count nor the largest
        # index that can appear.
        scalars=dataclasses.replace(
            DocumentScalars.of(document),
            palette=palette,
            palette_order_since_load=source_order,
        ),
        warnings=tuple(warnings),
    )


def composed_order(previous, order) -> tuple[int, ...]:
    """`previous` followed by `order`, treating `None` as the identity.

    The carried order is the one taking the palette a document was *loaded*
    with to the palette it holds now, so a second reorder composes onto the
    first rather than replacing it.

    **`None` means "not reordered since load", so it composes as the
    identity.** Nothing seeds the field at load time, so propagating `None`
    instead would make the very first reorder produce `None` and the save-time
    remap could never fire at all. That is safe to do here only because the
    order is a candidate rather than an authority: the save path re-derives
    the permuted palette from it and compares against what it is about to
    write, so an order that does not actually describe the document falls back
    to dropping the affected chunks. Composing optimistically therefore cannot
    write a wrong byte, it can only offer one that gets refused.
    """
    order = np.asarray(order, dtype=np.intp)
    if previous is None:
        return tuple(int(position) for position in order)
    return tuple(int(previous[position]) for position in order)
