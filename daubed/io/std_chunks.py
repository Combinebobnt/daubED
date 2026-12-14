"""Spec-defined PNG chunks whose payloads name palette indices: bKGD and hIST.

A sibling of `io/ext_chunks.py` rather than part of it, because that module
scopes itself to chunks the PNG spec does *not* define and both of these are
spec chunks. Not in `io/png_chunks.py` either: that is a pure container
reader/writer whose only chunk-name knowledge is which types are critical, for
the CRC policy.

A palette *reorder* is the one palette edit where these two have an exact
answer instead of needing to be dropped. A permutation preserves the colour
multiset and the old-to-new index mapping is known, so bKGD's one byte can be
remapped and hIST's table permuted. A same-length recolour in place needs no
rewrite at all, since every index keeps its number; any other palette edit
changes what an index means, and there is no honest rewrite for that.

**Every helper returns `None` on a payload it cannot validate, and never pads,
truncates or coerces.** A malformed payload is a file's own oddity to preserve
or drop, not one to silently correct into something that looks well-formed.

**tRNS is deliberately absent** even though it is the third chunk the palette
edit invalidates. It is not a carried ancillary payload at all: the writer
regenerates it from the live palette on every save, so it is already correct
after a reorder. A version of this module that walked `source.ancillary`
looking for it would look right and silently never fire.

**Scope: index alignment, not counts.** Permuting hIST keeps its entries
against the palette entries they were always about. It does not make the
histogram agree with the pixels, which any ordinary paint edit already
invalidates and nothing drops it for today.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

BKGD_CHUNK_TYPE = "bKGD"
HIST_CHUNK_TYPE = "hIST"

#: The two this module can rewrite, in the order a caller should not depend on.
PALETTE_INDEXED_CHUNKS = (BKGD_CHUNK_TYPE, HIST_CHUNK_TYPE)


def remap_indexed_bkgd(data: bytes, lut: np.ndarray) -> bytes | None:
    """bKGD's one-byte indexed form, remapped through `lut`. `None` otherwise.

    Only the indexed form is handled, and the length check is what refuses the
    rest: bKGD is 2 bytes for greyscale and 6 for truecolour, both of which
    belong to colour types that carry no palette and so cannot reach a palette
    reorder at all. A file that declares colour type 3 and carries one of the
    other forms is malformed; it is dropped rather than reinterpreted.

    `lut` is `palette_reorder.index_lut`'s 256-wide table, whose `np.arange`
    seeding is exactly what passes a bKGD index past the end of a short PLTE
    through unchanged.
    """
    if len(data) != 1:
        return None
    return bytes((int(lut[data[0]]),))


def permute_hist(data: bytes, order, entries: int) -> bytes | None:
    """hIST's uint16-per-entry table, permuted by `order`. `None` otherwise.

    `new[i] = old[order[i]]`, the same direction `permuted_palette` moves the
    entries themselves, so the table stays aligned with the palette it
    describes.

    The length gate is not optional: hIST is defined as exactly one big-endian
    uint16 per PLTE entry, so a payload of any other length does not describe
    this palette and cannot be permuted into one that does.
    """
    order = np.asarray(order, dtype=np.intp)
    if len(order) != entries or len(data) != 2 * entries:
        return None
    table = np.frombuffer(data, dtype=">u2")
    return np.ascontiguousarray(table[order], dtype=">u2").tobytes()


def remap_palette_chunks(
    ancillary: Sequence[tuple[str, bytes]],
    *,
    lut: np.ndarray,
    order,
    entries: int,
) -> tuple[tuple[tuple[str, bytes], ...], frozenset[str]]:
    """Rewrite bKGD and hIST for a palette reordered by `order`.

    Returns the new ancillary sequence plus the chunk types that could not be
    rewritten, for the caller to fold into its own dropped set.

    **Granularity is per type, not all-or-nothing**: a malformed hIST drops
    hIST while a valid bKGD in the same file is still remapped, which the
    caller's name-keyed dropped set expresses for free. If any instance of a
    type fails, that type is dropped whole: a file carrying two chunks of one
    type is already malformed per spec, and keeping one of the pair would be
    inventing an answer about which one counted.
    """
    failed = {
        name
        for name, data in ancillary
        if name in PALETTE_INDEXED_CHUNKS
        and _rewrite(name, data, lut, order, entries) is None
    }
    rewritten = tuple(
        (name, _rewrite(name, data, lut, order, entries))
        if name in PALETTE_INDEXED_CHUNKS and name not in failed
        else (name, data)
        for name, data in ancillary
    )
    return rewritten, frozenset(failed)


def _rewrite(name: str, data: bytes, lut, order, entries: int) -> bytes | None:
    if name == BKGD_CHUNK_TYPE:
        return remap_indexed_bkgd(data, lut)
    return permute_hist(data, order, entries)
