"""Bake an index-to-index table into indexed pixels, keeping coverage.

A Doom COLORMAP row and a ZDoom translation are both one shape: a `uint8[256]`
table sending each palette index to another. `core/palette_view.py` draws
through such a table without changing anything; this module is the
destructive twin, used by Apply Colormap and Apply Translation.

**A pixel keeps its alpha, at every level.** That is the display rule in
`core/palette_view.py` ("alpha from the original index") made permanent, and
it is needed in both directions:

- A *carrier*, an index that renders transparent (an alpha-0 entry, or any
  index past the palette's end, which the display LUTs pad to transparent),
  keeps its own index. Doom's own rows send the usual transparent 247 to 0 or 4,
  so applying a row blindly would paint every hole.
- Any other entry whose target has a *different* alpha is a **landing**: an
  opaque entry sent onto a transparent or partial-alpha one, onto an index
  past the end, or the reverse. Seventeen of Doom's 34 rows send some opaque
  index to 0 and nine send reds to 255, so on a document transparent at 0 a
  plain lookup punches holes by colour proximity alone.

A landing is resolved per table entry, never per pixel, by the guard
`policy`: `"nearest"` redirects the target to the nearest entry carrying the
source's alpha, by the target's RGB (the first exact duplicate when there is
one, so Doom's black 0 becomes its black 247 with no visible change), and
`"leave"` keeps the source index. When no entry carries that alpha, Nearest
leaves it too.

Qt-free, like the rest of `core/`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daubed.core.palette import LUT_SIZE, Palette

#: The guard choices, in the order a picker lists them.
POLICIES = ("nearest", "leave")


@dataclass(frozen=True, eq=False)
class GuardedTable:
    """A table ready to apply.

    `table` is the final read-only `uint8[256]`: carriers map to themselves
    and every landing is already resolved. `landed` is every source index
    whose requested target was a landing, ascending, and `redirects` holds
    `(source, requested, final)` for each of them.
    """

    table: np.ndarray
    landed: tuple[int, ...]
    redirects: tuple[tuple[int, int, int], ...]


def entry_alphas(palette: Palette) -> np.ndarray:
    """`int16[256]`: each index's alpha as drawn, 0 past the palette's end."""
    alphas = np.zeros(LUT_SIZE, dtype=np.int16)
    alphas[: len(palette)] = palette.entries[:, 3]
    return alphas


def guarded_table(palette: Palette, table, policy: str = "nearest") -> GuardedTable:
    """`table` with coverage held, per the module docstring.

    `table` is any 256-entry sequence of indices 0..255. Raises
    `ValueError` for another shape or an unknown `policy`.
    """
    if policy not in POLICIES:
        raise ValueError(f"the landing guard is one of {POLICIES}, not {policy!r}")
    requested = np.asarray(table)
    if requested.shape != (LUT_SIZE,):
        raise ValueError(f"a remap table is {LUT_SIZE} indices, got shape {requested.shape}")
    if requested.size and (requested.min() < 0 or requested.max() > 255):
        raise ValueError("a remap table holds indices from 0 to 255")
    requested = requested.astype(np.int64)
    alphas = entry_alphas(palette)
    rgb = np.zeros((LUT_SIZE, 3), dtype=np.int64)
    rgb[: len(palette)] = palette.entries[:, :3]

    final = requested.copy()
    carriers = alphas == 0
    final[carriers] = np.flatnonzero(carriers)
    landing = ~carriers & (alphas[requested] != alphas)
    landed = tuple(int(i) for i in np.flatnonzero(landing))
    redirects = []
    for source in landed:
        target = int(requested[source])
        chosen = source
        if policy == "nearest":
            found = _nearest_with_alpha(palette, alphas, int(alphas[source]), rgb[target])
            if found is not None:
                chosen = found
        final[source] = chosen
        redirects.append((source, target, chosen))
    result = np.ascontiguousarray(final, dtype=np.uint8)
    result.flags.writeable = False
    return GuardedTable(result, landed, tuple(redirects))


def _nearest_with_alpha(palette, alphas, alpha, rgb) -> int | None:
    """The first index of minimum squared RGB distance among the entries
    whose alpha is `alpha`, or None when there is none."""
    candidates = np.flatnonzero(alphas[: len(palette)] == alpha)
    if candidates.size == 0:
        return None
    colours = palette.entries[candidates, :3].astype(np.int64)
    distance = ((colours - rgb) ** 2).sum(axis=1)
    return int(candidates[int(np.argmin(distance))])


def apply_indices(indices: np.ndarray, guarded: GuardedTable) -> np.ndarray:
    """`indices` sent through the guarded table, as a new `uint8` array.
    Carriers already map to themselves, so a hole stays a hole."""
    return guarded.table[indices]


def landing_count(indices: np.ndarray, guarded: GuardedTable, mask=None) -> int:
    """How many pixels of `indices` (inside `mask`, when given) sit on an
    index whose target was a landing."""
    if not guarded.landed:
        return 0
    hit = np.zeros(LUT_SIZE, dtype=bool)
    hit[list(guarded.landed)] = True
    selected = hit[indices]
    if mask is not None:
        selected &= np.asarray(mask, dtype=bool)
    return int(np.count_nonzero(selected))
