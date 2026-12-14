"""The Scale3x edge-extrapolation rule table, as nine resolved selectors.

Split out from the operation that uses it because it is the piece that has to
be transcribed exactly and tested hardest, and because it is pure array logic
with no document, no history and no options.

The naming is the published one:

    A B C        E0 E1 E2
    D E F   ->   E3 E4 E5
    G H I        E6 E7 E8

`E4` is always `E`. Each of the corners `E0`, `E2`, `E6`, `E8` has a single
condition. Each of the edges `E1`, `E3`, `E5`, `E7` is a disjunction of two
conditions that additionally tests a *corner* pixel (`A`, `C`, `G`, `I`), and
**getting those corner tests wrong is the single most likely transcription
error while being invisible on a plain two-colour staircase**, which is why
the tests carry a shape built to exercise them specifically.

The whole table is gated on `D != F and B != H`: where that fails, every
selector is `E` and the block is flat. That is what makes the rule
conservative, and it is the property the effect built on this depends on: a
flat interior, an isolated pixel and a horizontal or vertical one-pixel line
all leave every selector equal to `E`, so they come back byte-identical rather
than softened. (A 45-degree line does not: beside the line `x == y`, the pixel
at `(1, 0)` has `D == H`, so it moves a ninth of the way toward the line.)

`key` and `limit` loosen what "equal" means without changing what is picked:
the tests run on `key` (alpha alone, say) and allow each channel to differ by
up to `limit` steps, while every selector still resolves to a pixel of the
window itself.

**Nothing here materialises the 3x block.** The caller wants the mean of the
nine, so the nine resolved arrays are the useful form and a 3x expansion would
be about 900 MB of intermediate on a 5000x5000 RGBA document for no gain.

Neighbours are gathered by index remapping with clamp semantics, through
the same `core/geometry.py` helper `ops/kernel.py`'s `EdgeBehaviour.CLAMP`
uses, so this agrees with it rather than having a second opinion about what an
edge is.

Qt-free, like the rest of `core/`.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import clamp_indices


def shift(array: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """`array` sampled at `(x + dx, y + dy)`, clamping at its own edges."""
    height, width = array.shape[0], array.shape[1]
    rows = clamp_indices(np.arange(height) + dy, height)
    cols = clamp_indices(np.arange(width) + dx, width)
    return array[np.ix_(rows, cols)]


def channels_match(first: np.ndarray, second: np.ndarray, limit: int = 0) -> np.ndarray:
    """Whether two pixels count as the same, as an `(h, w)` boolean: every
    channel within `limit` steps of the other's, inclusive.

    At 0 that is plain all-channel equality, kept as its own branch so the
    default path costs what it always did. Above 0 the difference is taken in
    a signed type, since `uint8` subtraction wraps and would put 0 one step
    from 255.
    """
    if limit <= 0:
        return np.all(first == second, axis=2)
    difference = np.abs(first.astype(np.int16) - second.astype(np.int16))
    return np.all(difference <= limit, axis=2)


def scale3x_selectors(
    window: np.ndarray, *, key: np.ndarray | None = None, limit: int = 0
) -> tuple[np.ndarray, ...]:
    """The nine `(h, w, C)` arrays `E0..E8`, each already resolved to either
    the centre pixel or the neighbour the rule chooses.

    `key` is what the equality tests run on, `window` itself by default; it
    must have `window`'s height and width but may carry fewer channels (alpha
    alone, to test only the silhouette). Two pixels of `key` count as the same
    when every channel is within `limit` steps (`channels_match`). The
    selectors always resolve to pixels of `window`, whatever `key` is.

    The handful of equality comparisons that drive every rule are computed
    once into named booleans and reused, since the same four equalities and
    four corner inequalities appear across all nine.
    """
    centre = window
    b = shift(window, 0, -1)
    d = shift(window, -1, 0)
    f = shift(window, 1, 0)
    h = shift(window, 0, 1)

    if key is None:
        k_centre, k_b, k_d, k_f, k_h = centre, b, d, f, h
    else:
        k_centre = key
        k_b = shift(key, 0, -1)
        k_d = shift(key, -1, 0)
        k_f = shift(key, 1, 0)
        k_h = shift(key, 0, 1)
    source = window if key is None else key
    k_a = shift(source, -1, -1)
    k_c = shift(source, 1, -1)
    k_g = shift(source, -1, 1)
    k_i = shift(source, 1, 1)

    def same(first, second):
        return channels_match(first, second, limit)

    d_eq_b = same(k_d, k_b)
    b_eq_f = same(k_b, k_f)
    d_eq_h = same(k_d, k_h)
    f_eq_h = same(k_f, k_h)

    e_ne_a = ~same(k_centre, k_a)
    e_ne_c = ~same(k_centre, k_c)
    e_ne_g = ~same(k_centre, k_g)
    e_ne_i = ~same(k_centre, k_i)

    # The outer guard. Without it the rule would fire inside a flat run and
    # the effect would become an ordinary blur.
    active = (~same(k_d, k_f)) & (~same(k_b, k_h))

    def pick(condition: np.ndarray, chosen: np.ndarray) -> np.ndarray:
        return np.where((active & condition)[:, :, None], chosen, centre)

    return (
        pick(d_eq_b, d),
        pick((d_eq_b & e_ne_c) | (b_eq_f & e_ne_a), b),
        pick(b_eq_f, f),
        pick((d_eq_b & e_ne_g) | (d_eq_h & e_ne_a), d),
        centre,
        pick((b_eq_f & e_ne_i) | (f_eq_h & e_ne_c), f),
        pick(d_eq_h, d),
        pick((d_eq_h & e_ne_i) | (f_eq_h & e_ne_g), h),
        pick(f_eq_h, f),
    )


__all__ = ["channels_match", "scale3x_selectors", "shift"]
