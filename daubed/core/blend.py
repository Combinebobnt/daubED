"""The separable blend functions: B(Cb, Cs), and nothing else.

Separable means each channel is blended independently of the other two, which
is what makes these eleven a set: they are exactly the modes that need no
whole-triple hue, saturation or luminosity helper. The four non-separable W3C
modes are deliberately absent rather than unfinished.

**Blending happens in sRGB, on stored values, with no linearisation.** That is
what CSS, SVG, PNG and every editor these names come from do. A linear-light
variant is arguably better arithmetic and would produce a different picture
from every other program opening the same file, which for a program whose
premise is not silently rewriting files is the wrong trade.

This module holds only B. Compositing (what to do with B's result, layer
opacity, and the backdrop's alpha) lives in flatten.py, because that is the
single definition of what a stack of layers means and this is one term inside
it.

Import discipline: numpy and core.layer, nothing else. Asserted by the tests
rather than left to convention, for the same reason flatten.py's is: it keeps
the fidelity suite runnable headless.
"""

from __future__ import annotations

import numpy as np

from daubed.core.layer import BlendMode


def _normal(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """The identity. Returns a copy rather than `cs` itself, so no caller can
    discover that one mode aliases its input and the other eleven do not."""
    return cs.copy()


def _multiply(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return cb * cs


def _screen(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return cb + cs - cb * cs


def _hard_light(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """Multiply below Cs = 0.5, screen above it."""
    return np.where(cs <= 0.5, cb * (2.0 * cs), _screen(cb, 2.0 * cs - 1.0))


def _overlay(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """Hard light **with the arguments swapped**: overlay branches on the
    backdrop where hard light branches on the source.

    Written this way round on purpose, rather than as a second copy of the
    piecewise body: the swap is the whole difference between the two modes, and
    spelling it out is what makes getting it backwards visible here instead of
    only on screen. It is invisible wherever the two layers are identical,
    which is the easiest stack to build by hand.
    """
    return _hard_light(cs, cb)


def _darken(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return np.minimum(cb, cs)


def _lighten(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return np.maximum(cb, cs)


#: Half of one uint8 step. A backdrop channel closer than this to 0 (dodge) or
#: 1 (burn) counts as exactly 0 or 1: see `_color_dodge`.
EDGE_SNAP = 0.5 / 255.0


def _color_dodge(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """min(1, Cb / (1 - Cs)), with Cb = 0 giving 0 and Cs = 1 giving 1.

    The division is guarded by `where=` rather than masked afterwards, so the
    divide-by-zero is never evaluated at all. Masking after the fact still
    computes the invalid value first, and numpy warns about it.

    Order matters: Cb = 0 wins over Cs = 1, so at both together the answer is
    0, not 1.

    **"Cb = 0" means Cb rounds to 0 as a uint8, not Cb is exactly 0.** At Cs = 1
    the result jumps from 0 to 1 on that test, and a composite lands a hair
    above 0 all the time: a Burn to black over a backdrop at 0.999 opacity
    leaves 1e-8 of its own colour. Tested exactly, that invisible residue turns
    a black backdrop white, and float32 and float64 disagree on which side of
    zero it is (display 0 against 235 in the same stack). Snapping at half a
    step matches what an 8-bit editor sees and moves the jump off the point
    composites converge on. Burn mirrors it at 1.
    """
    out = np.zeros(np.broadcast(cb, cs).shape, dtype=np.float64)
    denominator = 1.0 - cs
    np.divide(cb, denominator, out=out, where=denominator > 0.0)
    np.minimum(out, 1.0, out=out)
    out = np.where(cs >= 1.0, 1.0, out)
    return np.where(cb < EDGE_SNAP, 0.0, out)


def _color_burn(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """1 - min(1, (1 - Cb) / Cs), with Cb = 1 giving 1 and Cs = 0 giving 0.

    Cb = 1 wins over Cs = 0, mirroring dodge, and "Cb = 1" is snapped at half
    a step the same way.
    """
    ratio = np.zeros(np.broadcast(cb, cs).shape, dtype=np.float64)
    np.divide(1.0 - cb, cs, out=ratio, where=cs > 0.0)
    out = 1.0 - np.minimum(ratio, 1.0)
    out = np.where(cs <= 0.0, 0.0, out)
    return np.where(cb > 1.0 - EDGE_SNAP, 1.0, out)


def _soft_light(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """Piecewise **twice**: on Cs at 0.5, and on Cb at 0.25 inside D(Cb).

    The inner branch is the one that gets dropped, because the outer one alone
    produces a picture that looks broadly right. Note neither boundary is
    reachable through a uint8 layer (0.5 is 127.5/255 and 0.25 is 63.75/255),
    so they are covered by tests calling this module directly, not by tests
    driving a stack.
    """
    # cb is a straight colour in 0..1, so the root is always real; the maximum
    # only stops a float-noise negative from becoming a nan.
    d = np.where(
        cb <= 0.25,
        ((16.0 * cb - 12.0) * cb + 4.0) * cb,
        np.sqrt(np.maximum(cb, 0.0)),
    )
    return np.where(
        cs <= 0.5,
        cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb),
        cb + (2.0 * cs - 1.0) * (d - cb),
    )


def _difference(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return np.abs(cb - cs)


def _exclusion(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    return cb + cs - 2.0 * cb * cs


#: Every mode `BlendMode` declares. Total over the enum on purpose: a mode
#: added there and forgotten here should fail loudly at the lookup, and a test
#: can assert the two sets match rather than trusting that they do.
_SEPARABLE = {
    BlendMode.NORMAL: _normal,
    BlendMode.MULTIPLY: _multiply,
    BlendMode.SCREEN: _screen,
    BlendMode.OVERLAY: _overlay,
    BlendMode.DARKEN: _darken,
    BlendMode.LIGHTEN: _lighten,
    BlendMode.COLOR_DODGE: _color_dodge,
    BlendMode.COLOR_BURN: _color_burn,
    BlendMode.HARD_LIGHT: _hard_light,
    BlendMode.SOFT_LIGHT: _soft_light,
    BlendMode.DIFFERENCE: _difference,
    BlendMode.EXCLUSION: _exclusion,
}


def blend_separable(
    mode: BlendMode, cb: np.ndarray, cs: np.ndarray
) -> np.ndarray:
    """B(Cb, Cs) for `mode`, elementwise.

    `cb` and `cs` are float64 **straight** (not premultiplied) colour in 0..1,
    any matching shape. Alpha is not an input: B is a function of colour alone,
    and everything alpha does happens around it in flatten.py.
    """
    try:
        function = _SEPARABLE[mode]
    except KeyError:
        raise ValueError(f"{mode!r} is not a separable blend mode") from None
    return function(cb, cs)
