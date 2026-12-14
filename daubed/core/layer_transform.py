"""One layer's flip, turn or wrapped offset, as a value that knows its inverse.

The per-layer siblings of `geom_ops`' whole-image flip, rotate and offset.
Those build replacement layers with new uids and travel with the document's
size, sprite offset and selection, because every layer changes at once. A
single layer changes none of that: the canvas is shared, so its size stays,
and the sprite offset and the selection belong to the image rather than to
any one layer, so they stay put too.

**Every transform here is a permutation of the layer's cells**, so undoing
one needs no stored pixels at all, only the inverse permutation. That is what
lets `LayerTransformItem` cost nothing and keep the layer's uid: a flip is
its own inverse, so is a half turn, a quarter turn's inverse is the opposite
quarter turn, and a wrapped offset's is the same offset negated.

**A quarter turn needs a square layer.** Turning a 128x64 layer gives a 64x128
one, which no longer fits a canvas every other layer still shares. Clipping
would discard pixels and growing the canvas is a whole-image edit, so
`applied` refuses rather than picking either.

**Every result is `np.ascontiguousarray`'d**, `geom_ops`' own rule: `np.flip`
and `np.rot90` return negative-strided views that keep the original alive
and slow every later composite, and `Layer` does not check contiguity.

numpy only, and a leaf: `core/document.py` imports it, so nothing here may
import the document back.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from daubed.core.geometry import Size


class TransformKind(Enum):
    FLIP_H = "flip_h"
    FLIP_V = "flip_v"
    ROTATE_180 = "rotate_180"
    ROTATE_CW = "rotate_cw"
    ROTATE_CCW = "rotate_ccw"
    ROLL = "roll"


#: The two kinds that swap a layer's width and height, so only fit a square.
QUARTER_TURNS = frozenset({TransformKind.ROTATE_CW, TransformKind.ROTATE_CCW})

_INVERSE_KIND = {
    TransformKind.FLIP_H: TransformKind.FLIP_H,
    TransformKind.FLIP_V: TransformKind.FLIP_V,
    TransformKind.ROTATE_180: TransformKind.ROTATE_180,
    TransformKind.ROTATE_CW: TransformKind.ROTATE_CCW,
    TransformKind.ROTATE_CCW: TransformKind.ROTATE_CW,
    TransformKind.ROLL: TransformKind.ROLL,
}


@dataclass(frozen=True)
class LayerTransform:
    """A flip, a turn, or a wrapped offset by `(dx, dy)` for `ROLL`.

    `dx` and `dy` mean something only for `ROLL`, and any other kind
    carrying them is refused rather than ignored, so two equal-looking
    transforms cannot compare unequal over a field neither reads.
    """

    kind: TransformKind
    dx: int = 0
    dy: int = 0

    def __post_init__(self) -> None:
        if self.kind is not TransformKind.ROLL and (self.dx or self.dy):
            raise ValueError(f"only a roll carries an offset, not {self.kind.value}")

    @classmethod
    def roll(cls, dx: int, dy: int) -> LayerTransform:
        return cls(TransformKind.ROLL, int(dx), int(dy))

    @property
    def is_quarter_turn(self) -> bool:
        return self.kind in QUARTER_TURNS

    def inverse(self) -> LayerTransform:
        """The transform that puts every cell back where it was."""
        if self.kind is TransformKind.ROLL:
            return LayerTransform.roll(-self.dx, -self.dy)
        return LayerTransform(_INVERSE_KIND[self.kind])

    def is_identity(self, size: Size) -> bool:
        """Whether this moves no cell on a `size` canvas: only a roll by
        whole canvases. A flip always moves something worth recording, the
        same reason `geom_ops.flipped` has no no-op guard."""
        return (
            self.kind is TransformKind.ROLL
            and self.dx % size.w == 0
            and self.dy % size.h == 0
        )

    def applied(self, pixels: np.ndarray) -> np.ndarray:
        """A new, C-contiguous array holding `pixels` transformed.

        Works on indexed `(h, w)` and RGBA `(h, w, 4)` arrays alike, since
        every primitive here acts on the first two axes only. Raises
        `ValueError` for a quarter turn of a non-square array.
        """
        kind = self.kind
        if kind in QUARTER_TURNS and pixels.shape[0] != pixels.shape[1]:
            raise ValueError(
                f"a quarter turn needs a square layer, not "
                f"{pixels.shape[1]}x{pixels.shape[0]}"
            )
        if kind is TransformKind.FLIP_H:
            result = np.flip(pixels, axis=1)
        elif kind is TransformKind.FLIP_V:
            result = np.flip(pixels, axis=0)
        elif kind is TransformKind.ROTATE_180:
            result = np.rot90(pixels, k=2)
        elif kind is TransformKind.ROTATE_CW:
            result = np.rot90(pixels, k=-1)
        elif kind is TransformKind.ROTATE_CCW:
            result = np.rot90(pixels, k=1)
        else:
            result = np.roll(pixels, (self.dy, self.dx), axis=(0, 1))
        return np.ascontiguousarray(result)


__all__ = ["QUARTER_TURNS", "LayerTransform", "TransformKind"]
