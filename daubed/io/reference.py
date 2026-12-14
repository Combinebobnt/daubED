"""Load a reference image: any readable file, flattened to one RGBA buffer.

A reference is shown beside or under the canvas and never joins a document,
so all it keeps is straight-alpha RGBA pixels. An animation keeps only its
first frame: the GIF and APNG loaders make every frame a visible full-canvas
layer, so flattening one would stack all its frames into one picture.
"""

from __future__ import annotations

import os

import numpy as np

from daubed.core.derived import flattened_truecolour_copy
from daubed.core.frames import frame_sequence, is_animation
from daubed.core.layer import PixelKind
from daubed.io.formats import load_any


def reference_pixels(doc) -> np.ndarray:
    """`doc` as one `(h, w, 4)` uint8 straight-alpha buffer."""
    if is_animation(doc):
        sequence = frame_sequence(doc)
        if sequence:
            pixels = doc.layers[sequence[0]].pixels
            if doc.kind is PixelKind.INDEX8:
                pixels = doc.palette.lut_straight[pixels]
            return np.ascontiguousarray(pixels, dtype=np.uint8)
    return flattened_truecolour_copy(doc, layer_name="Reference").layers[0].pixels


def load_reference(path: str | os.PathLike) -> np.ndarray:
    """Read `path` through its codec, with no load options asked for."""
    return reference_pixels(load_any(path))
