"""Make an independent truecolour image from the source's saved composite."""

from daubed.core.document import Document, save_flatten
from daubed.core.layer import Layer, PixelKind


def flattened_truecolour_copy(source: Document, *, layer_name: str) -> Document:
    """Copy only the saved pixels, not the selection, offsets or provenance.

    Use the straight palette lookup after indexed flattening: a partial tRNS
    entry is height at partial coverage, not opaque colour or a hole.
    """
    pixels = save_flatten(source)
    if source.kind is PixelKind.INDEX8:
        pixels = source.palette.lut_straight[pixels]
    return Document(source.size, PixelKind.RGBA8, [Layer(pixels, layer_name)])
