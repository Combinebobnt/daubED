"""The Document <-> JPEG bridge.

Import/export-door tier per `AGENTS.md`'s Testing section, not the corpus
round-trip discipline PNG and BMP get: synthetic fixtures and a handful of
sanity checks, since no JPEG can hold this project's central invariants
(indices, alpha, exact colour) at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import jpeg_doc
from tests import timing_fixtures as tf

SIZE = Size(4, 3)


def rgba_doc(alpha: int = 255) -> Document:
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, :, 0] = 200
    pixels[:, :, 1] = 100
    pixels[:, :, 3] = alpha
    return Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Background")],
    )


def indexed_doc() -> Document:
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[0] = (10, 20, 30, 255)
    entries[1] = (200, 100, 50, 255)
    entries[2] = (0, 0, 0, 0)
    entries[3] = (255, 255, 255, 255)
    palette = Palette(entries=entries, trns_length=4)
    pixels = np.full((SIZE.h, SIZE.w), 1, dtype=np.uint8)
    pixels[0, 0] = 2  # the transparent index, so the fixture actually uses it
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
    )


# ----------------------------------------------------------------------
# losses(): unconditionally non-empty, unlike BMP's document-dependent report
# ----------------------------------------------------------------------


def test_losses_is_never_empty_for_a_fully_opaque_truecolour_document():
    """The property `test_every_codec_implements_the_whole_contract` in
    `test_formats.py` cannot pin on its own: BMP and PNG can both answer `()`
    for the right document, and JPEG never can, for any document."""
    assert jpeg_doc.losses(rgba_doc(alpha=255)) != ()


def test_losses_names_the_index_loss_only_for_an_indexed_document():
    assert jpeg_doc.INDEX_LOST in jpeg_doc.losses(indexed_doc())
    assert jpeg_doc.INDEX_LOST not in jpeg_doc.losses(rgba_doc())


def test_losses_always_names_the_lossy_and_alpha_drops():
    for doc in (rgba_doc(alpha=255), rgba_doc(alpha=0), indexed_doc()):
        drops = jpeg_doc.losses(doc)
        assert jpeg_doc.LOSSY_LOST in drops
        assert jpeg_doc.ALPHA_LOST in drops


# ----------------------------------------------------------------------
# Save -> load
# ----------------------------------------------------------------------


def test_a_saved_and_reloaded_jpeg_is_truecolour_single_layer_and_opaque(tmp_path):
    path = tmp_path / "sprite.jpg"
    jpeg_doc.save(rgba_doc(), path)
    reloaded = jpeg_doc.load(path)

    assert reloaded.kind is PixelKind.RGBA8
    assert reloaded.palette is None
    assert len(reloaded.layers) == 1
    assert reloaded.size == SIZE
    assert (reloaded.layers[0].pixels[:, :, 3] == 255).all()


def test_an_indexed_document_saves_through_its_flattened_colours(tmp_path):
    """No palette survives, but the pixels it names do, approximately: JPEG
    is lossy, so this checks the colour is close, not exact."""
    path = tmp_path / "sprite.jpg"
    doc = indexed_doc()
    jpeg_doc.save(doc, path, quality=100)
    reloaded = jpeg_doc.load(path)

    # Index 1 (200, 100, 50) covers most of the fixture; a high-quality save
    # should keep it recognisably close.
    sample = reloaded.layers[0].pixels[1, 1, :3].astype(int)
    assert abs(int(sample[0]) - 200) < 30
    assert abs(int(sample[1]) - 100) < 30
    assert abs(int(sample[2]) - 50) < 30


def test_a_fully_transparent_pixel_keeps_its_colour_but_not_its_transparency(tmp_path):
    """`losses()`'s `ALPHA_LOST` sentence names this exactly: dropping the
    alpha channel leaves whatever colour was underneath, not a fixed
    replacement, since JPEG just never writes the fourth channel of the same
    flattened buffer every other format's save reads."""
    path = tmp_path / "sprite.jpg"
    jpeg_doc.save(rgba_doc(alpha=0), path, quality=100)
    reloaded = jpeg_doc.load(path)

    pixel = reloaded.layers[0].pixels[1, 1, :3].astype(int)
    assert abs(pixel[0] - 200) < 10
    assert abs(pixel[1] - 100) < 10
    assert abs(pixel[2] - 0) < 10


def test_jpg_and_jpeg_extensions_round_trip_the_same_way(tmp_path):
    for name in ("sprite.jpg", "sprite.jpeg"):
        path = tmp_path / name
        jpeg_doc.save(rgba_doc(), path)
        assert jpeg_doc.load(path) is not None


# ----------------------------------------------------------------------
# Quality: the one save-time choice this codec accepts
# ----------------------------------------------------------------------


def test_a_higher_quality_produces_a_larger_file(tmp_path):
    """Discriminating control for the quality kwarg actually reaching Pillow:
    reverting `save` to ignore `quality` and always encode at the default
    leaves this failing, since both paths would then produce the same size."""
    low = tmp_path / "low.jpg"
    high = tmp_path / "high.jpg"
    doc = indexed_doc()
    jpeg_doc.save(doc, low, quality=1)
    jpeg_doc.save(doc, high, quality=100)

    assert high.stat().st_size > low.stat().st_size


def test_quality_defaults_to_95_not_pillows_own_75(tmp_path):
    default_path = tmp_path / "default.jpg"
    explicit_path = tmp_path / "explicit.jpg"
    doc = indexed_doc()
    jpeg_doc.save(doc, default_path)
    jpeg_doc.save(doc, explicit_path, quality=jpeg_doc.DEFAULT_QUALITY)

    assert jpeg_doc.DEFAULT_QUALITY == 95
    assert default_path.stat().st_size == explicit_path.stat().st_size


@pytest.mark.parametrize("quality", [0, 101, -5, 1000])
def test_an_out_of_range_quality_is_clamped_rather_than_raising(tmp_path, quality):
    path = tmp_path / "sprite.jpg"
    jpeg_doc.save(rgba_doc(), path, quality=quality)
    assert jpeg_doc.load(path) is not None


def test_a_one_layer_animation_names_the_timing_a_jpeg_drops(tmp_path):
    """A JPEG has no frames, so one layer's delay or loop count is lost and
    said so, a one-frame APNG's included; a stack and a still GIF's loop 1
    are not.

    Revert: drop the `still_timing_loss` append from `jpeg_doc.losses`.
    The delay case comes back without it.
    """
    tf.check_still_timing(jpeg_doc.losses, tmp_path, names_source_chunks=False)
