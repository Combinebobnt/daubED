"""The Document <-> AVIF bridge.

Import/export-door tier per `AGENTS.md`'s Testing section: synthetic fixtures
and a manual sanity check, no corpus leg. Unlike WebP, nothing here is
bit-exact, since Pillow's AVIF writer has no lossless mode, so colour is
checked against a tolerance and only alpha is compared exactly.
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import avif_doc
from tests import codec_probes
from tests import timing_fixtures as tf

#: Saturated colours, so a chroma change every block is AV1's hardest case.
COLOURS = np.array(
    [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
        (0, 0, 128), (255, 128, 0), (128, 0, 255), (20, 20, 20),
    ],
    dtype=np.uint8,
)  # fmt: skip

#: Measured 2 at the default quality with 4:4:4, and 194 with Pillow's
#: default 4:2:0 on this same fixture.
HARD_EDGE_TOLERANCE = 4


def blocky_indices(seed: int = 1) -> np.ndarray:
    """16x16 random picks from `COLOURS` upscaled to 32x32 in 2px blocks:
    small enough to be quick, large enough for AV1 to code it normally."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, len(COLOURS), (16, 16)).repeat(2, 0).repeat(2, 1)


def hard_edged_doc() -> Document:
    """A sprite-like image: hard colour edges on a transparent border, with a
    128 partial-alpha band so alpha exactness covers more than 0 and 255."""
    rgb = COLOURS[blocky_indices()]
    alpha = np.full((32, 32), 255, dtype=np.uint8)
    alpha[:4] = 0
    alpha[:, :4] = 0
    alpha[-4:, 4:] = 128
    pixels = np.dstack([rgb, alpha])
    return Document(
        size=Size(32, 32),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Background")],
    )


def indexed_doc() -> Document:
    """Transparent index 5, not 0: a fixture whose transparent index is 0
    would pass even if index 0 were painted everywhere by mistake."""
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[: len(COLOURS), :3] = COLOURS
    entries[:, 3] = 255
    entries[5] = (0, 255, 255, 0)
    palette = Palette(entries=entries, trns_length=16)
    pixels = blocky_indices().astype(np.uint8)
    return Document(
        size=Size(32, 32),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
    )


def max_colour_error(reloaded: np.ndarray, expected: np.ndarray, mask) -> int:
    diff = reloaded[mask][:, :3].astype(int) - expected[mask][:, :3].astype(int)
    return int(np.abs(diff).max())


# ----------------------------------------------------------------------
# losses(): never empty, like JPEG's
# ----------------------------------------------------------------------


def test_losses_names_the_lossy_encode_even_for_a_plain_truecolour_document():
    assert avif_doc.losses(hard_edged_doc()) == (avif_doc.LOSSY_LOST,)


def test_losses_names_the_index_loss_on_top_for_an_indexed_document():
    assert avif_doc.losses(indexed_doc()) == (avif_doc.LOSSY_LOST, avif_doc.INDEX_LOST)


# ----------------------------------------------------------------------
# Save -> load
# ----------------------------------------------------------------------


def test_a_saved_and_reloaded_avif_is_truecolour_single_layer(tmp_path):
    path = tmp_path / "sprite.avif"
    avif_doc.save(hard_edged_doc(), path)
    reloaded = avif_doc.load(path)

    assert reloaded.kind is PixelKind.RGBA8
    assert reloaded.palette is None
    assert len(reloaded.layers) == 1
    assert reloaded.size == Size(32, 32)


def test_hard_edges_survive_the_default_quality_within_a_few_steps(tmp_path):
    """Discriminating control for the forced 4:4:4: dropping
    `subsampling="4:4:4"` from `save` takes this fixture's error to 194."""
    path = tmp_path / "sprite.avif"
    doc = hard_edged_doc()
    avif_doc.save(doc, path)
    reloaded = avif_doc.load(path).layers[0].pixels
    source = doc.layers[0].pixels

    assert max_colour_error(reloaded, source, source[..., 3] > 0) <= HARD_EDGE_TOLERANCE


def test_alpha_survives_exactly_including_a_partial_band(tmp_path):
    path = tmp_path / "sprite.avif"
    doc = hard_edged_doc()
    avif_doc.save(doc, path)
    reloaded = avif_doc.load(path).layers[0].pixels

    assert np.array_equal(reloaded[..., 3], doc.layers[0].pixels[..., 3])


def test_an_indexed_documents_transparent_index_comes_back_as_alpha_zero(tmp_path):
    path = tmp_path / "sprite.avif"
    doc = indexed_doc()
    avif_doc.save(doc, path)
    reloaded = avif_doc.load(path)
    pixels = reloaded.layers[0].pixels
    indices = doc.layers[0].pixels
    expected = doc.palette.entries[indices]

    assert reloaded.kind is PixelKind.RGBA8
    assert reloaded.palette is None
    assert np.array_equal(pixels[..., 3] == 0, indices == 5)
    assert max_colour_error(pixels, expected, indices != 5) <= HARD_EDGE_TOLERANCE


# A second codec: ImageMagick's libheif, defined only where it can read AVIF
# (and write it, for the test that needs that) rather than skipped, so the
# suite's skip count does not move. A decode-only build is common.
HAVE_IMAGEMAGICK_AVIF_READ = codec_probes.imagemagick_lists("AVIF", "r")
HAVE_IMAGEMAGICK_AVIF_WRITE = codec_probes.imagemagick_lists("AVIF", "rw")

if HAVE_IMAGEMAGICK_AVIF_READ:

    def _imagemagick_rgba(path, size: Size) -> np.ndarray:
        out = subprocess.run(
            [codec_probes.imagemagick_convert(), str(path), "-depth", "8", "rgba:-"],
            capture_output=True,
            timeout=60,
            check=True,
        ).stdout
        return np.frombuffer(out, np.uint8).reshape(size.h, size.w, 4)

    def test_a_saved_indexed_sprite_decodes_in_imagemagick_within_a_few_steps(tmp_path):
        """Colour only: ImageMagick 6 reads no AVIF alpha, so every pixel it
        returns is opaque. Hard-coding a quality of 60 in `save` takes the
        error to about 42."""
        path = tmp_path / "sprite.avif"
        doc = indexed_doc()
        avif_doc.save(doc, path)
        indices = doc.layers[0].pixels
        expected = doc.palette.entries[indices]

        theirs = _imagemagick_rgba(path, doc.size)

        assert max_colour_error(theirs, expected, indices != 5) <= HARD_EDGE_TOLERANCE


if HAVE_IMAGEMAGICK_AVIF_WRITE:

    def test_an_avif_imagemagick_wrote_opens_close_to_imagemagicks_own_decode(tmp_path):
        """A smooth, photo-like image, since the two decoders upsample 4:2:0
        chroma differently at a hard edge. Measured 5 apart, and 175 with the
        red and blue channels swapped on load."""
        from PIL import Image

        size = Size(64, 48)
        y, x = np.mgrid[0 : size.h, 0 : size.w]
        rgb = np.dstack(
            [
                128 + 100 * np.sin(x / 20),
                128 + 100 * np.cos(y / 20),
                128 + 90 * np.sin((x + y) / 20),
            ]
        ).astype(np.uint8)
        source = tmp_path / "photo.png"
        Image.fromarray(rgb, "RGB").save(source)
        path = tmp_path / "photo.avif"
        subprocess.run(
            [codec_probes.imagemagick_convert(), str(source), "-quality", "90", str(path)],
            capture_output=True,
            timeout=60,
            check=True,
        )
        theirs = _imagemagick_rgba(path, size)

        doc = avif_doc.load(path)

        assert doc.kind is PixelKind.RGBA8 and doc.size == size
        pixels = doc.layers[0].pixels
        assert (pixels[..., 3] == 255).all()
        assert int(np.abs(pixels.astype(int) - theirs.astype(int)).max()) <= 6


def test_quality_reaches_the_file(tmp_path):
    """Discriminating control for the kwarg reaching Pillow: hard-coding the
    quality in `save` makes both files identical."""
    low = tmp_path / "low.avif"
    high = tmp_path / "high.avif"
    doc = hard_edged_doc()
    avif_doc.save(doc, low, quality=1)
    avif_doc.save(doc, high, quality=100)
    source = doc.layers[0].pixels
    opaque = source[..., 3] > 0

    assert low.read_bytes() != high.read_bytes()
    low_error = max_colour_error(avif_doc.load(low).layers[0].pixels, source, opaque)
    high_error = max_colour_error(avif_doc.load(high).layers[0].pixels, source, opaque)
    assert high_error < low_error


@pytest.mark.parametrize("quality", [-1, 101, -5, 1000])
def test_an_out_of_range_quality_is_clamped_rather_than_raising(tmp_path, quality):
    path = tmp_path / "sprite.avif"
    avif_doc.save(hard_edged_doc(), path, quality=quality)
    assert avif_doc.load(path) is not None


# ----------------------------------------------------------------------
# A Pillow built without AVIF
# ----------------------------------------------------------------------


@pytest.fixture
def no_avif(monkeypatch):
    from PIL import features

    real = features.check
    monkeypatch.setattr(
        features, "check", lambda name: False if name == "avif" else real(name)
    )


def test_loading_without_avif_support_names_what_is_needed(tmp_path, no_avif):
    """Discriminating control for the guard: without it, this load succeeds
    on a Pillow that does have AVIF, and fails with Pillow's own opaque
    message on one that does not."""
    path = tmp_path / "sprite.avif"
    from PIL import Image

    Image.fromarray(hard_edged_doc().layers[0].pixels, mode="RGBA").save(path)
    with pytest.raises(avif_doc.AvifUnavailableError, match="Pillow 11.3 or later"):
        avif_doc.load(path)


def test_saving_without_avif_support_names_what_is_needed_and_writes_nothing(
    tmp_path, no_avif
):
    path = tmp_path / "sprite.avif"
    with pytest.raises(avif_doc.AvifUnavailableError, match="Pillow 11.3 or later"):
        avif_doc.save(hard_edged_doc(), path)
    assert not path.exists()


def test_a_one_layer_animation_names_the_timing_an_avif_drops(tmp_path):
    """Saving writes a still, so one layer's delay or loop count is lost and
    said so, a one-frame APNG's included; a stack and a still GIF's loop 1
    are not.

    Revert: drop the `still_timing_loss` append from `avif_doc.losses`.
    The delay case comes back without it.
    """
    tf.check_still_timing(avif_doc.losses, tmp_path, names_source_chunks=False)
