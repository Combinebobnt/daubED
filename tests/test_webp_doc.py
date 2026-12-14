"""The Document <-> WebP bridge.

Import/export-door tier per `AGENTS.md`'s Testing section, not the corpus
round-trip discipline PNG and BMP get: synthetic fixtures and a handful of
sanity checks. Unlike JPEG, WebP's lossless branch is bit-exact for a
truecolour document, verified below by an actual round trip rather than
assumed.
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.frames import is_animation
from daubed.core.geometry import Size
from daubed.core.layer import FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import apng_doc, daub_doc, formats, gif_doc, png_doc, webp_doc, webp_riff
from daubed.io.refusal import SaveRefusal
from tests import codec_probes
from tests import webp_fixtures as wf
from tests.timing_fixtures import one_frame_apng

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
# losses(): document-dependent, unlike JPEG's unconditional report
# ----------------------------------------------------------------------


def test_losses_is_empty_for_a_truecolour_document():
    """The property `test_every_codec_implements_the_whole_contract` in
    `test_formats.py` cannot pin on its own: a lossless WebP save of a
    truecolour document is bit-exact, so there is nothing to name."""
    assert webp_doc.losses(rgba_doc(alpha=255)) == ()
    assert webp_doc.losses(rgba_doc(alpha=0)) == ()


def test_losses_names_only_the_index_loss_for_an_indexed_document():
    assert webp_doc.losses(indexed_doc()) == (webp_doc.INDEX_LOST,)


# ----------------------------------------------------------------------
# Save -> load, lossless
# ----------------------------------------------------------------------


def test_a_saved_and_reloaded_webp_is_truecolour_single_layer(tmp_path):
    path = tmp_path / "sprite.webp"
    webp_doc.save(rgba_doc(), path)
    reloaded = webp_doc.load(path)

    assert reloaded.kind is PixelKind.RGBA8
    assert reloaded.palette is None
    assert len(reloaded.layers) == 1
    assert reloaded.size == SIZE


def test_a_lossless_truecolour_round_trip_is_bit_exact(tmp_path):
    """The claim `losses()` makes above, checked by an actual round trip
    rather than assumed: verified against Pillow that `exact=True` is required
    for this to hold, not just `lossless=True` on its own."""
    path = tmp_path / "sprite.webp"
    doc = rgba_doc(alpha=255)
    webp_doc.save(doc, path, lossless=True)
    reloaded = webp_doc.load(path)

    assert np.array_equal(reloaded.layers[0].pixels, doc.layers[0].pixels)


def test_a_lossless_save_keeps_a_fully_transparent_pixels_colour_too(tmp_path):
    """The exact bug `exact=True` exists to avoid: without it, Pillow zeroes
    a fully-transparent pixel's colour channels even under `lossless=True`."""
    path = tmp_path / "sprite.webp"
    doc = rgba_doc(alpha=0)
    webp_doc.save(doc, path, lossless=True)
    reloaded = webp_doc.load(path)

    assert np.array_equal(reloaded.layers[0].pixels, doc.layers[0].pixels)


def test_an_indexed_document_saves_through_its_flattened_colours(tmp_path):
    """No palette survives, but under a lossless save the flattened colours
    it names do, exactly."""
    path = tmp_path / "sprite.webp"
    doc = indexed_doc()
    webp_doc.save(doc, path, lossless=True)
    reloaded = webp_doc.load(path)

    assert reloaded.kind is PixelKind.RGBA8
    assert reloaded.palette is None
    sample = reloaded.layers[0].pixels[1, 1, :3].astype(int)
    assert list(sample) == [200, 100, 50]


def test_a_webp_written_elsewhere_opens_in_the_window_with_its_alpha(window, tmp_path):
    """Written straight through Pillow, not this codec, then opened the way a
    user does: one truecolour layer carrying the file's alpha exactly."""
    from PIL import Image

    pixels = np.zeros((3, 4, 4), dtype=np.uint8)
    pixels[..., 0] = np.arange(12, dtype=np.uint8).reshape(3, 4) * 20
    pixels[..., 1] = 90
    pixels[..., 3] = 255
    pixels[0, :, 3] = (0, 64, 128, 200)
    path = tmp_path / "outside.webp"
    Image.fromarray(pixels, mode="RGBA").save(path, lossless=True, exact=True)

    assert window.load_path(path, report_errors=False) is True

    document = window.document
    assert document.kind is PixelKind.RGBA8
    assert len(document.layers) == 1
    assert np.array_equal(document.layers[0].pixels, pixels)


# ----------------------------------------------------------------------
# Animated load: one layer per frame
# ----------------------------------------------------------------------


def test_an_animated_webp_loads_as_one_layer_per_composed_frame(tmp_path):
    """Written by Pillow's own animated writer, which crops the later frames
    to their changed rectangle and alpha-blends one of them over the last,
    so every layer here is a frame the decoder had to compose. Reverting
    `load` to read only the first frame leaves one layer and fails this."""
    frames = wf.three_changing_frames()
    data = wf.pillow_animation(frames, [10, 20, 30], loop=4)
    anmf = [p for fourcc, p in webp_riff.chunks(data) if fourcc == b"ANMF"]
    assert any(int.from_bytes(p[6:9], "little") + 1 < 10 for p in anmf), (
        "the fixture is meant to hold a cropped frame"
    )
    path = tmp_path / "clip.webp"
    path.write_bytes(data)

    doc = webp_doc.load(path)

    assert doc.kind is PixelKind.RGBA8
    assert len(doc.layers) == 3
    for layer, expected in zip(doc.layers, frames):
        assert np.array_equal(layer.pixels, expected)
    assert [layer.name for layer in doc.layers] == ["Frame 1", "Frame 2", "Frame 3"]
    assert [layer.frame for layer in doc.layers] == [
        FrameInfo(10), FrameInfo(20), FrameInfo(30),
    ]
    assert doc.loop_count == 4
    assert doc.from_animated_webp
    assert is_animation(doc)


def test_a_still_webp_loads_with_no_animation_data(tmp_path):
    path = tmp_path / "still.webp"
    path.write_bytes(wf.pillow_still(rgba_doc().layers[0].pixels))

    doc = webp_doc.load(path)

    assert len(doc.layers) == 1
    assert doc.layers[0].frame is None
    assert doc.loop_count is None
    assert not doc.from_animated_webp
    assert not is_animation(doc)


def test_a_one_frame_animated_webp_stays_an_animation(tmp_path):
    """The discriminator is the header's animation flag, not the frame count:
    Pillow reports this file as `is_animated=False` with `n_frames=1`, so
    deciding on `n_frames > 1` loads it as a still and drops its delay and
    loop count. Not `from_animated_webp`, though: with one frame there is no
    inter-frame disposal to lose, the same rule GIF and APNG follow."""
    pixels = rgba_doc(alpha=128).layers[0].pixels
    path = tmp_path / "one.webp"
    path.write_bytes(wf.one_frame_animation(pixels, duration=70, loop=2))

    doc = webp_doc.load(path)

    assert len(doc.layers) == 1
    assert np.array_equal(doc.layers[0].pixels, pixels)
    assert doc.layers[0].frame == FrameInfo(70)
    assert doc.loop_count == 2
    assert is_animation(doc)
    assert not doc.from_animated_webp


def test_a_truncated_webp_fails_to_load_rather_than_loading_something(tmp_path):
    path = tmp_path / "cut.webp"
    path.write_bytes(wf.pillow_still(rgba_doc().layers[0].pixels)[:-5])
    with pytest.raises(webp_riff.WebpError):
        webp_doc.load(path)


def test_an_animated_webps_provenance_survives_a_daub_round_trip(tmp_path):
    """Kept so that WebP to `.daub` to APNG or GIF still names the WebP's
    recomputed disposal, the same arrangement the GIF flag has."""
    source = tmp_path / "clip.webp"
    source.write_bytes(
        wf.pillow_animation(wf.three_changing_frames(), [10, 20, 30], loop=0)
    )
    loaded = webp_doc.load(source)
    assert apng_doc.DISPOSAL_RECOMPUTED_WARNING in apng_doc.losses(loaded)
    assert gif_doc.DISPOSAL_RECOMPUTED_WARNING in gif_doc.losses(loaded)

    native = tmp_path / "clip.daub"
    daub_doc.save(loaded, native)
    reloaded = daub_doc.load(native)

    assert reloaded.from_animated_webp
    assert not reloaded.from_animated_gif
    assert apng_doc.DISPOSAL_RECOMPUTED_WARNING in apng_doc.losses(reloaded)


def test_an_animated_webp_opens_in_the_window_as_frames(window, tmp_path):
    path = tmp_path / "clip.webp"
    path.write_bytes(
        wf.pillow_animation(wf.three_changing_frames(), [10, 20, 30], loop=0)
    )

    assert window.load_path(path, report_errors=False) is True

    assert len(window.document.layers) == 3
    assert window.document.loop_count == 0


# ----------------------------------------------------------------------
# Animated save: one complete frame per visible layer
# ----------------------------------------------------------------------


def animation_doc(
    frames: list[np.ndarray],
    delays: list[int | None],
    loop: int | None = 0,
) -> Document:
    height, width, _ = frames[0].shape
    return Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(
                pixels=pixels.copy(),
                name=f"Frame {i + 1}",
                frame=None if delay is None else FrameInfo(delay),
            )
            for i, (pixels, delay) in enumerate(zip(frames, delays))
        ],
        loop_count=loop,
    )


def _solid(rgba) -> np.ndarray:
    pixels = np.zeros((SIZE.h, SIZE.w, 4), np.uint8)
    pixels[...] = rgba
    return pixels


def test_identical_consecutive_frames_keep_their_count_and_delays(tmp_path):
    """A held frame is ordinary in sprite animation. Pillow's own animated
    writer merges `[A, A, B]` at 10, 20, 30 ms into two frames at 30, 30:
    swapping the container for it fails this."""
    a = _solid((200, 10, 10, 255))
    b = _solid((10, 200, 10, 255))
    path = tmp_path / "held.webp"
    webp_doc.save(animation_doc([a, a, b], [10, 20, 30]), path)

    reloaded = webp_doc.load(path)

    assert len(reloaded.layers) == 3
    assert [layer.frame for layer in reloaded.layers] == [
        FrameInfo(10), FrameInfo(20), FrameInfo(30),
    ]
    for layer, expected in zip(reloaded.layers, (a, a, b)):
        assert np.array_equal(layer.pixels, expected)


def test_colour_under_alpha_zero_survives_an_animated_lossless_save(tmp_path):
    """Pillow's animated writer never passes `exact` to libwebp, so it zeroes
    `(10, 20, 30, 0)` to `(0, 0, 0, 0)`; each frame encoded as a still keeps
    it. Swapping the container for Pillow's writer fails this."""
    first = _solid((10, 20, 30, 0))
    first[0, 0] = (255, 255, 255, 255)
    second = _solid((40, 50, 60, 0))
    second[1, 1] = (1, 2, 3, 77)
    path = tmp_path / "hidden-colour.webp"
    webp_doc.save(animation_doc([first, second], [50, 50]), path)

    reloaded = webp_doc.load(path)

    assert np.array_equal(reloaded.layers[0].pixels, first)
    assert np.array_equal(reloaded.layers[1].pixels, second)


@pytest.mark.parametrize("delay", [0, 1, 16777215])
@pytest.mark.parametrize("loop", [0, 5, 65535])
def test_delays_and_loop_counts_at_the_fields_limits_round_trip(tmp_path, delay, loop):
    doc = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [delay, 40], loop)
    path = tmp_path / "limits.webp"
    webp_doc.save(doc, path)
    reloaded = webp_doc.load(path)

    assert [layer.frame for layer in reloaded.layers] == [FrameInfo(delay), FrameInfo(40)]
    assert reloaded.loop_count == loop
    assert webp_doc.DELAY_CLAMPED not in webp_doc.losses(doc)
    assert webp_doc.LOOP_COUNT_CLAMPED not in webp_doc.losses(doc)


def test_a_delay_past_24_bits_is_clamped_and_named(tmp_path):
    doc = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [16777216, 40])
    assert webp_doc.DELAY_CLAMPED in webp_doc.losses(doc)

    path = tmp_path / "long.webp"
    webp_doc.save(doc, path)
    assert webp_doc.load(path).layers[0].frame == FrameInfo(16777215)


def test_a_loop_count_past_16_bits_is_clamped_and_named(tmp_path):
    """An APNG's play count is 32 bits, so this arrives from a real file."""
    doc = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [40, 40], 65536)
    assert webp_doc.LOOP_COUNT_CLAMPED in webp_doc.losses(doc)

    path = tmp_path / "many.webp"
    webp_doc.save(doc, path)
    assert webp_doc.load(path).loop_count == 65535


def test_a_hidden_layers_delay_is_not_named_as_clamped():
    doc = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [40, 16777216])
    doc.layers[1].visible = False
    assert webp_doc.DELAY_CLAMPED not in webp_doc.losses(doc)


def test_a_layer_with_no_delay_of_its_own_saves_at_the_default(tmp_path):
    doc = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [None, 30])
    path = tmp_path / "default.webp"
    webp_doc.save(doc, path)
    assert webp_doc.load(path).layers[0].frame == FrameInfo(apng_doc.DEFAULT_DELAY_MS)


def test_an_indexed_animation_saves_its_colours_and_skips_a_hidden_layer(tmp_path):
    doc = indexed_doc()
    second = np.full((SIZE.h, SIZE.w), 3, np.uint8)
    hidden = np.full((SIZE.h, SIZE.w), 0, np.uint8)
    doc.layers.append(Layer(pixels=hidden, name="Hidden", visible=False))
    doc.layers.append(Layer(pixels=second, name="Second", frame=FrameInfo(60)))
    doc.layers[0].frame = FrameInfo(20)
    doc.loop_count = 3
    assert webp_doc.losses(doc) == (webp_doc.INDEX_LOST,)

    path = tmp_path / "indexed.webp"
    webp_doc.save(doc, path)
    reloaded = webp_doc.load(path)

    lut = doc.palette.lut_straight
    assert len(reloaded.layers) == 2
    assert np.array_equal(reloaded.layers[0].pixels, lut[doc.layers[0].pixels])
    assert np.array_equal(reloaded.layers[1].pixels, lut[second])
    assert [layer.frame for layer in reloaded.layers] == [FrameInfo(20), FrameInfo(60)]
    assert reloaded.loop_count == 3


def test_a_lossy_animated_save_writes_every_frame_and_is_smaller_at_low_quality(tmp_path):
    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 256, (32, 32, 4), dtype=np.uint8) for _ in range(3)]
    for f in frames:
        f[..., 3] = 255
    doc = animation_doc(frames, [30, 30, 30])
    low, high = tmp_path / "low.webp", tmp_path / "high.webp"
    webp_doc.save(doc, low, lossless=False, quality=1)
    webp_doc.save(doc, high, lossless=False, quality=100)

    assert len(webp_doc.load(low).layers) == 3
    assert high.stat().st_size > low.stat().st_size


def test_losses_names_opacity_and_blend_on_a_visible_frame_only():
    doc = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [40, 40])
    assert webp_doc.losses(doc) == ()
    doc.layers[1].opacity = 0.5
    assert webp_doc.losses(doc) == (apng_doc.OPACITY_BLEND_LOST,)
    doc.layers[1].visible = False
    assert webp_doc.losses(doc) == ()


def test_losses_names_the_recomputed_disposal_of_any_animated_source(tmp_path):
    source = tmp_path / "clip.webp"
    source.write_bytes(
        wf.pillow_animation(wf.three_changing_frames(), [10, 20, 30], loop=0)
    )
    from_webp = webp_doc.load(source)
    assert webp_doc.losses(from_webp) == (apng_doc.DISPOSAL_RECOMPUTED_WARNING,)

    from_gif = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [40, 40])
    from_gif.from_animated_gif = True
    assert apng_doc.DISPOSAL_RECOMPUTED_WARNING in webp_doc.losses(from_gif)


def test_a_still_save_of_an_animation_names_none_of_the_frame_losses():
    doc = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [16777216, 40])
    doc.layers[1].opacity = 0.5
    doc.from_animated_webp = True
    assert webp_doc.losses(doc) != ()
    assert webp_doc.losses(doc, animated=False) == ()
    assert formats.losses_for(doc, "x.webp", animated=False) == ()
    assert formats.losses_for(doc, "x.webp") == webp_doc.losses(doc)


def test_a_still_save_of_one_animated_layer_names_its_delay_and_loop_count():
    """With the box unticked, a single layer's delay and loop count are
    dropped, and a still has nowhere to say so but here. A loop count alone
    is animation data too.

    Revert: drop the `ANIMATION_DATA_LOST` append from `webp_doc.losses`.
    The still save's losses come back empty.
    """
    doc = animation_doc([_solid((1, 2, 3, 255))], [40], loop=2)
    assert webp_doc.losses(doc, animated=False) == (png_doc.ANIMATION_DATA_LOST,)
    assert png_doc.ANIMATION_DATA_LOST not in webp_doc.losses(doc, animated=True)

    loop_only = animation_doc([_solid((1, 2, 3, 255))], [None], loop=0)
    assert webp_doc.losses(loop_only, animated=False) == (
        png_doc.ANIMATION_DATA_LOST,
    )


def test_a_still_save_of_a_one_frame_apng_names_its_timing_even_at_delay_zero(
    tmp_path,
):
    """Its `acTL`/`fcTL` are what the save drops, as for every other still
    codec, even when the delay and loop count themselves say nothing.

    Revert: ask `png_doc.still_drops_timing` in `webp_doc.losses` instead.
    The still save's losses come back empty.
    """
    doc = one_frame_apng(tmp_path, delay=0, loop=1)
    assert webp_doc.losses(doc, animated=False) == (png_doc.ANIMATION_DATA_LOST,)


def test_the_default_follows_whether_the_document_carries_animation_data(tmp_path):
    """What a save with no options writes, as a script's does: a stack with
    no animation data flattens to a still; one with any is an animation."""
    plain = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 128))], [None, None], None)
    assert not webp_doc.saves_animated(plain)
    formats.save_any(plain, tmp_path / "plain.webp")
    assert len(webp_doc.load(tmp_path / "plain.webp").layers) == 1

    plain.loop_count = 0
    assert webp_doc.saves_animated(plain)
    formats.save_any(plain, tmp_path / "anim.webp")
    assert len(webp_doc.load(tmp_path / "anim.webp").layers) == 2


def test_an_explicit_choice_overrides_the_default_either_way(tmp_path):
    doc = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [40, 40])
    webp_doc.save(doc, tmp_path / "still.webp", animated=False)
    assert len(webp_doc.load(tmp_path / "still.webp").layers) == 1

    doc.loop_count = None
    for layer in doc.layers:
        layer.frame = None
    webp_doc.save(doc, tmp_path / "anim.webp", animated=True)
    assert len(webp_doc.load(tmp_path / "anim.webp").layers) == 2


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------


def _wide_doc(frames: int) -> Document:
    pixels = np.zeros((1, 16384, 4), np.uint8)
    return Document(
        size=Size(16384, 1),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=pixels.copy(), frame=FrameInfo(10) if frames > 1 else None)
            for _ in range(frames)
        ],
    )


@pytest.mark.parametrize("frames", [1, 2])
def test_a_side_past_16383_refuses_rather_than_raising_pillows_error(tmp_path, frames):
    doc = _wide_doc(frames)
    assert webp_doc.saves_animated(doc) is (frames > 1)
    reason = formats.refusal_for(doc, "wide.webp")
    assert reason is not None and "16383" in reason

    path = tmp_path / "wide.webp"
    with pytest.raises(webp_doc.WebpRefusal):
        webp_doc.save(doc, path)
    assert not path.exists()


def test_an_animation_with_every_layer_hidden_refuses():
    doc = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [40, 40])
    for layer in doc.layers:
        layer.visible = False
    assert webp_doc.refusal(doc) == apng_doc.ALL_HIDDEN_REFUSED


def test_an_animation_forced_on_a_document_with_every_layer_hidden_raises(tmp_path):
    """The default here is a still, so `refusal` has nothing to say; a save
    the dialog switched to an animation finds out in `save` instead."""
    doc = animation_doc([_solid((1, 2, 3, 255)), _solid((4, 5, 6, 255))], [None, None], None)
    for layer in doc.layers:
        layer.visible = False
    assert webp_doc.refusal(doc) is None

    path = tmp_path / "empty.webp"
    with pytest.raises(SaveRefusal):
        webp_doc.save(doc, path, animated=True)
    assert not path.exists()


# ----------------------------------------------------------------------
# A second decoder: ImageMagick, defined only where it can read WebP rather
# than skipped, so the suite's skip count does not move
# ----------------------------------------------------------------------


HAVE_IMAGEMAGICK_WEBP = codec_probes.imagemagick_lists("WEBP", "r")

if HAVE_IMAGEMAGICK_WEBP:

    def test_imagemagick_plays_frames_with_transparency_as_saved(tmp_path):
        """ImageMagick 6 composites each frame over the previous one even
        when the frame says not to blend, so a transparent area of a later
        frame shows the earlier frame through it unless that earlier frame
        was disposed to background. Writing dispose-none fails this.

        Read with `-coalesce`, which is what a player does: a plain decode
        dumps each frame's own bitstream, which no disposal flag changes."""
        first = _solid((200, 10, 10, 255))
        second = _solid((10, 10, 200, 255))
        second[:, :2] = (0, 0, 0, 0)
        second[0, 3] = (10, 200, 10, 90)
        frames = [first, second]
        path = tmp_path / "clip.webp"
        webp_doc.save(animation_doc(frames, [40, 40]), path)

        out = subprocess.run(
            [codec_probes.imagemagick_convert(), str(path), "-coalesce", "-depth", "8", "rgba:-"],
            capture_output=True,
            timeout=60,
            check=True,
        ).stdout
        theirs = np.frombuffer(out, np.uint8).reshape(len(frames), SIZE.h, SIZE.w, 4)
        for got, expected in zip(theirs, frames):
            assert np.array_equal(got[..., 3], expected[..., 3])
            shown = expected[..., 3] > 0
            assert np.array_equal(got[shown], expected[shown])


HAVE_FFMPEG_WEBP_ANIM = codec_probes.ffmpeg_encodes("libwebp_anim")

if HAVE_IMAGEMAGICK_WEBP and HAVE_FFMPEG_WEBP_ANIM:

    def test_an_animated_webp_ffmpeg_wrote_opens_with_the_frames_delays_and_loop_imagemagick_reads(
        tmp_path,
    ):
        """An encoder this project did not write, with ImageMagick as the
        second reader of frame count, per-frame delay and loop count. Pixels
        are checked against the lossless source frames, since ImageMagick 6
        blends a frame the file says not to blend."""
        from PIL import Image

        frames = [
            _solid((200, 10, 10, 255)), _solid((10, 10, 200, 255)), _solid((10, 200, 10, 255))
        ]
        frames[2][0, :2] = (240, 240, 20, 128)
        listing = []
        for number, (pixels, seconds) in enumerate(zip(frames, ("0.1", "0.3", "0.6"))):
            name = tmp_path / f"f{number}.png"
            Image.fromarray(pixels, "RGBA").save(name)
            listing += [f"file '{name}'", f"duration {seconds}"]
        listing.append(f"file '{tmp_path / 'f2.png'}'")
        (tmp_path / "list.txt").write_text("\n".join(listing) + "\n")
        path = tmp_path / "clip.webp"
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(tmp_path / "list.txt"),
                "-c:v", "libwebp_anim", "-lossless", "1", "-loop", "3",
                "-pix_fmt", "bgra", "-vsync", "vfr", str(path),
            ],
            capture_output=True,
            timeout=60,
            check=True,
        )
        verbose = subprocess.run(
            ["identify", "-verbose", str(path)],
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout
        centiseconds = [
            int(line.split(":")[1].split("x")[0])
            for line in verbose.splitlines()
            if line.strip().startswith("Delay:")
        ]
        iterations = {
            int(line.split(":")[1])
            for line in verbose.splitlines()
            if line.strip().startswith("Iterations:")
        }
        assert len(set(centiseconds)) > 1, "the fixture is meant to vary its delays"
        assert iterations == {3}

        doc = webp_doc.load(path)

        assert len(doc.layers) == len(centiseconds) == len(frames)
        # ImageMagick reports whole centiseconds; the file holds milliseconds.
        for layer, cs in zip(doc.layers, centiseconds):
            assert layer.frame is not None and abs(layer.frame.delay_ms - cs * 10) < 10
        assert doc.loop_count == 3
        for layer, expected in zip(doc.layers, frames):
            assert np.array_equal(layer.pixels, expected)


# ----------------------------------------------------------------------
# Save -> load, lossy
# ----------------------------------------------------------------------


def test_lossless_defaults_true_so_a_plain_save_is_bit_exact(tmp_path):
    path = tmp_path / "sprite.webp"
    doc = rgba_doc()
    webp_doc.save(doc, path)
    reloaded = webp_doc.load(path)

    assert np.array_equal(reloaded.layers[0].pixels, doc.layers[0].pixels)


def test_a_higher_quality_lossy_save_produces_a_larger_file(tmp_path):
    """Discriminating control for the quality kwarg actually reaching Pillow:
    reverting `save` to ignore `quality` and always encode at the default
    leaves this failing, since both paths would then produce the same size."""
    low = tmp_path / "low.webp"
    high = tmp_path / "high.webp"
    doc = indexed_doc()
    webp_doc.save(doc, low, lossless=False, quality=1)
    webp_doc.save(doc, high, lossless=False, quality=100)

    assert high.stat().st_size > low.stat().st_size


@pytest.mark.parametrize("quality", [0, 101, -5, 1000])
def test_an_out_of_range_quality_is_clamped_rather_than_raising(tmp_path, quality):
    path = tmp_path / "sprite.webp"
    webp_doc.save(rgba_doc(), path, lossless=False, quality=quality)
    assert webp_doc.load(path) is not None
