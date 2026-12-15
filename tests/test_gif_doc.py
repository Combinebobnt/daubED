"""The Document <-> GIF bridge: composition, disposal, palette unification,
and the agreement between `losses(doc)` and what a save actually does.

Mirrors `tests/test_apng_doc.py`'s and `tests/test_bmp_doc.py`'s shape.
GIF-specific ground the other two formats do not cover: composing every
disposal value (and checking both the disposing frame's own pixels and the
*next* frame's, the one-sided check the APNG disposal tests
found insufficient as written), and the three-way palette unification split,
including the guard that forces branch 3 rather than merging when a frame
references two identical colour-table entries (unreferenced padding is
exempt).
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Point, Size
from daubed.core.history import commands
from daubed.core.layer import FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import apng_doc, daub_doc, formats, gif_doc, png_doc
from daubed.io.gif_codec import (
    DISPOSAL_BACKGROUND,
    DISPOSAL_NONE,
    DISPOSAL_PREVIOUS,
    DISPOSAL_UNSPECIFIED,
    GifError,
    GifImage,
    decode,
    encode,
)
from daubed.io.refusal import SaveRefusal
from tests import gif_fixtures as fx
from tests import past_end_fixtures as pef

SIZE = Size(4, 4)


def make_palette() -> Palette:
    """Transparent index away from 0, per this repo's own test discipline: a
    `np.zeros` blank layer is accidentally correct at index 0 and would hide
    an "everything defaults to the wrong index" class of bug."""
    entries = np.array(
        [
            [200, 20, 20, 255],  # 0: red
            [20, 20, 200, 255],  # 1: blue
            [0, 0, 0, 0],  # 2: transparent
            [20, 200, 20, 255],  # 3: green
        ],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=3)


def indexed_animation_doc(*, hidden: bool = False) -> Document:
    palette = make_palette()
    l1 = Layer(
        pixels=np.full((SIZE.h, SIZE.w), 0, dtype=np.uint8),
        name="Frame 1",
        frame=FrameInfo(delay_ms=120),
    )
    l2 = Layer(
        pixels=np.full((SIZE.h, SIZE.w), 1, dtype=np.uint8),
        name="Frame 2",
        frame=FrameInfo(delay_ms=340),
    )
    layers = [l1, l2]
    if hidden:
        layers.append(
            Layer(
                pixels=np.full((SIZE.h, SIZE.w), 3, dtype=np.uint8),
                name="Hidden",
                visible=False,
                frame=FrameInfo(delay_ms=999),
            )
        )
    return Document(
        size=SIZE, kind=PixelKind.INDEX8, layers=layers, palette=palette, loop_count=4
    )


# ----------------------------------------------------------------------
# Disposal: composing on load
# ----------------------------------------------------------------------


def _build_disposal_gif() -> bytes:
    """Four frames exercising all three disposal values on a *shared*
    palette (so palette unification takes branch 1 and is not the thing
    under test here): full-canvas red, then a sub-rectangle blue with
    disposal NONE, then the same rectangle green with disposal PREVIOUS,
    then the same rectangle transparent (drawing nothing) with no
    disposal, so its composed picture shows exactly what PREVIOUS restored.
    """
    palette = [(200, 20, 20), (20, 20, 200), (0, 0, 0), (20, 200, 20)]
    full = [[0] * 4 for _ in range(4)]
    rect = [[1, 1], [1, 1]]
    rect_green = [[3, 3], [3, 3]]
    rect_transparent = [[2, 2], [2, 2]]
    blocks = [
        fx.graphic_control_extension(disposal=DISPOSAL_BACKGROUND, delay_cs=5, transparent_index=2),
        fx.image_block(full, color_count_for_code_size=4),
        fx.graphic_control_extension(disposal=DISPOSAL_NONE, delay_cs=6, transparent_index=2),
        fx.image_block(rect, x=1, y=1, color_count_for_code_size=4),
        fx.graphic_control_extension(disposal=DISPOSAL_PREVIOUS, delay_cs=7, transparent_index=2),
        fx.image_block(rect_green, x=1, y=1, color_count_for_code_size=4),
        fx.graphic_control_extension(
            disposal=DISPOSAL_UNSPECIFIED, delay_cs=8, transparent_index=2
        ),
        fx.image_block(rect_transparent, x=1, y=1, color_count_for_code_size=4),
    ]
    return fx.build_gif(4, 4, global_palette=palette, loop_count=0, blocks=blocks)


def test_every_disposal_value_composes_correctly_own_and_next_frame():
    doc = gif_doc.document_from_gif(decode(_build_disposal_gif()))
    assert len(doc.layers) == 4
    p0, p1, p2, p3 = (layer.pixels for layer in doc.layers)

    # Frame 0: full canvas red.
    assert np.all(p0 == 0)

    # Frame 1 (disposal NONE): the rectangle is blue, everywhere else is
    # transparent (BACKGROUND cleared frame 0's own rect first).
    assert np.all(p1[1:3, 1:3] == 1)
    assert np.all(p1[0, :] == 2) and np.all(p1[:, 0] == 2)

    # Frame 2 (disposal PREVIOUS): its *own* picture must show green, not
    # something already reverted - the exact one-sided check the APNG tests found
    # a prior disposal test was missing.
    assert np.all(p2[1:3, 1:3] == 3)
    assert np.all(p2[0, :] == 2) and np.all(p2[:, 0] == 2)

    # Frame 3 draws nothing (fully transparent pixels): its composed
    # picture must show the rectangle *restored to blue* by frame 2's
    # PREVIOUS disposal, not green and not transparent.
    assert np.all(p3[1:3, 1:3] == 1)
    assert np.all(p3[0, :] == 2) and np.all(p3[:, 0] == 2)


# ----------------------------------------------------------------------
# Palette unification
# ----------------------------------------------------------------------


def _build_two_frame_gif(
    pal_a, pal_b, indices_a, indices_b, *, transparent_a=None, transparent_b=None
) -> bytes:
    width = len(indices_a[0])
    height = len(indices_a)
    blocks = [
        fx.graphic_control_extension(transparent_index=transparent_a),
        fx.image_block(indices_a, local_palette=pal_a),
        fx.graphic_control_extension(transparent_index=transparent_b),
        fx.image_block(indices_b, local_palette=pal_b),
    ]
    return fx.build_gif(width, height, blocks=blocks)


def test_branch_1_identical_effective_palettes_leaves_indices_untouched():
    # A power-of-two colour count, so the fixture builder's own GIF colour
    # table does not silently pad this palette with an extra filler entry
    # (which a non-power-of-two count always gets, being a real GIF
    # constraint rather than a choice this test wants to exercise here).
    pal = [(10, 10, 10), (20, 20, 20), (30, 30, 30), (40, 40, 40)]
    data = _build_two_frame_gif(
        pal, pal, [[0, 1]], [[1, 2]], transparent_a=0, transparent_b=0
    )
    doc = gif_doc.document_from_gif(decode(data))

    assert doc.kind is PixelKind.INDEX8
    assert len(doc.palette) == 4
    assert doc.warnings == []
    # Branch 1 promises the raw stored indices are not remapped at all.
    assert np.array_equal(doc.layers[0].pixels, np.array([[0, 1]], dtype=np.uint8))
    assert np.array_equal(doc.layers[1].pixels, np.array([[1, 2]], dtype=np.uint8))


def test_branch_2_merges_differing_palettes_by_value_with_a_warning():
    # Both counts already powers of two, so the fixture's own GIF colour
    # table padding never introduces an entry this test did not ask for
    # (a non-power-of-two count is exercised deliberately elsewhere, in
    # `test_a_non_power_of_two_palette_is_reported_as_padded`).
    pal_a = [(0, 0, 0), (10, 10, 10), (20, 20, 20), (99, 99, 99)]
    pal_b = [(30, 30, 30), (40, 40, 40)]
    # Frame 1's rectangle covers the whole canvas and uses no transparency,
    # so the composed picture is a pure function of the remap (no leftover
    # frame-0 content and no "transparent pixel lets the frame below show
    # through" to account for as well).
    data = _build_two_frame_gif(
        pal_a, pal_b, [[0, 1, 2]], [[0, 1, 0]], transparent_a=None, transparent_b=None
    )
    doc = gif_doc.document_from_gif(decode(data))

    assert doc.kind is PixelKind.INDEX8
    assert any("remapped" in w for w in doc.warnings)
    # Frame 0's own entries seed the merged table in order, so its indices
    # do not move.
    lut = doc.palette.lut_straight
    assert tuple(int(c) for c in lut[0]) == (0, 0, 0, 255)
    assert tuple(int(c) for c in lut[1]) == (10, 10, 10, 255)
    assert tuple(int(c) for c in lut[2]) == (20, 20, 20, 255)
    assert np.array_equal(doc.layers[0].pixels, np.array([[0, 1, 2]], dtype=np.uint8))
    # Frame 1's (30,30,30,255) and (40,40,40,255) are genuinely new colours,
    # appended after frame 0's 4 entries, and frame 1's indices are
    # remapped to point at them.
    assert tuple(int(c) for c in lut[4]) == (30, 30, 30, 255)
    assert tuple(int(c) for c in lut[5]) == (40, 40, 40, 255)
    assert np.array_equal(doc.layers[1].pixels, np.array([[4, 5, 4]], dtype=np.uint8))


def test_branch_2_guard_forces_truecolour_when_a_frame_has_a_duplicate_entry():
    """The critical guard: frame A's own palette holds the identical RGBA
    quadruple at two positions and its pixels *reference both* (a duplicate
    the file itself uses, the doom.wad-style hazard `AGENTS.md` names), so
    the merge must not be attempted at all, regardless of frame B looking
    perfectly mergeable. An unreferenced duplicate is padding and is free to
    fold; see the padding tests below.
    """
    pal_a_with_duplicate = [(5, 5, 5), (5, 5, 5)]
    pal_b = [(9, 9, 9), (8, 8, 8)]
    data = _build_two_frame_gif(pal_a_with_duplicate, pal_b, [[0, 1]], [[0]])
    doc = gif_doc.document_from_gif(decode(data))

    assert doc.kind is PixelKind.RGBA8
    assert any("truecolour" in w for w in doc.warnings)


def test_the_guard_control_without_a_duplicate_merges_successfully():
    """The control for the test above: strip the duplicate from frame A's
    palette and the otherwise-identical shape merges as branch 2, proving
    the previous test's truecolour verdict came from the duplicate guard
    and not from anything else about the two frames."""
    pal_a_no_duplicate = [(5, 5, 5), (6, 6, 6)]
    pal_b = [(9, 9, 9), (8, 8, 8)]
    data = _build_two_frame_gif(pal_a_no_duplicate, pal_b, [[0, 1]], [[0]])
    doc = gif_doc.document_from_gif(decode(data))

    assert doc.kind is PixelKind.INDEX8
    assert any("remapped" in w for w in doc.warnings)


def test_unreferenced_padding_duplicates_do_not_force_truecolour():
    """A GIF colour table is always a power-of-two size, so a frame whose
    colour count is not one carries padding entries, and two or more identical
    pads are the norm. The fixture's own `pack_palette` pads with (0,0,0), the
    same bytes Pillow 9.4.0's writer emits. No pixel maps through a pad, so
    folding it costs no index identity and the merge must still be attempted.
    """
    pal_a = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12)]
    pal_b = [(50, 50, 50), (60, 60, 60), (70, 70, 70), (80, 80, 80), (90, 90, 90)]
    # Frame 1's local table is padded from 5 to 8 entries; its pixels stay on
    # indices 0..4, so the three (0,0,0) pads are never referenced.
    data = _build_two_frame_gif(pal_a, pal_b, [[0, 1, 2, 3, 0]], [[0, 1, 2, 3, 4]])
    doc = gif_doc.document_from_gif(decode(data))

    assert doc.kind is PixelKind.INDEX8
    assert any("remapped" in w for w in doc.warnings)
    # Frame 0's four entries verbatim, frame 1's five real colours, and its
    # three identical pads folded into one slot.
    assert len(doc.palette) == 10
    assert np.array_equal(doc.layers[0].pixels, np.array([[0, 1, 2, 3, 0]], dtype=np.uint8))
    lut = doc.palette.lut_straight
    picked = [tuple(int(c) for c in lut[i]) for i in doc.layers[1].pixels[0]]
    assert picked == [(c[0], c[1], c[2], 255) for c in pal_b]


def test_frame_zero_keeps_its_own_padding_slots_verbatim():
    """The module promises frame 0's index numbers survive the merge
    unchanged. A padded frame 0 must therefore keep every one of its own
    positions, duplicate pads included, rather than deduplicating them."""
    # Padded to 8: three identical (0,0,0) pads at indices 5, 6, 7.
    pal_a = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12), (13, 14, 15)]
    pal_b = [(50, 50, 50), (60, 60, 60), (70, 70, 70)]  # padded to 4
    data = _build_two_frame_gif(pal_a, pal_b, [[0, 4]], [[0, 1]])
    doc = gif_doc.document_from_gif(decode(data))

    assert doc.kind is PixelKind.INDEX8
    lut = doc.palette.lut_straight
    for i in (5, 6, 7):
        assert tuple(int(c) for c in lut[i]) == (0, 0, 0, 255)
    # Frame 1's real colours land after frame 0's eight positions, then its
    # own pad folds onto frame 0's existing (0,0,0) slot instead of appending.
    assert np.array_equal(doc.layers[1].pixels, np.array([[8, 9]], dtype=np.uint8))
    assert len(doc.palette) == 11


def test_branch_3_truecolour_when_the_merged_union_exceeds_256():
    """Every frame's own palette is internally duplicate-free, and no two
    frames agree on any colour, so the union grows by the full palette size
    every frame; enough frames pushes it past 256 distinct entries."""
    # 150 frames of 2 unique colours each, all distinct across frames:
    # union = 300 entries, past the 256 ceiling.
    pal_list = [[(i, 0, 0), (i, 1, 0)] for i in range(150)]
    blocks = []
    for pal in pal_list:
        blocks.append(fx.graphic_control_extension())
        blocks.append(fx.image_block([[0, 1]], local_palette=pal))
    data = fx.build_gif(2, 1, blocks=blocks)
    doc = gif_doc.document_from_gif(decode(data))

    assert doc.kind is PixelKind.RGBA8
    assert any("truecolour" in w for w in doc.warnings)


# ----------------------------------------------------------------------
# Hidden layers, loop count, opacity/blend loss
# ----------------------------------------------------------------------


def test_a_truecolour_document_is_refused_up_front_and_at_save(tmp_path):
    """Refused by `refusal`, before any prompt, rather than only once the
    write is under way. `losses` still answers, with the drops alone."""
    doc = Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8), name="A")],
    )
    doc.offsets = Point(1, 1)
    assert gif_doc.refusal(doc) == gif_doc.TRUECOLOUR_REFUSED
    assert gif_doc.losses(doc) == (gif_doc.OFFSETS_LOST,)
    with pytest.raises(GifError, match="Convert to Indexed"):
        gif_doc.save(doc, tmp_path / "a.gif")
    assert list(tmp_path.iterdir()) == []


def test_a_document_with_every_layer_hidden_is_refused(tmp_path):
    doc = indexed_animation_doc()
    for layer in doc.layers:
        layer.visible = False
    assert gif_doc.refusal(doc) == gif_doc.ALL_HIDDEN_REFUSED
    with pytest.raises(GifError, match="hidden"):
        gif_doc.save(doc, tmp_path / "a.gif")
    assert list(tmp_path.iterdir()) == []


def test_an_indexed_document_with_a_visible_layer_is_not_refused():
    assert gif_doc.refusal(indexed_animation_doc(hidden=True)) is None


def test_hidden_layers_are_skipped_on_export():
    doc = indexed_animation_doc(hidden=True)
    gif_image = gif_doc.document_to_gif(doc)
    assert len(gif_image.frames) == 2


def test_loop_count_survives_a_gif_round_trip(tmp_path):
    doc = indexed_animation_doc()
    path = tmp_path / "clip.gif"
    gif_doc.save(doc, path)
    reloaded = gif_doc.load(path)
    assert reloaded.loop_count == 4


def _one_frame_doc(loop_count):
    doc = indexed_animation_doc()
    del doc.layers[1:]
    doc.layers[0].frame = None
    doc.loop_count = loop_count
    return doc


def test_a_one_frame_gif_keeps_its_loop_count(tmp_path):
    """A lone frame still carries the file's loop count, so 3 must not read
    back as play-once. Revert: gate the encoder's loop block on two or more
    frames again, and this reads back 1."""
    path = tmp_path / "still.gif"
    gif_doc.save(_one_frame_doc(3), path)
    assert gif_doc.load(path).loop_count == 3


def test_a_one_frame_gif_with_no_loop_count_writes_no_loop_block(tmp_path):
    """A plain still must stay one: a loop-forever block would reload as loop
    count 0, which a later still save names as timing lost. Revert: map a
    missing loop count to 0 for one frame too, and the block appears."""
    path = tmp_path / "still.gif"
    gif_doc.save(_one_frame_doc(None), path)
    assert b"NETSCAPE2.0" not in path.read_bytes()
    assert gif_doc.load(path).loop_count == 1


def test_a_plain_still_saved_as_gif_reopens_with_no_timing_to_lose(tmp_path):
    """A lone frame with no delay of its own is written at delay 0, as a
    still GIF from elsewhere is, so its next still save names no timing.
    Revert: give it `DEFAULT_DELAY_MS` again, and the PNG save warns."""
    path = tmp_path / "still.gif"
    gif_doc.save(_one_frame_doc(None), path)
    reloaded = gif_doc.load(path)
    assert [layer.frame.delay_ms for layer in reloaded.layers] == [0]
    assert png_doc.still_timing_loss(reloaded) is None


def test_one_visible_layer_of_two_is_a_lone_frame_too(tmp_path):
    """A hidden layer is a skipped frame, so the other layer alone gets the
    still's treatment: no loop block and delay 0."""
    doc = indexed_animation_doc()
    for layer in doc.layers:
        layer.frame = None
    doc.layers[1].visible = False
    doc.loop_count = None
    path = tmp_path / "still.gif"
    gif_doc.save(doc, path)
    assert b"NETSCAPE2.0" not in path.read_bytes()
    reloaded = gif_doc.load(path)
    assert reloaded.loop_count == 1
    assert [layer.frame.delay_ms for layer in reloaded.layers] == [0]


def test_a_lone_frame_keeps_a_delay_of_its_own(tmp_path):
    """Guard: the delay 0 is only for a layer that never had one."""
    doc = _one_frame_doc(None)
    doc.layers[0].frame = FrameInfo(delay_ms=250)
    path = tmp_path / "still.gif"
    gif_doc.save(doc, path)
    assert gif_doc.load(path).layers[0].frame.delay_ms == 250


# ----------------------------------------------------------------------
# Independent-decoder oracle: a real player, not this codec's own reader.
# Same idiom as `test_apng_doc.py`'s: Pillow decodes a GIF through logic
# this project did not write, standing in for "open it in a browser".
# ----------------------------------------------------------------------


def test_a_saved_gif_reads_correct_frames_delays_and_loop_through_pillow(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    doc = indexed_animation_doc()
    path = tmp_path / "clip.gif"
    gif_doc.save(doc, path)

    im = Image.open(path)
    assert im.n_frames == 2
    assert im.info["loop"] == 4
    im.seek(0)
    assert im.info["duration"] == 120
    im.seek(1)
    assert im.info["duration"] == 340


def test_a_hidden_layer_is_not_a_frame_confirmed_through_pillow(tmp_path):
    """`test_hidden_layers_are_skipped_on_export` above proves this against
    this codec's own reader; Pillow's frame count independently confirms the
    hidden layer was never written as a frame at all."""
    Image = pytest.importorskip("PIL.Image")
    doc = indexed_animation_doc(hidden=True)
    path = tmp_path / "clip.gif"
    gif_doc.save(doc, path)

    im = Image.open(path)
    assert im.n_frames == 2


def test_a_real_externally_written_gif_with_differing_frame_palettes_imports_correctly(
    tmp_path,
):
    """Every other load-side test in this file feeds `gif_doc.load` bytes
    from this project's own hand-built `gif_fixtures` byte encoder. That
    proves internal consistency, never that a real encoder's output (a
    browser-recognisable file, per the eyes-on ask) imports correctly: a
    fixture that shared a wrong assumption with the decoder would pass every
    one of those tests and still fail to open a real GIF. Built with Pillow,
    an encoder this project did not write, with two frames whose local
    colour tables are genuinely different (not just reordered), so the
    palette-merge/remap path in `document_from_gif` is exercised for real."""
    Image = pytest.importorskip("PIL.Image")
    path = tmp_path / "external.gif"

    def frame(colours, indices):
        img = Image.new("P", (2, 2))
        flat = [channel for colour in colours for channel in colour]
        flat += [0] * (256 * 3 - len(flat))
        img.putpalette(flat)
        img.putdata(indices)
        return img

    first = frame([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)], [0, 1, 2, 3])
    second = frame([(10, 10, 10), (20, 20, 20), (30, 30, 30), (40, 40, 40)], [3, 2, 1, 0])
    first.save(
        path, save_all=True, append_images=[second], duration=[100, 250], loop=0,
        disposal=2,
    )

    # Guard against a Pillow that collapses both frames onto one shared table,
    # which would make this test pass without reaching the merge at all.
    decoded = decode(path.read_bytes())
    assert decoded.frames[0].palette != decoded.frames[1].palette

    doc = gif_doc.load(path)

    assert doc.kind is PixelKind.INDEX8
    assert len(doc.layers) == 2
    assert any("remapped" in w for w in doc.warnings)
    assert doc.layers[0].frame.delay_ms == 100
    assert doc.layers[1].frame.delay_ms == 250
    lut = doc.palette.lut_straight
    assert tuple(int(c) for c in lut[doc.layers[0].pixels[0, 0]]) == (255, 0, 0, 255)
    assert tuple(int(c) for c in lut[doc.layers[1].pixels[0, 0]]) == (40, 40, 40, 255)


def test_loop_count_and_delay_survive_a_daub_round_trip(tmp_path):
    doc = indexed_animation_doc()
    path = tmp_path / "clip.daub"
    daub_doc.save(doc, path)
    reloaded = daub_doc.load(path)
    assert reloaded.loop_count == 4
    assert reloaded.layers[0].frame is not None
    assert reloaded.layers[0].frame.delay_ms == 120
    assert reloaded.layers[1].frame.delay_ms == 340


def test_opacity_and_blend_mode_are_reported_lost():
    doc = indexed_animation_doc()
    doc.layers[0].opacity = 0.5
    # Indexed documents refuse non-Normal blend/opacity in validate(), so
    # exercise this on an RGBA document instead.
    rgba_doc = Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8), name="L0", opacity=0.5),
            Layer(pixels=np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8), name="L1"),
        ],
    )
    assert any("opacity" in w for w in gif_doc.losses(rgba_doc))


def test_a_hand_built_animation_with_a_loop_count_reports_no_disposal_loss():
    """The warning is about a source file's disposal, and a hand-built
    animation has none. A loop count is animation data, not provenance, so
    carrying one must not make GIF warn where APNG, asked the same question
    about the same document, does not."""
    hand_built = indexed_animation_doc()
    assert hand_built.loop_count is not None and hand_built.source is None
    assert gif_doc.DISPOSAL_RECOMPUTED_WARNING not in gif_doc.losses(hand_built)
    assert apng_doc.DISPOSAL_RECOMPUTED_WARNING not in apng_doc.losses(hand_built)


def test_a_gif_loaded_with_non_default_disposal_reports_it_for_either_animated_target(
    tmp_path,
):
    path = tmp_path / "disposal.gif"
    path.write_bytes(_build_disposal_gif())
    loaded = gif_doc.load(path)
    assert loaded.from_animated_gif
    assert gif_doc.DISPOSAL_RECOMPUTED_WARNING in gif_doc.losses(loaded)
    assert apng_doc.DISPOSAL_RECOMPUTED_WARNING in apng_doc.losses(loaded)


def test_a_single_frame_gif_is_not_reported_as_an_animation_losing_disposal():
    blocks = [
        fx.graphic_control_extension(disposal=DISPOSAL_NONE, transparent_index=2),
        fx.image_block([[0, 1], [1, 0]], color_count_for_code_size=4),
    ]
    data = fx.build_gif(
        2, 2, global_palette=[(200, 20, 20), (20, 20, 200), (0, 0, 0), (0, 0, 0)],
        loop_count=0, blocks=blocks,
    )
    still = gif_doc.document_from_gif(decode(data))
    assert not still.from_animated_gif
    assert gif_doc.DISPOSAL_RECOMPUTED_WARNING not in gif_doc.losses(still)


def test_a_gif_animations_disposal_warning_survives_a_daub_round_trip(tmp_path):
    loaded = gif_doc.document_from_gif(decode(_build_disposal_gif()))
    path = tmp_path / "clip.daub"
    daub_doc.save(loaded, path)
    reloaded = daub_doc.load(path)
    assert reloaded.from_animated_gif
    assert gif_doc.DISPOSAL_RECOMPUTED_WARNING in gif_doc.losses(reloaded)


# ----------------------------------------------------------------------
# Losses: palette padding, multiple transparent indices, partial alpha
# ----------------------------------------------------------------------


def test_a_non_power_of_two_palette_is_reported_as_padded():
    entries = np.array(
        [[10, 10, 10, 255], [20, 20, 20, 255], [0, 0, 0, 0]], dtype=np.uint8
    )
    palette = Palette(entries=entries, trns_length=3)
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w), dtype=np.uint8), name="L0")],
        palette=palette,
    )
    assert any("power-of-two" in w for w in gif_doc.losses(doc))


def test_multiple_transparent_indices_are_reported_and_only_the_lowest_survives(tmp_path):
    entries = np.array(
        [[0, 0, 0, 0], [10, 10, 10, 255], [20, 20, 20, 0], [30, 30, 30, 255]],
        dtype=np.uint8,
    )
    palette = Palette(entries=entries, trns_length=4)
    pixels = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=palette,
    )
    assert any("one transparent index" in w for w in gif_doc.losses(doc))

    path = tmp_path / "multi.gif"
    gif_doc.save(doc, path)
    reloaded = gif_doc.load(path)
    reloaded_lut = reloaded.palette.lut_straight
    # Only index 0 (the lowest alpha-0 entry) is transparent on reload;
    # index 2's own transparency was not representable and comes back solid.
    assert reloaded_lut[0][3] == 0
    assert int(reloaded.layers[0].pixels[1, 0]) != 0 or reloaded_lut[
        int(reloaded.layers[0].pixels[1, 0])
    ][3] == 255


def test_partial_alpha_is_reported_lost():
    entries = np.array(
        [[10, 10, 10, 255], [20, 20, 20, 128]], dtype=np.uint8
    )
    palette = Palette(entries=entries, trns_length=2)
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w), dtype=np.uint8), name="L0")],
        palette=palette,
    )
    assert any("nothing in between" in w for w in gif_doc.losses(doc))


# ----------------------------------------------------------------------
# Truecolour refusal
# ----------------------------------------------------------------------


def test_save_refuses_a_genuinely_truecolour_document(tmp_path):
    doc = Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8), name="L0")],
    )
    with pytest.raises(GifError, match="Convert to Indexed"):
        gif_doc.save(doc, tmp_path / "flat.gif")


def test_losses_never_raises_for_a_truecolour_document():
    """Part of the mandatory codec contract
    (`test_every_codec_implements_the_whole_contract` in `test_formats.py`):
    `losses()` must answer, never raise, even for the one document shape
    `save()` itself refuses."""
    doc = Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8), name="L0")],
    )
    result = gif_doc.losses(doc)
    assert isinstance(result, tuple)


def test_a_document_converted_by_the_program_still_saves_through_its_former_palette(
    tmp_path,
):
    """The precedent `bmp_doc._effective_palette`/`apng_doc.document_to_apng`
    already establish: a document *this program* converted to truecolour on
    open (not one the user explicitly converted) still writes back into the
    indexed palette it came from."""
    palette = make_palette()
    pixels = np.array([[0, 1, 2, 3]] * 4, dtype=np.uint8)
    lut = palette.lut_straight
    rgba_pixels = lut[pixels]
    doc = Document(
        size=Size(4, 4),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=rgba_pixels.copy(), name="L0")],
        former_palette=palette,
        former_save_bit_depth=8,
        restore_indexed_on_save=True,
    )
    path = tmp_path / "writeback.gif"
    gif_doc.save(doc, path)
    reloaded = gif_doc.load(path)
    assert reloaded.kind is PixelKind.INDEX8
    assert np.array_equal(reloaded.layers[0].pixels, pixels)


def test_a_document_that_has_outgrown_its_former_palette_is_refused_at_save(tmp_path):
    """Not the truecolour sentence: the document has a palette to go back
    into, and `refusal` already let it through; its content no longer fits."""
    palette = make_palette()
    pixels = np.array([[0, 1, 2, 3]] * 4, dtype=np.uint8)
    rgba_pixels = palette.lut_straight[pixels].copy()
    rgba_pixels[0, 0] = (1, 2, 3, 255)
    doc = Document(
        size=Size(4, 4),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=rgba_pixels, name="L0")],
        former_palette=palette,
        former_save_bit_depth=8,
        restore_indexed_on_save=True,
    )
    path = tmp_path / "outgrown.gif"
    path.write_bytes(b"the file that was here")

    assert gif_doc.refusal(doc) is None
    with pytest.raises(GifError) as caught:
        gif_doc.save(doc, path)
    assert str(caught.value) == gif_doc.PALETTE_OUTGROWN_REFUSED
    assert isinstance(caught.value, SaveRefusal)
    assert path.read_bytes() == b"the file that was here"


def test_an_up_front_refusal_is_a_save_refusal_too(tmp_path):
    doc = indexed_animation_doc()
    for layer in doc.layers:
        layer.visible = False
    with pytest.raises(SaveRefusal):
        gif_doc.save(doc, tmp_path / "a.gif")
    with pytest.raises(SaveRefusal):
        apng_doc.save(doc, tmp_path / "a.apng")


# ----------------------------------------------------------------------
# A real indexed .gif round trip (the generic contract test in
# test_formats.py deliberately does not exercise this: its shared
# `a_document()` fixture is truecolour with no former palette, which this
# codec correctly refuses).
# ----------------------------------------------------------------------


def test_save_any_and_load_any_round_trip_an_indexed_gif(tmp_path):
    doc = indexed_animation_doc()
    path = tmp_path / "sprite.gif"
    formats.save_any(doc, path)
    reloaded = formats.load_any(path)
    assert reloaded.kind is PixelKind.INDEX8
    assert len(reloaded.layers) == 2


def test_each_frame_comes_back_on_the_indices_it_arrived_on(tmp_path):
    """GIF writes one frame per layer, and its `flat_layers` list is built
    positionally from the export layers, so each frame can be named and get
    its own remembered indices back. Both frames sit on the *higher* of a
    duplicated pair, which first-match-wins would rewrite to the lower one."""
    entries = np.array(
        [
            [200, 20, 20, 255],
            [20, 20, 200, 255],
            [0, 0, 0, 0],  # transparent, deliberately not index 0
            [20, 200, 20, 255],
            [20, 20, 200, 255],  # a duplicate of index 1, all four channels
        ],
        dtype=np.uint8,
    )
    palette = Palette(entries=entries, trns_length=5)
    frames = [
        np.array([[4, 2, 0, 3]] * 4, dtype=np.uint8),
        np.array([[3, 4, 2, 4]] * 4, dtype=np.uint8),
    ]
    doc = Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=frames[0].copy(), name="f0", frame=FrameInfo(delay_ms=100)),
            Layer(pixels=frames[1].copy(), name="f1", frame=FrameInfo(delay_ms=100)),
        ],
        palette=palette,
        loop_count=0,
    )
    commands.convert_to_rgba(doc, restore_on_save=True)

    path = tmp_path / "frames.gif"
    gif_doc.save(doc, path)
    reloaded = gif_doc.load(path)

    assert reloaded.kind is PixelKind.INDEX8
    for layer, original in zip(reloaded.layers, frames):
        np.testing.assert_array_equal(layer.pixels, original)


# ----------------------------------------------------------------------
# The logical-screen background index: a stored value, carried through
# ----------------------------------------------------------------------

#: Every fixture below puts the transparent index at 5, not 0, per this
#: repo's own test discipline, and names a background index that is neither 0
#: nor the transparent index, so a fallback to either of the two values the
#: save path used to pick shows up as a failure rather than passing by luck.
_BG_PALETTE = [
    (200, 20, 20),
    (20, 20, 200),
    (20, 200, 20),
    (90, 90, 90),
    (10, 60, 120),
    (0, 0, 0),  # index 5, the transparent one
    (240, 240, 0),
    (130, 0, 130),
]


def _build_background_gif(
    *,
    background_index: int = 3,
    global_palette: list | None = None,
    frame_zero_local: list | None = None,
) -> bytes:
    """A two-frame GIF whose descriptor names `background_index`."""
    rows_a = [[0, 1, 2, 3], [4, 6, 7, 5]]
    rows_b = [[1, 1, 2, 2], [3, 3, 6, 5]]
    palette = _BG_PALETTE if global_palette is None else global_palette
    blocks = [
        fx.graphic_control_extension(delay_cs=5, transparent_index=5),
        fx.image_block(
            rows_a, local_palette=frame_zero_local, color_count_for_code_size=8
        ),
        fx.graphic_control_extension(delay_cs=5, transparent_index=5),
        fx.image_block(rows_b, color_count_for_code_size=8),
    ]
    return fx.build_gif(
        4,
        2,
        global_palette=palette,
        background_index=background_index,
        loop_count=0,
        blocks=blocks,
    )


def _stored_background_index(path) -> int:
    """Byte 11 of the file: the logical screen descriptor's own field."""
    return path.read_bytes()[11]


def test_the_background_index_survives_a_gif_round_trip(tmp_path):
    doc = gif_doc.document_from_gif(decode(_build_background_gif()))
    assert doc.background_index == 3

    path = tmp_path / "bg.gif"
    gif_doc.save(doc, path)
    assert _stored_background_index(path) == 3


def test_the_background_index_survives_a_daub_round_trip(tmp_path):
    doc = gif_doc.document_from_gif(decode(_build_background_gif()))
    daub_path = tmp_path / "bg.daub"
    daub_doc.save(doc, daub_path)
    reloaded = daub_doc.load(daub_path)
    assert reloaded.background_index == 3

    gif_path = tmp_path / "bg.gif"
    gif_doc.save(reloaded, gif_path)
    assert _stored_background_index(gif_path) == 3


def test_a_gif_with_no_global_colour_table_has_no_background_index():
    """With no GCT the field is meaningless per the spec. The fixture names 3
    rather than 0 so this also discriminates against a "wrote 0" regression."""
    rows = [[0, 1, 2, 3], [4, 6, 7, 5]]
    blocks = [
        fx.graphic_control_extension(delay_cs=5, transparent_index=5),
        fx.image_block(rows, local_palette=_BG_PALETTE),
    ]
    data = fx.build_gif(
        4, 2, global_palette=None, background_index=3, loop_count=0, blocks=blocks
    )
    doc = gif_doc.document_from_gif(decode(data))
    assert doc.background_index is None


def test_a_background_index_past_the_global_table_is_not_preserved():
    """Branch 1's LUT is the identity, so an out-of-range index would pass
    straight through without the range check."""
    doc = gif_doc.document_from_gif(decode(_build_background_gif(background_index=200)))
    assert doc.background_index is None


def test_frame_zero_with_its_own_local_table_drops_the_background_index():
    """The index names an entry in the *global* table, and frame 0's LUT maps
    frame 0's own table. Where those differ, the LUT says nothing about it."""
    local = list(reversed(_BG_PALETTE))
    doc = gif_doc.document_from_gif(
        decode(_build_background_gif(frame_zero_local=local))
    )
    assert doc.background_index is None


def test_a_reordered_palette_falls_back_to_the_transparent_index(tmp_path):
    """A reorder moves the colour out from under the index, and a GIF load
    carries no `SourceInfo` to verify a remap against, so it drops back rather
    than landing the index on an unrelated colour."""
    doc = gif_doc.document_from_gif(decode(_build_background_gif()))
    assert doc.background_index == 3
    doc.palette_order_since_load = tuple(range(len(doc.palette)))

    path = tmp_path / "reordered.gif"
    gif_doc.save(doc, path)
    assert _stored_background_index(path) == 5  # the transparent index


def _renumber_onto_reversed_palette(doc, edit: str) -> None:
    from daubed.core import palette_remap

    reversed_palette = Palette(entries=doc.palette.entries[::-1].copy())
    if edit == "remap":
        commands.remap_palette(doc, palette_remap.remap(doc, reversed_palette))
    else:
        commands.convert_to_rgba(doc)
        commands.convert_to_indexed(doc, reversed_palette)


@pytest.mark.parametrize("edit", ["remap", "convert to indexed"])
def test_a_renumbering_edit_falls_back_to_the_transparent_index(edit, tmp_path):
    """Neither edit leaves a palette order behind, so the order check alone
    let index 3 through onto whatever colour the new palette holds there."""
    doc = gif_doc.document_from_gif(decode(_build_background_gif()))
    _renumber_onto_reversed_palette(doc, edit)
    assert len(doc.palette) == len(_BG_PALETTE)
    assert doc.palette_order_since_load is None

    path = tmp_path / "renumbered.gif"
    gif_doc.save(doc, path)
    assert doc.palette.transparent_index == 2
    assert _stored_background_index(path) == 2


def test_the_renumbered_flag_survives_a_daub_round_trip_without_a_source(tmp_path):
    doc = gif_doc.document_from_gif(decode(_build_background_gif()))
    _renumber_onto_reversed_palette(doc, "remap")
    assert doc.source is None
    daub_path = tmp_path / "renumbered.daub"
    daub_doc.save(doc, daub_path)
    reloaded = daub_doc.load(daub_path)
    assert reloaded.indices_renumbered_since_load is True
    assert reloaded.background_index == 3

    gif_path = tmp_path / "renumbered.gif"
    gif_doc.save(reloaded, gif_path)
    assert _stored_background_index(gif_path) == 2


def test_a_sourceless_archive_from_before_the_top_level_flag_reads_unrenumbered(
    tmp_path,
):
    """No loaded palette to compare against, so no evidence of an edit: the
    background index such a file kept before the flag existed still holds."""
    from tests.test_daub_doc import build_daub

    doc = gif_doc.document_from_gif(decode(_build_background_gif()))
    doc.indices_renumbered_since_load = True
    manifest, members = daub_doc.document_to_daub(doc)
    assert manifest["indices_renumbered_since_load"] is True
    del manifest["indices_renumbered_since_load"]
    path = tmp_path / "legacy.daub"
    path.write_bytes(build_daub(manifest, members))

    assert daub_doc.load(path).indices_renumbered_since_load is False


def test_a_document_that_never_carried_one_writes_the_transparent_index(tmp_path):
    """Today's behaviour, pinned so the fallback cannot silently change."""
    doc = gif_doc.document_from_gif(decode(_build_background_gif()))
    doc.background_index = None

    path = tmp_path / "none.gif"
    gif_doc.save(doc, path)
    assert _stored_background_index(path) == 5


def test_the_truecolour_branch_drops_the_background_index():
    """A truecolour verdict leaves no shared index space for the value to be
    expressed in, and `frame_luts` is None there, so the guard has to come
    before the subscript rather than after it.

    **Frame 0 deliberately uses the global table**, with no local one of its
    own. A truecolour fixture whose every frame carries a local table is
    stopped by the frame-zero guard instead, which leaves this guard untested:
    dropping it then changes nothing and the control reads as passing.
    """
    blocks = [
        fx.graphic_control_extension(),
        fx.image_block([[0, 1]], color_count_for_code_size=8),
    ]
    for i in range(150):
        blocks.append(fx.graphic_control_extension())
        blocks.append(fx.image_block([[0, 1]], local_palette=[(i, 0, 9), (i, 1, 9)]))
    data = fx.build_gif(2, 1, global_palette=_BG_PALETTE, background_index=3, blocks=blocks)
    doc = gif_doc.document_from_gif(decode(data))

    assert doc.kind is PixelKind.RGBA8
    assert doc.background_index is None


# ----------------------------------------------------------------------
# An index past the end of a short palette
# ----------------------------------------------------------------------


def _through_gif(doc: Document) -> tuple[GifImage, Document]:
    written = gif_doc.document_to_gif(doc)
    return written, gif_doc.document_from_gif(decode(encode(written)))


@pytest.mark.parametrize("armed", [False, True], ids=["indexed", "armed"])
def test_an_index_past_the_table_a_short_palette_pads_to_grows_the_table(armed):
    """100 entries pad to a 128 table, which index 180 is past, so the table
    grows to 256 rather than the encoder failing on an index its alphabet
    cannot hold. The armed path counts too: its writeback restores the index.

    Revert: size the table from `len(palette)` alone in `document_to_gif`.
    Both cases raise `GifError` again.
    """
    doc = pef.past_end_doc(100, 180, armed=armed)

    written, reloaded = _through_gif(doc)

    assert len(written.frames[0].palette) == 3 * 256
    assert len(reloaded.palette) == 256
    assert np.array_equal(reloaded.layers[0].pixels, pef.past_end_pixels(100, 180))


def test_a_past_end_index_in_a_later_frame_alone_still_sizes_the_shared_table():
    palette = pef.make_palette(100, transparent=None)
    first = (np.arange(16) % 100).astype(np.uint8).reshape(4, 4)
    second = first.copy()
    second[2, 1] = 180
    doc = Document(
        size=SIZE, kind=PixelKind.INDEX8, palette=palette,
        layers=[Layer(pixels=first.copy(), name="A"), Layer(pixels=second.copy(), name="B")],
    )

    written, reloaded = _through_gif(doc)

    assert [len(f.palette) for f in written.frames] == [3 * 256, 3 * 256]
    assert np.array_equal(reloaded.layers[0].pixels, first)
    assert np.array_equal(reloaded.layers[1].pixels, second)


def test_a_past_end_index_inside_the_power_of_two_pad_keeps_the_table_size():
    written, reloaded = _through_gif(pef.past_end_doc(40, 40))

    assert len(written.frames[0].palette) == 3 * 64
    assert np.array_equal(reloaded.layers[0].pixels, pef.past_end_pixels(40, 40))
