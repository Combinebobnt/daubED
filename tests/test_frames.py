"""The shared frame-sequence rules in `core/frames.py`, and the whole-image
edits that must carry each layer's frame delay across the layer they replace.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import geom_ops, palette_remap
from daubed.core.document import Document
from daubed.core.frames import GROUPS_LOST, frame_position, frame_sequence, is_animation
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.io import apng_doc, formats, gif_doc, ora_doc, png_doc, webp_doc

SIZE = Size(4, 3)
TRANSPARENT = 5


def make_palette() -> Palette:
    entries = np.array(
        [
            [200, 20, 20, 255],
            [20, 20, 200, 255],
            [20, 200, 20, 255],
            [220, 220, 20, 255],
            [20, 220, 220, 255],
            [0, 0, 0, 0],
            [120, 60, 30, 255],
            [250, 250, 250, 255],
        ],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=TRANSPARENT + 1)


def indexed_layer(value: int, name: str, *, delay: int | None, visible=True) -> Layer:
    pixels = np.full((SIZE.h, SIZE.w), value, dtype=np.uint8)
    pixels[0, 0] = TRANSPARENT
    frame = FrameInfo(delay_ms=delay) if delay is not None else None
    return Layer(pixels=pixels, name=name, visible=visible, frame=frame)


def hand_built_animation(*, loop_count: int | None = None) -> Document:
    """Delays set by hand and no loop count: nothing here came from a file."""
    layers = [
        indexed_layer(0, "a", delay=120),
        indexed_layer(1, "hidden", delay=990, visible=False),
        indexed_layer(2, "b", delay=340),
        indexed_layer(3, "c", delay=60),
    ]
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=layers,
        palette=make_palette(),
        loop_count=loop_count,
    )


def still(n: int = 3) -> Document:
    layers = [indexed_layer(i, f"l{i}", delay=None) for i in range(n)]
    return Document(
        size=SIZE, kind=PixelKind.INDEX8, layers=layers, palette=make_palette()
    )


# ----------------------------------------------------------------------
# The sequence
# ----------------------------------------------------------------------


def test_the_sequence_runs_bottom_up_and_skips_hidden_layers():
    assert frame_sequence(hand_built_animation()) == [0, 2, 3]


def test_every_layer_of_an_all_visible_stack_is_a_frame_in_order():
    assert frame_sequence(still(4)) == [0, 1, 2, 3]


def test_an_all_hidden_stack_has_no_frames():
    doc = still(2)
    for layer in doc.layers:
        layer.visible = False
    assert frame_sequence(doc) == []


def test_frame_position_counts_visible_layers_below_and_is_none_when_hidden():
    doc = hand_built_animation()
    assert [frame_position(doc, i) for i in range(4)] == [0, None, 1, 2]


def test_frame_position_refuses_an_index_outside_the_stack():
    with pytest.raises(IndexError):
        frame_position(still(2), 2)


# ----------------------------------------------------------------------
# is_animation
# ----------------------------------------------------------------------


def test_a_plain_still_is_not_an_animation():
    assert not is_animation(still())


@pytest.mark.parametrize("loop_count", [0, 1, 4])
def test_a_loop_count_alone_makes_an_animation(loop_count):
    assert is_animation(Document(**_still_fields(), loop_count=loop_count))


def test_a_delay_on_a_visible_layer_alone_makes_an_animation():
    doc = still()
    doc.layers[1].frame = FrameInfo(delay_ms=100)
    assert doc.loop_count is None
    assert is_animation(doc)


def test_a_delay_on_a_hidden_layer_alone_still_makes_an_animation():
    doc = still()
    doc.layers[2].visible = False
    doc.layers[2].frame = FrameInfo(delay_ms=100)
    assert is_animation(doc)


def test_a_recorded_delay_edit_makes_a_still_an_animation_until_undone():
    """Through the real command, not a direct field write: the ORA save then
    says the timing will be lost, and undo takes the document back to a still."""
    doc = still()
    assert ora_doc.ANIMATION_LOST not in ora_doc.losses(doc)

    commands.set_layer_field(doc, 1, "frame", FrameInfo(delay_ms=150))
    assert is_animation(doc)
    assert ora_doc.ANIMATION_LOST in ora_doc.losses(doc)

    doc.history.undo(doc)
    assert not is_animation(doc)
    assert ora_doc.ANIMATION_LOST not in ora_doc.losses(doc)


def _still_fields() -> dict:
    doc = still()
    return {
        "size": doc.size,
        "kind": doc.kind,
        "layers": doc.layers,
        "palette": doc.palette,
    }


# ----------------------------------------------------------------------
# A hand-built animation through the animated codecs
# ----------------------------------------------------------------------


@pytest.mark.parametrize("codec", [gif_doc, apng_doc], ids=["gif", "apng"])
def test_a_hand_built_animation_round_trips_its_frames(tmp_path, codec):
    doc = hand_built_animation()
    path = tmp_path / f"anim.{'gif' if codec is gif_doc else 'apng'}"
    codec.save(doc, path)
    reloaded = codec.load(path)

    assert [layer.frame.delay_ms for layer in reloaded.layers] == [120, 340, 60]
    for got, want in zip(reloaded.layers, [doc.layers[i] for i in frame_sequence(doc)]):
        assert np.array_equal(got.pixels, want.pixels)
    # `None` was never stated, and every animated exporter writes it as forever.
    assert reloaded.loop_count == 0


@pytest.mark.parametrize("extension", ["apng", "gif", "webp"])
@pytest.mark.parametrize("opacity,mode", [
    (1.0, None), (0.5, None), (1.0, BlendMode.NORMAL),
])
def test_animated_export_losses_name_only_nondefault_group_compositing(extension, opacity, mode):
    doc = as_truecolour(hand_built_animation())
    outer = LayerGroup(next_uid(), "Outer")
    inner = LayerGroup(next_uid(), "Inner", parent=outer.uid, opacity=opacity, blend_mode=mode)
    doc.layer_groups = (outer, inner)
    doc.layers[2].set_group(inner.uid)
    doc.validate()

    drops = formats.losses_for(doc, f"anim.{extension}")

    assert (GROUPS_LOST in drops) == (opacity != 1.0 or mode is not None)


def test_lone_apng_frame_drops_group_fade_while_flat_stills_keep_it(tmp_path):
    doc = as_truecolour(hand_built_animation())
    doc.layers[:] = doc.layers[:1]
    group = LayerGroup(next_uid(), "Fade", opacity=0.5)
    doc.layer_groups = (group,)
    doc.layers[0].set_group(group.uid)

    assert apng_doc.losses(doc) == (GROUPS_LOST,)
    assert GROUPS_LOST not in png_doc.losses(doc)
    assert GROUPS_LOST not in webp_doc.losses(doc, animated=False)
    assert apng_doc.document_to_apng(doc).frames[0].pixels[0, 1, 3] == 255
    apng_still = tmp_path / "still.png"
    png_doc.save(doc, apng_still)
    assert png_doc.load(apng_still).layers[0].pixels[0, 1, 3] == 128
    webp_still = tmp_path / "still.webp"
    webp_doc.save(doc, webp_still, animated=False)
    assert webp_doc.load(webp_still).layers[0].pixels[0, 1, 3] == 128


# ----------------------------------------------------------------------
# Whole-image edits that replace every layer keep each one's delay
# ----------------------------------------------------------------------


def _rotate(doc: Document) -> None:
    geometry = geom_ops.rotated_quarter(doc, clockwise=True)
    commands.apply_geometry(doc, geometry, description="Rotate")


def _to_rgba(doc: Document) -> None:
    commands.convert_to_rgba(doc)


def _to_indexed(doc: Document) -> None:
    commands.convert_to_indexed(doc, make_palette())


def _reorder(doc: Document) -> None:
    commands.reorder_palette(doc, (7, 6, 5, 4, 3, 2, 1, 0))


def _remap(doc: Document) -> None:
    target = make_palette()
    entries = target.entries.copy()
    entries[0] = (90, 10, 10, 255)
    prepared = palette_remap.remap(doc, Palette(entries=entries, trns_length=TRANSPARENT + 1))
    assert prepared is not None
    commands.remap_palette(doc, prepared)


@pytest.mark.parametrize(
    "edit",
    [_rotate, _to_rgba, _to_indexed, _reorder, _remap],
    ids=["rotate", "to-rgba", "to-indexed", "palette-reorder", "palette-remap"],
)
def test_a_whole_image_edit_keeps_every_layer_frame_delay(edit):
    doc = hand_built_animation(loop_count=3)
    if edit is _to_indexed:
        doc = as_truecolour(doc)
    before_layers = list(doc.layers)
    before = [layer.frame for layer in doc.layers]

    edit(doc)

    # New layer objects replaced the old ones, or this would prove nothing.
    assert all(new is not old for new, old in zip(doc.layers, before_layers))
    assert [layer.frame for layer in doc.layers] == before
    assert frame_sequence(doc) == [0, 2, 3]

    doc.history.undo(doc)
    assert [layer.frame for layer in doc.layers] == before


def as_truecolour(doc: Document) -> Document:
    """The same stack built directly as RGBA, so a to-indexed conversion is
    the only replacement the test goes through."""
    lut = doc.palette.lut_straight
    layers = [
        Layer(
            pixels=np.ascontiguousarray(lut[layer.pixels]),
            name=layer.name,
            visible=layer.visible,
            frame=layer.frame,
        )
        for layer in doc.layers
    ]
    return Document(
        size=doc.size, kind=PixelKind.RGBA8, layers=layers, loop_count=doc.loop_count
    )
