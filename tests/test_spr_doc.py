"""The Document <- Quake sprite bridge: frames as layers on an origin-aligned
canvas, delays only for a one-group sprite, and MIPTEX's palette seam.

Pixels avoid index 255 except where a test is about it, and one fixture puts
index 0 inside a frame, so padding with zeros instead of the transparent
index cannot pass by accident.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from daubed.core.frames import is_animation
from daubed.core.geometry import Point, Size
from daubed.core.layer import PixelKind
from daubed.io import formats, spr_doc
from daubed.io.spr_codec import SprError
from tests.spr_fixtures import ANGLED, build_spr, frame, group, single, solid

PAD = 255

FRAME0 = [[10, 11, 12]]
FRAME1 = [[20, 21], [22, 23], [24, 25]]


def _write(tmp_path, data, name="s.spr"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _two_offset_frames():
    # Frame 1, not frame 0, holds the union's min x and max y.
    return build_spr([single(frame(1, 0, FRAME0)), single(frame(-1, 2, FRAME1))])


def test_frames_land_on_the_union_canvas_with_y_up(tmp_path):
    doc = spr_doc.load(_write(tmp_path, _two_offset_frames()))
    assert doc.size == Size(5, 3)
    expected0 = np.full((3, 5), PAD, dtype=np.uint8)
    expected0[2, 2:5] = FRAME0[0]
    expected1 = np.full((3, 5), PAD, dtype=np.uint8)
    expected1[0:3, 0:2] = FRAME1
    assert doc.layers[0].pixels.tolist() == expected0.tolist()
    assert doc.layers[1].pixels.tolist() == expected1.tolist()


def test_offsets_are_the_sprite_origin_on_the_canvas(tmp_path):
    doc = spr_doc.load(_write(tmp_path, _two_offset_frames()))
    assert doc.offsets == Point(1, 2)


def test_a_single_and_a_group_give_one_layer_per_leaf_frame_bottom_first(tmp_path):
    data = build_spr(
        [
            single(frame(0, 0, solid(1, 1, 1))),
            group([0.1, 0.2, 0.3], [frame(0, 0, solid(1, 1, v)) for v in (2, 3, 4)]),
        ]
    )
    doc = spr_doc.load(_write(tmp_path, data))
    assert [int(layer.pixels[0, 0]) for layer in doc.layers] == [1, 2, 3, 4]
    names = [layer.name for layer in doc.layers]
    assert len(set(names)) == 4
    assert names[0] == "frame 0"
    assert names[1:] == [f"frame 1, group frame {i}" for i in range(3)]
    assert all(layer.visible for layer in doc.layers)


def test_angled_frames_are_named_by_angle(tmp_path):
    frames = [frame(0, 0, solid(1, 1, i)) for i in range(8)]
    data = build_spr([group([0.1 * (i + 1) for i in range(8)], frames, kind=ANGLED)])
    doc = spr_doc.load(_write(tmp_path, data))
    assert [layer.name for layer in doc.layers] == [f"frame 0, angle {i}" for i in range(8)]
    assert not is_animation(doc)


def test_a_one_group_sprite_takes_delays_from_cumulative_intervals(tmp_path):
    frames = [frame(0, 0, solid(1, 1, v)) for v in (1, 2, 3)]
    doc = spr_doc.load(_write(tmp_path, build_spr([group([0.1, 0.3, 0.6], frames)])))
    assert [layer.frame.delay_ms for layer in doc.layers] == [100, 200, 300]
    assert doc.loop_count is None
    assert doc.warnings == []


def test_a_mixed_sprite_is_not_an_animation(tmp_path):
    data = build_spr(
        [
            single(frame(0, 0, solid(1, 1, 1))),
            group([0.1, 0.2], [frame(0, 0, solid(1, 1, 2)), frame(0, 0, solid(1, 1, 3))]),
        ]
    )
    doc = spr_doc.load(_write(tmp_path, data))
    assert all(layer.frame is None for layer in doc.layers)
    assert not is_animation(doc)


@pytest.mark.parametrize(
    "intervals",
    [[0.2, 0.1], [-0.5, 0.3], [math.inf, 1.0], [math.nan, 1.0], [0.1, math.inf], [0.1, 3e30]],
)
def test_bad_group_intervals_give_no_delays_and_one_warning(tmp_path, intervals):
    frames = [frame(0, 0, solid(1, 1, 1)), frame(0, 0, solid(1, 1, 2))]
    doc = spr_doc.load(_write(tmp_path, build_spr([group(intervals, frames)])))
    assert all(layer.frame is None for layer in doc.layers)
    assert len(doc.warnings) == 1
    assert "not rising positive times" in doc.warnings[0]


def test_index_zero_in_a_frame_stays_distinct_from_the_padding(tmp_path):
    data = build_spr([single(frame(0, 0, [[0, 0]])), single(frame(0, 2, [[7]]))])
    doc = spr_doc.load(_write(tmp_path, data))
    pixels = doc.layers[0].pixels
    assert pixels[2, 0] == 0 and pixels[2, 1] == 0
    assert (pixels[0:2, :] == PAD).all()
    assert doc.palette.alphas[0] == 255


def test_the_placeholder_ramp_is_opaque_except_index_255(tmp_path):
    doc = spr_doc.load(_write(tmp_path, _two_offset_frames()))
    assert spr_doc.NEEDS_PALETTE_ATTACH is True
    assert doc.kind is PixelKind.INDEX8
    assert len(doc.palette) == 256
    assert doc.palette.transparent_indices == (255,)
    assert (doc.palette.alphas[:255] == 255).all()


def test_an_ordinary_sprite_loads_with_no_warning(tmp_path):
    doc = spr_doc.load(_write(tmp_path, _two_offset_frames()))
    assert doc.warnings == []


def test_several_dropped_things_make_exactly_one_warning_naming_each(tmp_path):
    data = build_spr(
        [
            single(frame(0, 0, solid(1, 1, 1))),
            group([0.1, 0.2], [frame(0, 0, solid(1, 1, 2)), frame(0, 0, solid(1, 1, 3))]),
        ],
        sprite_type=3,
    )
    doc = spr_doc.load(_write(tmp_path, data))
    assert len(doc.warnings) == 1
    assert "frame groups' timing" in doc.warnings[0]
    assert "oriented orientation" in doc.warnings[0]


def test_an_angled_group_not_of_eight_still_loads_and_is_named(tmp_path):
    frames = [frame(0, 0, solid(1, 1, i)) for i in range(3)]
    data = build_spr([group([0.1, 0.2, 0.3], frames, kind=ANGLED)], sync_type=1)
    doc = spr_doc.load(_write(tmp_path, data))
    assert len(doc.layers) == 3
    (warning,) = doc.warnings
    assert "entry 0 is an angled group not of 8 frames" in warning
    assert "random animation start" in warning


def test_many_wrong_angled_groups_make_one_short_clause(tmp_path):
    entries = [
        group([0.1], [frame(0, 0, solid(1, 1, 1))], kind=ANGLED) for _ in range(50)
    ]
    doc = spr_doc.load(_write(tmp_path, build_spr(entries)))
    (warning,) = doc.warnings
    assert "50 angled groups are not of 8 frames" in warning
    assert len(warning) < 300


def test_an_undefined_sync_type_is_named(tmp_path):
    data = build_spr([single(frame(0, 0, solid(1, 1, 1)))], sync_type=7)
    (warning,) = spr_doc.load(_write(tmp_path, data)).warnings
    assert "sync type 7" in warning


def test_a_hostile_file_fails_with_a_sentence_through_load_any(tmp_path):
    data = build_spr(
        [single(frame(-(2**30), 0, solid(1, 1, 0))), single(frame(2**30, 0, solid(1, 1, 0)))]
    )
    with pytest.raises(SprError, match="pixels a side"):
        formats.load_any(_write(tmp_path, data))


def test_spr_is_registered_read_only_and_not_layered_or_animated():
    assert formats.codec_for("a.spr") is spr_doc
    assert not formats.keeps_layers("a.spr")
    assert not formats.is_animated("a.spr")


# ----------------------------------------------------------------------
# Through the window and the batch runner
# ----------------------------------------------------------------------


def _palette_lmp(tmp_path):
    path = tmp_path / "palette.lmp"
    path.write_bytes(bytes(c for i in range(256) for c in (i, 255 - i, (i * 7) % 256)))
    return path


def _through_the_window(monkeypatch, palette_answer: str = ""):
    from PyQt5.QtWidgets import QMessageBox

    from daubed.ui import main_window

    boxes = []
    monkeypatch.setattr(
        main_window.QFileDialog, "getOpenFileName", lambda *a, **k: (palette_answer, "")
    )
    for name in ("question", "critical", "warning", "information"):
        monkeypatch.setattr(
            QMessageBox, name, staticmethod(lambda _p, t, *a, **k: boxes.append(t))
        )
    return boxes


def test_an_attached_palette_keeps_index_255_transparent(window, tmp_path, monkeypatch):
    path = _write(tmp_path, _two_offset_frames())
    palette = _palette_lmp(tmp_path)
    boxes = _through_the_window(monkeypatch, str(palette))

    assert window.load_path(path) is True

    document = window.document
    assert boxes == []
    assert document.palette.entries[:, :3].tobytes() == palette.read_bytes()
    assert document.palette.transparent_indices == (255,)
    assert len(document.layers) == 2


def test_a_cancelled_attach_leaves_the_sprite_indexed_even_opening_as_truecolour(
    window, tmp_path, monkeypatch
):
    # This `window` has no settings store, so the preference's setter is a no-op.
    monkeypatch.setattr(type(window), "open_indexed_as_truecolour", property(lambda _s: True))
    assert window.open_indexed_as_truecolour is True
    path = _write(tmp_path, _two_offset_frames())
    _through_the_window(monkeypatch, "")

    assert window.load_path(path) is True

    assert window.document.kind is PixelKind.INDEX8


def test_the_batch_palette_option_recolours_every_frame(tmp_path, capsys):
    from daubed import batch

    sprite = _write(tmp_path, _two_offset_frames())
    palette = _palette_lmp(tmp_path)
    script = tmp_path / "show.py"
    script.write_text(
        "import json\n"
        "d = daub.document\n"
        "print(json.dumps({'layers': len(d.layers),"
        " 'rgb': d.palette.entries[:, :3].tolist(),"
        " 'a255': int(d.palette.alphas[255])}))\n"
    )
    code = batch.main(
        ["daubed", "--run-script", str(script), "--palette", str(palette), str(sprite)]
    )
    assert code == batch.EXIT_OK
    seen = json.loads(capsys.readouterr().out)
    assert seen["layers"] == 2
    assert bytes(c for row in seen["rgb"] for c in row) == palette.read_bytes()
    assert seen["a255"] == 0
