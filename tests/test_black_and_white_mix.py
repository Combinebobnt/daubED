"""Greyscale Mix: a Rec.601 luma or Luminance grey with a signed offset per
hue range.

The shared behaviour (selection refusal, one history item, alpha and indices
untouched) is covered alongside the other recolouring adjustments in
`test_colorize_tint.py`. This file holds the maths for Rec.601 luma; the
Luminance maths is in `test_greyscale_luminance.py`.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from daubed import preset_store
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.greyscale import luminance_rgb
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_ops import RANGE_NAMES, hue_weighted_luma_rgb, luma_rgb
from daubed.ops.black_and_white import BlackAndWhiteOperation
from daubed.ops.black_and_white_mix import (
    METHOD_LUMINANCE,
    METHOD_REC601_LUMA,
    BlackAndWhiteMixOperation,
)


def _offsets(**named):
    return tuple(named.get(name, 0) for name in RANGE_NAMES)


def _grey(rgb, **named):
    out = hue_weighted_luma_rgb(np.array(rgb, dtype=np.uint8), _offsets(**named))
    assert out[0] == out[1] == out[2]
    return int(out[0])


def test_zero_offsets_equal_black_and_white_on_every_colour():
    """Exhaustive over all 2^24 colours, one red plane at a time. Re-deriving
    luma from absolute weights instead of correcting `luma_values` is off by
    one on a few thousand colours, (0, 46, 57) among them."""
    axis = np.arange(256, dtype=np.uint8)
    green, blue = np.meshgrid(axis, axis, indexing="ij")
    zero = (0,) * 6
    wrong = []
    for red in range(256):
        rgb = np.stack([np.full_like(green, red), green, blue], axis=-1)
        bad = np.argwhere((hue_weighted_luma_rgb(rgb, zero) != luma_rgb(rgb)).any(axis=-1))
        wrong.extend((red, int(g), int(b)) for g, b in bad[:3])
    assert not wrong, f"first mismatches: {wrong[:10]}"


def test_greys_never_move():
    rng = np.random.default_rng(391)
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    for _ in range(20):
        offsets = tuple(int(v) for v in rng.integers(-200, 201, 6))
        np.testing.assert_array_equal(hue_weighted_luma_rgb(greys, offsets), greys)


def test_pure_red_answers_to_reds():
    assert _grey((255, 0, 0), reds=20) == round(255 * 0.499)


def test_pure_yellow_answers_to_yellows_and_not_to_reds():
    assert _grey((255, 255, 0), yellows=-50) == round(255 * 0.386)
    assert _grey((255, 255, 0), reds=100, greens=-100) == _grey((255, 255, 0))


@pytest.mark.parametrize(
    "rgb, own, others",
    [
        ((0, 255, 255), "cyans", ("magentas", "yellows")),
        ((255, 0, 255), "magentas", ("cyans", "yellows")),
        ((255, 0, 0), "reds", ("greens", "blues", "magentas", "yellows")),
        ((0, 255, 0), "greens", ("reds", "blues", "cyans", "yellows")),
        ((0, 0, 255), "blues", ("reds", "greens", "cyans", "magentas")),
    ],
)
def test_each_pure_hue_answers_to_its_own_range_only(rgb, own, others):
    base = _grey(rgb)
    assert _grey(rgb, **{own: 50}) > base
    assert _grey(rgb, **{own: -50}) < base
    for other in others:
        assert _grey(rgb, **{other: 100}) == base


def test_a_mixed_colour_answers_to_both_of_its_terms_by_their_widths():
    """(200, 100, 40): luma 123.06, plus (100 - 40) * 0.2 for yellows and
    (200 - 100) * -0.1 for reds. Both terms non-zero and neither clipped,
    so a wrong width on either one moves the answer."""
    assert _grey((200, 100, 40), yellows=20, reds=-10) == 125


def test_a_two_channel_tie_ignores_both_primaries():
    """R == G > B: the red/green term has zero width, so neither offset counts."""
    colour = (200, 200, 40)
    base = _grey(colour)
    for reds, greens in ((100, -100), (-200, 200), (50, 50)):
        assert _grey(colour, reds=reds, greens=greens) == base


def test_offsets_clip_at_both_ends():
    assert _grey((255, 0, 0), reds=200) == 255
    assert _grey((255, 0, 0), reds=-200) == 0


def test_result_does_not_depend_on_chunking():
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (300, 1000, 4), dtype=np.uint8)
    offsets = (40, -30, 20, -60, 80, -10)
    whole = hue_weighted_luma_rgb(image[..., :3], offsets)
    rows = np.concatenate(
        [hue_weighted_luma_rgb(image[i:i + 1, :, :3], offsets) for i in range(300)]
    )
    np.testing.assert_array_equal(whole, rows)


def _indexed_doc():
    entries = np.zeros((6, 4), dtype=np.uint8)
    entries[:, :3] = [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [200, 120, 60],
        [10, 20, 30],
        [90, 90, 90],
    ]
    entries[:, 3] = 255
    entries[4, 3] = 0
    return Document(
        size=Size(3, 2),
        kind=PixelKind.INDEX8,
        palette=Palette(entries=entries, trns_length=5),
        layers=[Layer(pixels=np.arange(6, dtype=np.uint8).reshape(2, 3), name="L0")],
    )


def test_zero_offset_apply_matches_black_and_white_on_an_indexed_palette():
    mixed, plain = _indexed_doc(), _indexed_doc()
    assert BlackAndWhiteMixOperation().apply(mixed, {}) is True
    assert BlackAndWhiteOperation().apply(plain, {}) is True
    np.testing.assert_array_equal(mixed.palette.entries, plain.palette.entries)
    assert mixed.history.undo_items()[-1].description == "Greyscale Mix"


def test_method_comes_first_defaulting_to_rec601_luma_then_the_six_sliders():
    method, *sliders = BlackAndWhiteMixOperation().options_schema()
    assert method.name == "method"
    assert method.label == "Method"
    assert method.default == METHOD_REC601_LUMA
    assert method.choices == (
        (METHOD_REC601_LUMA, "Rec.601 luma"),
        (METHOD_LUMINANCE, "Luminance"),
    )
    assert tuple(option.name for option in sliders) == RANGE_NAMES
    assert all(option.default == 0 for option in sliders)


@pytest.mark.parametrize("values", [{}, {"method": "bogus"}, {"method": METHOD_REC601_LUMA}],
                         ids=["missing", "unknown", "explicit"])
def test_a_missing_or_unknown_method_reads_as_rec601_luma(values):
    doc, plain = _indexed_doc(), _indexed_doc()
    weighted = {**values, "reds": 60, "cyans": -40}
    assert BlackAndWhiteMixOperation().apply(doc, weighted) is True
    expected = hue_weighted_luma_rgb(plain.palette.entries[:, :3], _offsets(reds=60, cyans=-40))
    np.testing.assert_array_equal(doc.palette.entries[:, :3], expected)


def test_luminance_with_zero_offsets_recolours_an_indexed_palette_to_plain_luminance():
    doc = _indexed_doc()
    before = doc.palette.entries.copy()
    pixels = doc.layers[0].pixels.copy()
    assert BlackAndWhiteMixOperation().apply(doc, {"method": METHOD_LUMINANCE}) is True
    np.testing.assert_array_equal(doc.palette.entries[:, :3], luminance_rgb(before[:, :3]))
    np.testing.assert_array_equal(doc.palette.entries[:, 3], before[:, 3])
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)
    assert not np.array_equal(doc.palette.entries[:, :3], luma_rgb(before[:, :3]))


def test_a_preset_saved_without_method_loads_as_rec601_luma(tmp_path):
    """Applied while the dialog shows Luminance, a preset made before Method
    existed still lands on Rec.601 luma, since that is what made it."""
    name = BlackAndWhiteMixOperation.name
    folder = tmp_path / name
    folder.mkdir()
    (folder / "old.json").write_text(
        json.dumps(
            {
                "format": preset_store.FORMAT,
                "version": preset_store.VERSION,
                "operation": name,
                "name": "Old",
                "values": {"reds": 40},
            }
        ),
        encoding="utf-8",
    )
    (preset,), failures = preset_store.load_all(tmp_path, name)
    assert not failures
    assert preset.values["method"] == METHOD_REC601_LUMA
