"""Brightmap generation and its greyscale PNG round trip, without Qt."""

import numpy as np
import pytest

from daubed.core import brightmap
from daubed.core.brightmap import (
    BrightmapAnswer,
    brightmap_document,
    brightmap_levels,
    format_index_ranges,
    hot_indices,
    parse_index_ranges,
    refusal,
)
from daubed.core.document import Document, SourceInfo, save_flatten
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history import commands
from daubed.core.layer import FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.io.formats import load_any, save_any


def _indexed(pixels, *, palette=None, top=None, **kwargs):
    if palette is None:
        palette = Palette(np.array([
            [230, 230, 230, 255], [255, 255, 255, 255], [170, 170, 170, 255],
            [130, 130, 130, 255], [60, 60, 60, 255], [250, 20, 10, 0],
            [250, 250, 250, 0], [240, 240, 240, 128], [250, 20, 10, 255],
        ], dtype=np.uint8))
    layer = Layer(np.array(pixels, dtype=np.uint8))
    layers = [layer] if top is None else [layer, top]
    return Document(layer.size, PixelKind.INDEX8, layers, palette=palette, **kwargs)


def _rgba(pixels, **kwargs):
    layer = Layer(np.array(pixels, dtype=np.uint8))
    return Document(layer.size, PixelKind.RGBA8, [layer], **kwargs)


def test_indices_use_every_palette_alpha_not_the_transparent_index():
    """Control: use != transparent_index; the second hole turns white."""
    doc = _indexed([[0, 5, 6, 7, 1]])
    assert doc.palette.transparent_index == 5
    answer = BrightmapAnswer(mode="indices", indices=(0, 5, 6, 7))
    np.testing.assert_array_equal(brightmap_levels(doc, answer), [[255, 0, 0, 128, 0]])


def test_indices_read_the_flattened_stack_not_the_active_layer():
    """Control: read the active layer; a hidden active tile wrongly lights up."""
    top = Layer(np.array([[1, 5]], dtype=np.uint8), visible=False)
    doc = _indexed([[0, 1]], top=top, active_index=1)
    answer = BrightmapAnswer(mode="indices", indices=(1,))
    np.testing.assert_array_equal(brightmap_levels(doc, answer), [[0, 255]])
    commands.set_layer_field(doc, 1, "visible", True)
    np.testing.assert_array_equal(brightmap_levels(doc, answer), [[255, 255]])


def test_indices_distinguish_a_transparent_rgb_duplicate():
    """Control: key the lookup on RGB; the opaque duplicate is mapped to the hole."""
    doc = _indexed([[5, 8]])
    np.testing.assert_array_equal(doc.palette.entries[5, :3], doc.palette.entries[8, :3])
    answer = BrightmapAnswer(mode="indices", indices=(8,))
    np.testing.assert_array_equal(brightmap_levels(doc, answer), [[0, 255]])


def test_indexed_brightness_cutoff_is_inclusive_with_a_soft_ramp():
    """Control: use > instead of >=; the hard cutoff loses the luma-200 pixel."""
    values = [159, 160, 180, 199, 200, 201]
    entries = [[grey, grey, grey, 255] for grey in values]
    doc = _indexed([list(range(6))], palette=Palette(np.array(entries, dtype=np.uint8)))
    hard = BrightmapAnswer(cutoff=200)
    soft = BrightmapAnswer(cutoff=200, softness=40)
    np.testing.assert_array_equal(brightmap_levels(doc, hard), [[0, 0, 0, 0, 255, 255]])
    np.testing.assert_array_equal(brightmap_levels(doc, soft), [[0, 0, 128, 249, 255, 255]])


def test_truecolour_brightness_uses_luma_and_scales_by_alpha():
    """Control: ignore alpha; hue stays bright even at a fully transparent pixel."""
    doc = _rgba([[[255, 255, 0, 0], [255, 255, 0, 128], [255, 255, 0, 255],
                  [255, 0, 0, 255]]])
    # Rec.601 puts yellow above 200 and pure red below. 253*128/255 rounds to 127.
    np.testing.assert_array_equal(
        brightmap_levels(doc, BrightmapAnswer(level=253)), [[0, 127, 253, 0]],
    )


def test_selection_rectangle_respects_coverage_and_palette_alpha():
    """Control: ignore the selection bounds; the opaque outer cells light up."""
    doc = _indexed([[1, 1, 7, 1], [1, 5, 6, 1]],
                   selection=Selection.from_rect(Rect(1, 0, 2, 2)))
    answer = BrightmapAnswer(mode="selection")
    np.testing.assert_array_equal(brightmap_levels(doc, answer), [[0, 255, 128, 0], [0, 0, 0, 0]])


def test_selection_feather_multiplies_coverage_and_alpha_before_rounding():
    """Control: use the binary selection window; the feather loses its faint tail."""
    coverage = np.array([[64, 128, 1, 255]], dtype=np.uint8)
    doc = _rgba([[[0, 0, 0, 255], *([[0, 0, 0, 128]] * 3), [0, 0, 0, 255]]],
                selection=Selection.from_coverage(Rect(1, 0, 4, 1), coverage))
    answer = BrightmapAnswer(mode="selection", level=200)
    # 200*1*128/255**2 rounds to zero, but rounding 200*1/255 first gives one.
    np.testing.assert_array_equal(brightmap_levels(doc, answer), [[0, 25, 50, 0, 200]])


@pytest.mark.parametrize("mode", ["indices", "brightness", "selection"])
def test_white_level_scales_every_mode(mode):
    """Control: hard-code the maximum to 255; the selected pixels exceed 91."""
    doc = _indexed([[1, 7]], selection=Selection.all_of(Size(2, 1)))
    answer = BrightmapAnswer(mode=mode, indices=(1, 7), level=91)
    np.testing.assert_array_equal(brightmap_levels(doc, answer), [[91, 46]])


def test_refusal_preflights_each_entry_without_computing_pixels():
    """Control: drop a refusal; that invalid entry wrongly becomes eligible."""
    still = _rgba([[[255, 255, 255, 255]]])
    animated = Document(
        still.size,
        still.kind,
        [
            still.active_layer,
            Layer(still.active_layer.pixels.copy(), visible=False, frame=FrameInfo(100)),
        ],
    )
    indexed = _indexed([[1]])
    indices = BrightmapAnswer(mode="indices", indices=(1,))
    selection = BrightmapAnswer(mode="selection")
    defaults = BrightmapAnswer()
    invalid = [
        (None, defaults, "Open an image to make a brightmap."),
        (animated, defaults, "Make Brightmap works on a still image"),
        (still, indices, "Palette indices require an indexed image."),
        (still, selection, "Make a selection first."),
        (indexed, BrightmapAnswer(mode="indices"), "Choose at least one palette index."),
        (
            indexed,
            BrightmapAnswer(mode="indices", indices=(255,)),
            "None of the chosen indices are in this palette.",
        ),
    ]
    for doc, answer, reason in invalid:
        assert refusal(doc, answer) == reason
        with pytest.raises(ValueError) as exc:
            brightmap_document(doc, answer)
        assert str(exc.value) == reason
    assert refusal(still, defaults) == ""
    assert refusal(indexed, indices) == ""


def test_absent_indices_do_not_discard_a_reusable_answer():
    """Control: reject a partly absent set; the valid index no longer lights."""
    doc = _indexed([[2, 1]])
    answer = BrightmapAnswer(mode="indices", indices=parse_index_ranges("1, 255"))
    assert refusal(doc, answer) == ""
    np.testing.assert_array_equal(brightmap_levels(doc, answer), [[0, 255]])
    assert format_index_ranges(answer.indices) == "1, 255"


@pytest.mark.parametrize(
    "case", ["indices", "indexed-luma", "rgba-luma", "rect", "packed", "feather"]
)
def test_preview_stride_is_anchored_to_image_not_selection(case, monkeypatch):
    """Control: sample at the crop's origin; a nonaligned selection shifts on preview."""
    y, x = np.indices((9, 13))
    doc = _indexed((1 + x + 2 * y) % 9)
    answer = BrightmapAnswer(softness=100)
    if case == "indices":
        answer = BrightmapAnswer(mode="indices", indices=(1, 7))
    if case in ("rgba-luma", "rect", "packed", "feather"):
        grey = (13 * x + 17 * y) % 256
        doc = _rgba(np.stack((grey, grey, grey, (19 * x + 29 * y) % 256), axis=-1))
    if case in ("rect", "packed", "feather"):
        rect = Rect(1, -1, 11, 8)
        sy, sx = np.indices((rect.h, rect.w))
        if case == "rect":
            selection = Selection.from_rect(rect)
        elif case == "packed":
            selection = Selection.from_mask(rect, (sx + sy) % 2 == 0)
        else:
            selection = Selection.from_coverage(rect, (1 + 13 * sx + 9 * sy).astype(np.uint8))
        commands.set_selection(doc, selection)
        answer = BrightmapAnswer(mode="selection", level=195)

    flat = save_flatten(doc)
    full = brightmap_levels(doc, answer)
    assert np.count_nonzero(full[::3, ::3]) > 1
    np.testing.assert_array_equal(brightmap_levels(doc, answer, step=3), full[::3, ::3])
    flat.flags.writeable = False

    def no_reflatten(*args, **kwargs):
        pytest.fail("A cached preview must not flatten the document again.")

    monkeypatch.setattr(brightmap, "save_flatten", no_reflatten)
    sampled = brightmap_levels(doc, answer, flat, step=3)
    assert sampled.dtype == np.uint8
    np.testing.assert_array_equal(sampled, full[::3, ::3])


def test_brightmap_document_is_a_new_clean_opaque_grey_image():
    """Control: write back to the source; its layer/selection/history no longer match."""
    doc = _indexed([[1, 5], [7, 8]], offsets=Point(3, -2),
                   source=SourceInfo(color_type=3, bit_depth=8, path="base.png"))
    commands.set_selection(doc, Selection.all_of(doc.size))
    layer = doc.active_layer
    old_pixels = layer.pixels.copy()
    old_revision = doc.revision
    old_history = doc.history.undo_items()
    result = brightmap_document(doc, BrightmapAnswer(mode="indices", indices=(1, 7)))
    assert result is not doc
    assert result.kind is PixelKind.RGBA8 and result.palette is None
    assert result.size == doc.size and result.save_bit_depth == 8
    assert [layer.name for layer in result.layers] == ["Brightmap"]
    assert result.offsets is None and result.selection is None
    assert result.source == SourceInfo(color_type=0, bit_depth=8)
    assert result.history.is_clean and not result.history.can_undo
    np.testing.assert_array_equal(result.active_layer.pixels, [
        [[255, 255, 255, 255], [0, 0, 0, 255]], [[128, 128, 128, 255], [0, 0, 0, 255]],
    ])
    assert doc.active_layer is layer and doc.revision == old_revision
    np.testing.assert_array_equal(doc.active_layer.pixels, old_pixels)
    assert doc.selection == Selection.all_of(doc.size)
    assert doc.history.undo_items() == old_history


def test_brightmap_png_round_trip_is_eight_bit_greyscale(tmp_path):
    """Control: omit SourceInfo; the same grey pixels are encoded as RGB, type 2."""
    doc = _indexed([[5, 7, 1]])
    result = brightmap_document(doc, BrightmapAnswer(mode="indices", indices=(1, 7), level=211))
    path = tmp_path / "brightmap.png"
    save_any(result, path)
    loaded = load_any(path)
    assert loaded.source.color_type == 0
    assert loaded.source.bit_depth == 8
    np.testing.assert_array_equal(loaded.active_layer.pixels, [
        [[0, 0, 0, 255], [106, 106, 106, 255], [211, 211, 211, 255]],
    ])


def test_hot_colours_pin_both_hue_edges_and_saturation_and_value():
    """Control: widen any HSV threshold; its just-outside neighbour is picked."""
    rgb = [
        (255, 0, 0), (220, 240, 0), (219, 240, 0),    # Red, 65 deg, just beyond 65
        (240, 0, 60), (240, 0, 61),                 # 345 deg and just below
        (250, 100, 100), (250, 101, 101),            # Saturation 0.60 and 0.596
        (217, 0, 0), (216, 0, 0),                   # Just above/below value 0.85
        (255, 255, 255), (0, 255, 0),               # White and green
    ]
    palette = Palette(np.array([(*colour, 255) for colour in rgb], dtype=np.uint8))
    assert hot_indices(palette) == (0, 1, 3, 5, 7)


def test_index_ranges_parse_and_format_absolute_indices():
    """Control: preserve order or repeats; formatting no longer gives canonical runs."""
    assert parse_index_ranges("161, 173-178") == (161, 173, 174, 175, 176, 177, 178)
    assert parse_index_ranges("  3 - 5,  2 4  255  ") == (2, 3, 4, 5, 255)
    assert parse_index_ranges("   ") == ()
    assert format_index_ranges(()) == ""
    text = format_index_ranges([255, 161, 0, 1, 161, 5, 254])
    assert text == "0-1, 5, 161, 254-255"
    assert parse_index_ranges(text) == (0, 1, 5, 161, 254, 255)


@pytest.mark.parametrize(("text", "reason"), [
    ("7 - 5", "Range 7-5 is reversed. Put the lower index first."),
    ("256", "Palette indices must be between 0 and 255."),
    ("-1", "Palette indices must be between 0 and 255."),
    ("3-256", "Palette indices must be between 0 and 255."),
    ("1,,2", "Enter palette indices or ranges such as 161, 173-178."),
])
def test_index_ranges_refuse_invalid_input_with_a_sentence(text, reason):
    """Control: silently clip or skip invalid runs; a bad edit stops reporting why."""
    with pytest.raises(ValueError) as exc:
        parse_index_ranges(text)
    assert str(exc.value) == reason
