"""Adapting another document's layers into this one: `core/importing.py`.

Qt-free like the module it tests. `plan_import` reuses `clipboard.adapt` for
the colour-kind question, so the case worth guarding hardest here is not that
question (`test_clipboard.py` already does) but the two losses that are new to
importing: an indexed target padding with its own transparent index rather
than zero, and the source's `grAb` offsets and blend settings being dropped
*audibly* rather than silently. The fixtures put the transparent index at 5,
not 0, for the same reason `test_clipboard.py`'s do: a `np.zeros` pad is
accidentally correct when the transparent index happens to be 0.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import importing
from daubed.core.convert import ConversionRefused
from daubed.core.document import Document, depth_for
from daubed.core.geometry import Point, Size
from daubed.core.history import commands
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette

SIZE = Size(6, 4)


def distinct_palette(entries_count: int = 8, transparent_at: int = 5) -> Palette:
    """A palette of `entries_count` distinct opaque colours, transparent only
    at `transparent_at`. Never 0, so a fill that lands on index 0 by accident
    is visibly wrong rather than coincidentally right."""
    entries = np.zeros((entries_count, 4), dtype=np.uint8)
    for i in range(entries_count):
        entries[i] = (1 + (i * 11) % 254, 1 + (i * 37) % 254, 1 + (i * 71) % 254, 255)
    entries[transparent_at] = (0, 0, 0, 0)
    return Palette(entries=entries, trns_length=entries_count)


def indexed_doc(size=SIZE, palette=None, fill=1, layers=None):
    palette = palette if palette is not None else distinct_palette()
    if layers is None:
        pixels = np.full((size.h, size.w), fill, dtype=np.uint8)
        layers = [Layer(pixels=pixels, name="Base")]
    return Document(size=size, kind=PixelKind.INDEX8, layers=list(layers), palette=palette)


def rgba_doc(size=SIZE, fill=(41, 11, 6, 255), layers=None):
    if layers is None:
        pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
        pixels[:, :] = fill
        layers = [Layer(pixels=pixels, name="Base")]
    return Document(size=size, kind=PixelKind.RGBA8, layers=list(layers))


def test_indexed_into_indexed_same_palette_is_an_index_copy():
    """The free path: matching palettes, so adapt never touches colour."""
    palette = distinct_palette()
    source = indexed_doc(palette=palette, fill=3)
    target = indexed_doc(palette=palette, fill=1)

    plan = importing.plan_import(source, target, size=target.size)

    assert len(plan.layers) == 1
    assert np.all(plan.layers[0].pixels == 3)
    assert plan.losses == ()


def test_indexed_into_truecolour_expands_through_the_palette_lut():
    palette = distinct_palette()
    source = indexed_doc(palette=palette, fill=3)
    target = rgba_doc()

    plan = importing.plan_import(source, target, size=target.size)

    assert len(plan.layers) == 1
    assert plan.layers[0].pixels.shape == (SIZE.h, SIZE.w, 4)
    assert tuple(plan.layers[0].pixels[0, 0]) == tuple(palette.entries[3])


def test_truecolour_into_indexed_refuses_an_inexact_colour():
    target = indexed_doc(palette=distinct_palette())
    # A colour not present anywhere in target's palette.
    source = rgba_doc(fill=(250, 250, 250, 255))

    with pytest.raises(ConversionRefused):
        importing.plan_import(source, target, size=target.size)


def test_needed_size_is_the_larger_of_each_axis_independently():
    target = indexed_doc(size=Size(6, 4))
    source = indexed_doc(size=Size(10, 3), palette=distinct_palette())

    plan = importing.plan_import(source, target, size=target.size)

    assert plan.needed_size == Size(10, 4)


def test_smaller_source_pads_with_the_targets_transparent_index_not_zero():
    """The positive control this module names: revert `_blank_pixels` to a
    `np.zeros` fill and this must go red, because index 0 is opaque here."""
    palette = distinct_palette(transparent_at=5)
    target = indexed_doc(size=Size(10, 8), palette=palette)
    source = indexed_doc(size=Size(4, 3), palette=palette, fill=3)

    plan = importing.plan_import(source, target, size=target.size)

    padded = plan.layers[0].pixels
    assert padded.shape == (8, 10)
    assert padded[7, 9] == 5
    assert padded[0, 0] == 3


def test_multilayer_source_preserves_order_and_names():
    palette = distinct_palette()
    layers = [
        Layer(pixels=np.full((SIZE.h, SIZE.w), 2, dtype=np.uint8), name="Bottom"),
        Layer(pixels=np.full((SIZE.h, SIZE.w), 4, dtype=np.uint8), name="Top"),
    ]
    source = indexed_doc(palette=palette, layers=layers)
    target = indexed_doc(palette=palette)

    plan = importing.plan_import(source, target, size=target.size)

    assert [layer.name for layer in plan.layers] == ["Bottom", "Top"]
    assert np.all(plan.layers[0].pixels == 2)
    assert np.all(plan.layers[1].pixels == 4)


def test_blend_and_opacity_flatten_into_a_loss_when_target_is_indexed():
    target = indexed_doc(palette=distinct_palette())
    layer = Layer(
        pixels=np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8),
        name="Faded",
        opacity=0.5,
        blend_mode=BlendMode.MULTIPLY,
    )
    layer.pixels[:, :] = tuple(distinct_palette().entries[2])
    source = rgba_doc(layers=[layer])

    plan = importing.plan_import(source, target, size=target.size)

    assert plan.layers[0].opacity == 1.0
    assert plan.layers[0].blend_mode is BlendMode.NORMAL
    assert any("opacity" in loss or "blend" in loss for loss in plan.losses)


def test_blend_and_opacity_survive_when_target_is_truecolour():
    target = rgba_doc()
    layer = Layer(
        pixels=np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8),
        name="Faded",
        opacity=0.5,
        blend_mode=BlendMode.MULTIPLY,
    )
    source = rgba_doc(layers=[layer])

    plan = importing.plan_import(source, target, size=target.size)

    assert plan.layers[0].opacity == 0.5
    assert plan.layers[0].blend_mode is BlendMode.MULTIPLY
    assert plan.losses == ()


def test_source_offsets_are_reported_as_a_loss_and_never_touch_the_layers():
    target = indexed_doc(palette=distinct_palette())
    source = indexed_doc(palette=distinct_palette())
    source.offsets = Point(3, -2)

    plan = importing.plan_import(source, target, size=target.size)

    assert any("3" in loss and "-2" in loss for loss in plan.losses)


def test_zero_source_offsets_are_not_reported():
    target = indexed_doc(palette=distinct_palette())
    source = indexed_doc(palette=distinct_palette())
    source.offsets = Point(0, 0)

    plan = importing.plan_import(source, target, size=target.size)

    assert plan.losses == ()


def test_import_never_needs_to_promote_save_bit_depth():
    """`depth_for(max_index, entries)` is invariant under `max_index` for any
    index a valid document can hold: every index is < `entries` by
    construction, and `entries` alone already forces at least that depth (see
    the sweep this asserts). Every layer `plan_import` produces draws its
    indices from the target's own existing palette, so no import can ever
    introduce an index the palette did not already force room for.

    The obvious risk ("an import can legitimately introduce index 200 into a
    document whose save_bit_depth is 4") does not survive measurement: a
    document whose palette has 20 entries cannot be valid at save_bit_depth 4
    in the first place (20 > 16, so 8 is already required), so there is no
    reachable "valid before, broken after" case for `commands.add_layers` to
    guard against. `commands.add_layers` carries no
    promotion logic; this test is the record of why."""
    for entries in (2, 3, 4, 5, 16, 17, 20, 200):
        depths = {depth_for(max_index, entries) for max_index in range(entries)}
        assert len(depths) == 1, (
            f"entries={entries} required depth varies with max_index: {depths}"
        )

    palette = distinct_palette(entries_count=16, transparent_at=5)
    target = indexed_doc(size=SIZE, palette=palette, fill=1)
    target.save_bit_depth = 4
    target.validate()  # the precondition: valid before the import

    source = rgba_doc(size=SIZE, fill=tuple(palette.entries[15]))
    plan = importing.plan_import(source, target, size=target.size)
    commands.add_layers(target, list(plan.layers))

    assert target.save_bit_depth == 4
    target.validate()


def test_add_layers_inserts_above_active_and_undo_redo_round_trip():
    palette = distinct_palette()
    base = Layer(pixels=np.full((SIZE.h, SIZE.w), 1, dtype=np.uint8), name="Base")
    target = indexed_doc(palette=palette, layers=[base])
    target.active_index = 0

    imported = Layer(pixels=np.full((SIZE.h, SIZE.w), 2, dtype=np.uint8), name="Imported")
    before_layers = list(target.layers)

    commands.add_layers(target, [imported], description="Import Layers")

    assert target.layers == [base, imported]
    assert target.active_index == 1
    assert target.history.undo_description == "Import Layers"

    target.history.undo(target)
    assert target.layers == before_layers
    assert target.active_index == 0
    target.validate()

    target.history.redo(target)
    assert target.layers == [base, imported]
    assert target.active_index == 1
    target.validate()


# ----------------------------------------------------------------------
# A palette-less lump, by index
# ----------------------------------------------------------------------
#
# Loaded through the real codecs, so the ramp, its gap index (247) and its
# per-index alpha are whatever opening the file gives. Targets keep the
# transparent index at 5, so a gap landing on 247 (or 0) is visibly wrong.


def _picture(tmp_path, columns, *, width=3, height=2):
    from daubed.io import picture_doc
    from tests.doom_fixtures import build_picture

    path = tmp_path / "wall.lmp"
    path.write_bytes(build_picture(width, height, 0, 0, columns))
    return picture_doc.load(path)


#: Column 0 paints 1 then 2, column 1 paints 3 over one gap, column 2 is all gap.
GAPPY = [[(0, [1, 2])], [(0, [3])], []]
GAPPY_INDICES = [[1, 3, None], [2, None, None]]


def _lands(pixels, expected, gap):
    return pixels.tolist() == [
        [gap if value is None else value for value in row] for row in expected
    ]


def test_a_picture_lands_by_index_and_its_gaps_take_the_targets_empty_index(tmp_path):
    source = _picture(tmp_path, GAPPY)
    target = indexed_doc(size=Size(3, 2), palette=distinct_palette(256, transparent_at=5))

    plan = importing.plan_import(source, target, size=target.size, by_index=True)

    assert _lands(plan.layers[0].pixels, GAPPY_INDICES, gap=5)
    assert plan.losses == ()


def test_by_index_never_rematches_even_when_the_target_holds_the_ramps_greys(tmp_path):
    """The silent case: every grey the lump uses exists in the target, at
    other indices, so a colour match would succeed and remap."""
    source = _picture(tmp_path, GAPPY)
    palette = distinct_palette(256, transparent_at=5)
    entries = np.array(palette.entries, copy=True)
    for grey in (1, 2, 3):
        entries[100 + grey] = source.palette.entries[grey]
    target = indexed_doc(size=Size(3, 2), palette=Palette(entries=entries, trns_length=256))
    by_colour = importing.plan_import(source, target, size=target.size).layers[0].pixels
    assert not _lands(by_colour, GAPPY_INDICES, gap=5)  # the colour route remaps

    plan = importing.plan_import(source, target, size=target.size, by_index=True)

    assert _lands(plan.layers[0].pixels, GAPPY_INDICES, gap=5)


def test_a_flat_lands_whole_including_a_pixel_on_the_pictures_gap_index(tmp_path):
    """A flat has no gaps: its ramp is fully opaque, so index 247 is paint."""
    from daubed.io import flat_doc
    from tests.doom_fixtures import build_flat

    rows = [[(x + y) % 4 for x in range(8)] for y in range(8)]
    rows[3][4] = 247
    path = tmp_path / "floor.flat"
    path.write_bytes(build_flat(8, 8, rows))
    source = flat_doc.load(path)
    target = indexed_doc(size=Size(8, 8), palette=distinct_palette(256, transparent_at=5))

    plan = importing.plan_import(source, target, size=target.size, by_index=True)

    assert plan.layers[0].pixels.tolist() == rows


def test_an_index_past_the_targets_palette_refuses_and_is_not_a_colour_refusal(tmp_path):
    source = _picture(tmp_path, [[(0, [1, 200])], [(0, [3])], []])
    target = indexed_doc(size=Size(3, 2), palette=distinct_palette(16))

    with pytest.raises(importing.ImportRefused, match="index 200.*16 entries") as caught:
        importing.plan_import(source, target, size=target.size, by_index=True)
    assert not isinstance(caught.value, ConversionRefused)


def test_gap_pixels_past_a_short_palette_do_not_refuse(tmp_path):
    """The gaps hold 247 in the source, but they paint nothing."""
    source = _picture(tmp_path, GAPPY)
    target = indexed_doc(size=Size(3, 2), palette=distinct_palette(16))

    plan = importing.plan_import(source, target, size=target.size, by_index=True)

    assert _lands(plan.layers[0].pixels, GAPPY_INDICES, gap=5)


def test_an_index_past_the_sources_own_palette_imports_as_a_gap():
    """Only a malformed file holds one, and it displays as transparent, so it
    paints nothing. Revert: read `palette.entries[pixels, 3]`, an IndexError."""
    from tests.past_end_fixtures import past_end_doc

    source = past_end_doc(40, 45)
    past = source.layers[0].pixels == 45
    target = indexed_doc(size=source.size, palette=distinct_palette(40, transparent_at=7))

    plan = importing.plan_import(source, target, size=target.size, by_index=True)

    assert (plan.layers[0].pixels[past] == 7).all()


def test_paint_on_a_transparent_target_index_lands_as_is_and_is_counted(tmp_path):
    source = _picture(tmp_path, [[(0, [5, 5])], [(0, [3])], []])
    target = indexed_doc(size=Size(3, 2), palette=distinct_palette(256, transparent_at=5))

    plan = importing.plan_import(source, target, size=target.size, by_index=True)

    assert plan.layers[0].pixels[:, 0].tolist() == [5, 5]
    assert plan.losses == (
        "'Background': 2 pixel(s) use index 5, which is transparent in this image",
    )


def test_by_index_into_a_truecolour_target_is_a_programming_error(tmp_path):
    source = _picture(tmp_path, GAPPY)

    with pytest.raises(ValueError):
        importing.plan_import(source, rgba_doc(size=Size(3, 2)), size=Size(3, 2), by_index=True)


def test_in_palette_of_takes_colour_and_alpha_and_keeps_the_ramps_gaps(tmp_path):
    source = _picture(tmp_path, GAPPY)
    palette = distinct_palette(16, transparent_at=5)

    recoloured = importing.in_palette_of(source, palette)

    assert np.array_equal(recoloured.entries[:16], palette.entries)
    assert recoloured.entries[247, 3] == 0
    assert np.array_equal(recoloured.entries[16:247], source.palette.entries[16:247])
