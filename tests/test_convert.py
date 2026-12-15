"""Indexed <-> truecolour conversion.

The round-trip test also runs over the **hard cases** (`tests/hard_cases.py`),
not only the small fixtures here. A palette built ad hoc by a test almost never
contains a duplicate colour, and duplicates are the whole reason exact matching
is the rule here, so the hard cases include palettes with duplicate opaque
colours and a transparent entry whose RGB duplicates an opaque one.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import convert
from daubed.core.convert import ConversionRefused, MatchStrategy
from daubed.core.document import Document, depth_for, save_flatten
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from tests import hard_cases

SIZE = Size(6, 4)


def make_palette(n: int = 8) -> Palette:
    entries = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        entries[i] = (i * 30, 255 - i * 20, i * 7, 255)
    entries[5, 3] = 0  # a transparent index that is not index 0
    return Palette(entries=entries, trns_length=n)


def make_indexed_doc(layers: int = 2, bit_depth: int = 8) -> Document:
    palette = make_palette()
    rng = np.random.default_rng(17)
    stack = [
        Layer(
            pixels=rng.integers(0, len(palette), size=(SIZE.h, SIZE.w), dtype=np.uint8),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=stack,
        palette=palette,
        save_bit_depth=bit_depth,
    )


# ----------------------------------------------------------------------
# Indexed -> truecolour
# ----------------------------------------------------------------------


def test_to_rgba_expands_through_the_palette():
    doc = make_indexed_doc(layers=1)
    conversion = convert.to_rgba(doc)
    np.testing.assert_array_equal(
        conversion.layers[0].pixels, doc.palette.lut_straight[doc.layers[0].pixels]
    )
    assert conversion.scalars.kind is PixelKind.RGBA8
    assert conversion.scalars.palette is None
    assert conversion.scalars.save_bit_depth == 8


def test_to_rgba_carries_per_index_alpha_including_a_transparent_index():
    """The LUT is built from the file's tRNS rather than from the single
    derived `transparent_index`, so a file with two transparent indices keeps
    both. Index 5 is the transparent one here, deliberately not index 0."""
    palette = make_palette()
    pixels = np.array([[0, 5], [5, 3]], dtype=np.uint8)
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=palette,
    )
    out = convert.to_rgba(doc).layers[0].pixels
    assert out[0, 1, 3] == 0
    assert out[1, 0, 3] == 0
    assert out[0, 0, 3] == 255


def test_to_rgba_keeps_every_display_field_but_takes_a_new_uid():
    """A new uid because the buffer shape changed: a snapshot recorded against
    the indexed layer could not be replayed into the RGBA one anyway, and the
    shape guard turns that into a raise rather than a broadcast."""
    doc = make_indexed_doc(layers=1)
    doc.layers[0].set_visible(False)
    doc.layers[0].set_locked(True)
    doc.layers[0].set_name("Detail")

    new = convert.to_rgba(doc).layers[0]
    assert (new.name, new.visible, new.locked) == ("Detail", False, True)
    assert new.blend_mode is BlendMode.NORMAL
    assert new.uid != doc.layers[0].uid


def test_to_rgba_refuses_a_document_that_is_already_truecolour():
    doc = make_indexed_doc(layers=1)
    commands.convert_to_rgba(doc)
    with pytest.raises(ValueError, match="already truecolour"):
        convert.to_rgba(doc)


# ----------------------------------------------------------------------
# Truecolour -> indexed
# ----------------------------------------------------------------------


def test_a_synthetic_round_trip_is_bit_exact_including_the_bit_depth():
    doc = make_indexed_doc(layers=2, bit_depth=4)
    before = [layer.pixels.copy() for layer in doc.layers]
    palette = doc.palette

    commands.convert_to_rgba(doc)
    assert doc.kind is PixelKind.RGBA8
    assert doc.save_bit_depth == 8

    commands.convert_to_indexed(doc)
    assert doc.kind is PixelKind.INDEX8
    assert doc.palette is palette
    # Not 8. A 4-bit sprite that came home 8-bit is the unrequested rewrite
    # this program exists to avoid, and validate() forces truecolour to 8 in
    # between, so the depth has to be remembered rather than recomputed.
    assert doc.save_bit_depth == 4
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    doc.validate()


def test_an_off_palette_pixel_refuses_the_conversion_with_a_count():
    doc = make_indexed_doc(layers=1)
    commands.convert_to_rgba(doc)
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)
    doc.layers[0].pixels[1, 1] = (1, 2, 3, 255)
    doc.layers[0].pixels[2, 2] = (9, 9, 9, 255)

    with pytest.raises(ConversionRefused) as caught:
        commands.convert_to_indexed(doc)
    assert caught.value.pixel_count == 3
    assert len(caught.value.colors) == 2
    assert (1, 2, 3, 255) in caught.value.colors


def test_a_refused_conversion_leaves_the_document_and_the_stack_untouched():
    """The conversion is prepared in full before anything is swapped in, so a
    refusal costs nothing to undo: there is nothing to undo."""
    doc = make_indexed_doc(layers=1)
    commands.convert_to_rgba(doc)
    depth = len(doc.history.undo_items())
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)
    pixels = doc.layers[0].pixels.copy()

    with pytest.raises(ConversionRefused):
        commands.convert_to_indexed(doc)
    assert doc.kind is PixelKind.RGBA8
    assert len(doc.history.undo_items()) == depth
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)


def test_an_alpha_difference_alone_is_enough_to_refuse():
    """The lookup key carries alpha. Matching on RGB alone would map a
    half-transparent pixel onto an opaque entry and lose the alpha silently,
    which is the exact class of loss this program exists to prevent."""
    doc = make_indexed_doc(layers=1)
    entry = doc.palette.entries[2]
    assert entry[3] == 255
    commands.convert_to_rgba(doc)
    doc.layers[0].pixels[0, 0] = (entry[0], entry[1], entry[2], 128)

    with pytest.raises(ConversionRefused):
        commands.convert_to_indexed(doc)


def _rgba_row(*colours) -> Document:
    """One row of truecolour pixels with no remembered indices, so every
    answer below comes from colour alone."""
    pixels = np.array([colours], dtype=np.uint8)
    return Document(
        size=Size(len(colours), 1),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="L0")],
    )


def test_an_invisible_pixel_converts_onto_the_transparent_entry():
    """The Eraser and Alpha Threshold keep RGB under alpha 0, so `(r, g, b, 0)`
    matches no entry, and exact matching used to refuse over pixels nobody
    can see. They land on the transparent entry (5, not 0) instead, whether
    their RGB is foreign or an opaque entry's.

    Revert: drop the `_clear_to_transparent` call from `to_indexed`. Both
    alpha-0 colours are unmatched and the conversion refuses.
    """
    palette = make_palette()
    red, green, blue, _ = palette.entries[2]
    doc = _rgba_row((1, 2, 3, 0), (red, green, blue, 0), tuple(palette.entries[1]))

    conversion = convert.to_indexed(doc, palette)

    np.testing.assert_array_equal(conversion.layers[0].pixels, [[5, 5, 1]])


def test_an_invisible_pixel_matching_a_second_transparent_entry_keeps_it():
    """Only an unmatched alpha-0 pixel moves: one that is exactly a second
    transparent entry keeps that index, as exact matching always gave it."""
    entries = make_palette().entries.copy()
    entries[6, 3] = 0
    palette = Palette(entries=entries, trns_length=len(entries))
    doc = _rgba_row(tuple(entries[6]), (1, 2, 3, 0))

    conversion = convert.to_indexed(doc, palette)

    np.testing.assert_array_equal(conversion.layers[0].pixels, [[6, 5]])


def _opaque_palette(n: int) -> Palette:
    """`n` distinct opaque entries and no transparent one, a PLAYPAL's shape
    when `n` is 256. None of them is `(3, 4, 5)`."""
    entries = np.zeros((n, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(n)
    entries[:, 1] = 200
    entries[:, 3] = 255
    return Palette(entries=entries, trns_length=None)


def test_with_no_transparent_entry_an_invisible_pixel_still_refuses_with_its_count():
    """Guard: a full palette with nowhere invisible to put them (a PLAYPAL,
    say) and no room to add an entry refuses, with every unmatched pixel
    counted."""
    palette = _opaque_palette(256)
    entries = palette.entries
    doc = _rgba_row((1, 2, 3, 0), (1, 2, 3, 0), (9, 9, 9, 0), tuple(entries[1]))

    with pytest.raises(ConversionRefused) as caught:
        convert.to_indexed(doc, palette)
    assert caught.value.pixel_count == 3
    assert len(caught.value.colors) == 2


def test_indices_for_rgba_still_refuses_an_unmatched_invisible_pixel():
    """Guard: `convert.indices_for_rgba` itself keeps exact matching on all
    four channels, alpha 0 included. A paste no longer reaches this refusal
    when the palette has a transparent entry: `clipboard.adapt` clears
    invisible pixels first, so the rule is not duplicated here."""
    pixels = np.array([[(1, 2, 3, 0)]], dtype=np.uint8)

    with pytest.raises(ConversionRefused) as caught:
        convert.indices_for_rgba(pixels, make_palette())
    assert caught.value.pixel_count == 1


def test_exact_matching_takes_no_dither_hole_or_progress():
    """Those belong to Nearest colour; handed to the exact path they would be
    silently ignored, which reads as the option not working."""
    from daubed.core.progress import RecordingProgress

    doc = make_indexed_doc(layers=1)
    commands.convert_to_rgba(doc)
    for extra in (
        {"method": "ordered"},
        {"dither": 50},
        {"hole_index": 247},
        {"progress": RecordingProgress()},
    ):
        with pytest.raises(ValueError, match="nearest-colour"):
            convert.to_indexed(doc, strategy=MatchStrategy.EXACT, **extra)


# ----------------------------------------------------------------------
# Nearest colour (MatchStrategy.CLOSEST)
# ----------------------------------------------------------------------

CLOSEST = MatchStrategy.CLOSEST


def _closest(doc, palette, **kwargs):
    return convert.to_indexed(doc, palette, strategy=CLOSEST, **kwargs)


def _greys(*levels, transparent=None, partial=None) -> Palette:
    """Opaque greys at `levels`, with `transparent` made alpha 0 and
    `partial` alpha 128, each by index."""
    entries = np.array([(v, v, v, 255) for v in levels], dtype=np.uint8)
    if transparent is not None:
        entries[transparent, 3] = 0
    if partial is not None:
        entries[partial, 3] = 128
    return Palette(entries=entries, trns_length=len(entries))


def test_an_off_palette_opaque_colour_moves_to_the_nearest_entry():
    palette = _greys(0, 100, 200, 250, transparent=3)
    doc = _rgba_row((90, 90, 90, 255), (180, 180, 180, 255), (20, 0, 0, 255))

    conversion = _closest(doc, palette)

    np.testing.assert_array_equal(conversion.layers[0].pixels, [[1, 2, 0]])
    assert conversion.scalars.kind is PixelKind.INDEX8
    assert conversion.scalars.palette is palette


def test_an_exact_colour_keeps_its_entry_and_a_duplicate_its_first():
    """Exact first, as the exact path answers it: of two identical entries
    the lower wins, and a pixel matching one never searches."""
    entries = make_palette().entries.copy()
    entries[6] = entries[2]
    palette = Palette(entries=entries, trns_length=len(entries))
    doc = _rgba_row(tuple(entries[6]), tuple(entries[4]), (1, 250, 1, 255))

    conversion = _closest(doc, palette)

    assert conversion.layers[0].pixels[0, 0] == 2
    assert conversion.layers[0].pixels[0, 1] == 4
    assert palette.entries[conversion.layers[0].pixels[0, 2], 3] == 255


def test_a_clear_pixel_goes_to_the_existing_transparent_entry():
    """Index 5, not 0, so a blank `np.zeros` answer cannot pass."""
    palette = make_palette()
    doc = _rgba_row((1, 2, 3, 0), (240, 1, 1, 255))

    conversion = _closest(doc, palette)

    assert conversion.layers[0].pixels[0, 0] == 5
    assert conversion.scalars.palette is palette


def test_a_clear_pixel_gains_an_appended_entry_under_256():
    palette = _opaque_palette(10)
    doc = _rgba_row((1, 2, 3, 0), (3, 199, 0, 255))

    conversion = _closest(doc, palette, hole_index=4)

    result = conversion.scalars.palette
    assert len(result) == 11
    assert tuple(result.entries[10]) == (0, 0, 0, 0)
    assert result.trns_length == 11
    np.testing.assert_array_equal(conversion.layers[0].pixels, [[10, 3]])
    # The hole index is for a full palette only: index 4 is untouched.
    assert result.entries[4, 3] == 255


@pytest.mark.parametrize("hole", [5, 247])
def test_a_full_opaque_palette_makes_the_hole_index_transparent(hole):
    palette = _opaque_palette(256)
    doc = _rgba_row((1, 2, 3, 0), (9, 9, 9, 0), (30, 200, 0, 255))

    conversion = _closest(doc, palette, hole_index=hole)

    result = conversion.scalars.palette
    assert len(result) == 256
    assert result.entries[hole, 3] == 0
    np.testing.assert_array_equal(result.entries[hole, :3], palette.entries[hole, :3])
    assert result.trns_length >= hole + 1
    assert result.transparent_indices == (hole,)
    np.testing.assert_array_equal(conversion.layers[0].pixels, [[hole, hole, 30]])
    assert conversion.scalars.save_bit_depth == 8


@pytest.mark.parametrize("hole", [5, 247])
@pytest.mark.parametrize("method", ["none", "ordered", "floyd-steinberg", "atkinson"])
def test_an_opaque_pixel_on_the_hole_colour_never_lands_in_the_hole(hole, method):
    """The hole hazard. The pixel is exactly the hole entry's old colour, so
    an exact lookup against the chosen palette would hand it the hole and
    punch it out of the sprite.

    Revert: build `_to_indexed_closest`'s lookup from `palette` rather than
    the result palette, and it lands on `hole`."""
    palette = _opaque_palette(256)
    on_hole = tuple(int(v) for v in palette.entries[hole])
    doc = _rgba_row((1, 2, 3, 0), on_hole, on_hole, on_hole)

    conversion = _closest(doc, palette, hole_index=hole, method=method, dither=100)

    out = conversion.layers[0].pixels
    assert (out[0, 1:] != hole).all()
    assert (conversion.scalars.palette.entries[out[0, 1:], 3] == 255).all()
    assert out[0, 0] == hole


def test_a_full_opaque_palette_with_no_hole_index_refuses_its_clear_pixels():
    palette = _opaque_palette(256)
    doc = _rgba_row((1, 2, 3, 0), (1, 2, 3, 0), (4, 200, 0, 255))

    with pytest.raises(ConversionRefused) as caught:
        _closest(doc, palette)
    assert caught.value.pixel_count == 2
    assert not isinstance(caught.value, convert.SoftAlphaRefused)
    assert "fully transparent" in str(caught.value)


def test_an_unmatched_partly_transparent_pixel_refuses_naming_alpha_threshold():
    palette = _greys(0, 100, 200, transparent=0)
    doc = _rgba_row((90, 90, 90, 128), (90, 90, 90, 128), (91, 90, 90, 1), (95, 95, 95, 255))

    with pytest.raises(convert.SoftAlphaRefused) as caught:
        _closest(doc, palette)
    assert caught.value.pixel_count == 3
    assert len(caught.value.colors) == 2
    assert "Adjustments > Alpha > Alpha Threshold" in str(caught.value)


def test_a_partly_transparent_pixel_matching_a_partial_entry_converts():
    palette = _greys(0, 100, 200, partial=1)
    doc = _rgba_row((100, 100, 100, 128), (190, 190, 190, 255))

    conversion = _closest(doc, palette)

    np.testing.assert_array_equal(conversion.layers[0].pixels, [[1, 2]])


@pytest.mark.parametrize("method", ["none", "ordered", "floyd-steinberg", "atkinson"])
def test_an_opaque_pixel_never_lands_on_a_partly_transparent_entry(method):
    """Entry 1 is the exact RGB of every pixel but alpha 128, so proximity
    alone would turn the whole image translucent.

    Revert: return no indices from `_translucent_entries`, and pixels land on 1."""
    palette = _greys(0, 100, 255, partial=1)
    pixels = np.full((6, 8, 4), (100, 100, 100, 255), dtype=np.uint8)
    doc = _rgba_doc(pixels)

    conversion = _closest(doc, palette, method=method, dither=100)

    out = conversion.layers[0].pixels
    assert not (out == 1).any()
    assert (palette.entries[out, 3] == 255).all()


def test_a_palette_with_no_opaque_entry_refuses():
    palette = _greys(0, 100, transparent=0, partial=1)
    doc = _rgba_row((40, 40, 40, 255), (1, 1, 1, 0))

    with pytest.raises(ConversionRefused, match="nowhere to go") as caught:
        _closest(doc, palette)
    assert caught.value.pixel_count == 1


def test_ordered_dither_mixes_two_neighbours_and_leaves_exact_pixels_alone():
    """A flat colour nearer 0 than 100 comes out as both under Ordered, and
    a column of exact black stays black in every Bayer cell, including the
    cells whose offset would push a moving pixel over to 100."""
    palette = _greys(0, 100)
    pixels = np.full((8, 9, 4), (40, 40, 40, 255), dtype=np.uint8)
    pixels[:, 8] = (0, 0, 0, 255)
    doc = _rgba_doc(pixels)

    plain = _closest(doc, palette).layers[0].pixels
    ordered = _closest(doc, palette, method="ordered", dither=100).layers[0].pixels

    assert (plain[:, :8] == 0).all()
    assert set(np.unique(ordered[:, :8]).tolist()) == {0, 1}
    assert (ordered[:, 8] == 0).all()


@pytest.mark.parametrize("method", ["ordered", "floyd-steinberg", "atkinson"])
def test_dither_zero_is_the_same_as_none(method):
    rng = np.random.default_rng(4)
    pixels = rng.integers(0, 256, size=(7, 9, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    doc = _rgba_doc(pixels)
    palette = _greys(0, 60, 120, 180, 240)

    none = _closest(doc, palette).layers[0].pixels
    zero = _closest(doc, palette, method=method, dither=0).layers[0].pixels

    np.testing.assert_array_equal(zero, none)


@pytest.mark.parametrize("method", ["floyd-steinberg", "atkinson"])
def test_error_diffusion_keeps_holes_and_exact_pixels_and_converts_hidden_layers(method):
    """Clear and exact pixels are barriers: they keep their entries, and
    every moving pixel lands on an opaque entry, on a hidden layer too.

    Revert: drop the clear pixels from `fixed`, and the holes fill in."""
    from daubed.core.error_diffusion import KERNELS, step_count
    from daubed.core.progress import RecordingProgress

    palette = _greys(0, 85, 170, 255, transparent=0)
    rng = np.random.default_rng(9)
    layers = []
    for _ in range(2):
        pixels = rng.integers(0, 256, size=(6, 10, 4), dtype=np.uint8)
        pixels[..., 3] = 255
        pixels[::2, ::3] = (7, 7, 7, 0)
        pixels[1, :] = (85, 85, 85, 255)
        layers.append(pixels)
    doc = _rgba_doc(*layers)
    doc.layers[1].set_visible(False)
    progress = RecordingProgress()

    conversion = _closest(doc, palette, method=method, dither=100, progress=progress)

    for source, layer in zip(layers, conversion.layers):
        out = layer.pixels
        clear = source[..., 3] == 0
        assert (out[clear] == 0).all()
        assert (out[1, :] == 1).all()
        assert (out[~clear] != 0).all()
    assert conversion.layers[1].visible is False
    total = step_count(6, 10, KERNELS[method]) * 2
    assert progress.calls[-1][:2] == (total, total)


def test_the_precheck_counts_what_moves_and_runs_no_search(monkeypatch):
    """The dialog and the window call this before committing anything, so it
    must cost an exact dry run, not a nearest search."""
    from daubed.core import palette as palette_module

    def no_search(*_args, **_kwargs):
        raise AssertionError("the precheck searched")

    monkeypatch.setattr(palette_module.Palette, "nearest_indices", no_search)
    monkeypatch.setattr(convert, "diffuse", no_search)
    palette = _opaque_palette(256)
    doc = _rgba_doc(
        np.array([[(1, 2, 3, 0), (3, 200, 0, 255), (9, 9, 9, 255), (9, 9, 9, 255)]]),
        np.array([[(8, 8, 8, 255), (1, 1, 1, 0), (1, 1, 1, 0), (9, 9, 9, 255)]]),
    )

    plan = convert.closest_precheck(doc, palette, 247)

    assert plan.changed_pixels == 4
    assert plan.changed_colours == 2
    assert plan.hole_index == 247
    assert plan.appended_at is None
    assert plan.palette.entries[247, 3] == 0


def test_a_nearest_conversion_is_one_undoable_history_item():
    palette = _greys(0, 100, 200, transparent=0)
    pixels = np.array([[(90, 90, 90, 255), (1, 2, 3, 0)]], dtype=np.uint8)
    doc = _rgba_doc(pixels)
    steps = len(doc.history.undo_items())

    commands.convert_to_indexed(doc, palette, strategy=CLOSEST)

    assert doc.kind is PixelKind.INDEX8
    assert len(doc.history.undo_items()) == steps + 1
    assert doc.history.undo_description == "Convert to Indexed"
    doc.history.undo(doc)
    assert doc.kind is PixelKind.RGBA8
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)


def test_converting_a_truecolour_document_with_no_former_palette_is_refused():
    """Quantisation, which needs a *generated* palette rather than a
    remembered one. Out of scope rather than unimplemented."""
    doc = Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w, 4), np.uint8))],
    )
    with pytest.raises(ValueError, match="no palette to convert into"):
        convert.to_indexed(doc)


# ----------------------------------------------------------------------
# A layer with its own opacity or blend mode
# ----------------------------------------------------------------------
#
# An indexed document does not blend, and `validate()` says so for every
# layer, so a conversion that carried a layer's opacity or blend across left
# a document no save could write. It refuses instead, naming the layer.


def _round_tripped(layers: int = 1) -> Document:
    """An indexed document converted to truecolour, so it has a former palette."""
    doc = make_indexed_doc(layers=layers)
    commands.convert_to_rgba(doc)
    return doc


@pytest.mark.parametrize(
    "field, value",
    [("opacity", 0.5), ("blend_mode", BlendMode.MULTIPLY)],
)
def test_a_layer_with_its_own_opacity_or_blend_refuses_and_changes_nothing(
    field, value
):
    doc = _round_tripped()
    doc.layers[0].set_field(field, value)
    steps = len(doc.history.undo_items())
    pixels = doc.layers[0].pixels.copy()

    with pytest.raises(convert.LayerBlendRefused) as caught:
        commands.convert_to_indexed(doc)

    assert doc.kind is PixelKind.RGBA8
    assert len(doc.history.undo_items()) == steps
    assert getattr(doc.layers[0], field) == value
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)
    assert str(caught.value) == (
        'Layer "L0" has its own opacity or blend mode, which an indexed image '
        "cannot keep."
    )
    assert (caught.value.layer_name, caught.value.others) == ("L0", 0)
    doc.validate()


def test_a_hidden_layer_with_its_own_opacity_refuses_too():
    """`validate()` checks every layer, hidden or not, so a hidden one would
    leave the same unsaveable document."""
    doc = _round_tripped(layers=2)
    doc.layers[0].set_visible(False)
    doc.layers[0].set_opacity(0.25)

    with pytest.raises(convert.LayerBlendRefused):
        commands.convert_to_indexed(doc)
    assert doc.kind is PixelKind.RGBA8


def test_nearest_colour_refuses_a_blended_layer_both_ways_in():
    palette = _greys(0, 100, 200, transparent=0)
    doc = _rgba_doc(np.array([[(90, 90, 90, 255), (1, 2, 3, 0)]], dtype=np.uint8))
    doc.layers[0].set_blend_mode(BlendMode.SCREEN)

    with pytest.raises(convert.LayerBlendRefused):
        _closest(doc, palette)
    with pytest.raises(convert.LayerBlendRefused):
        convert.closest_precheck(doc, palette)
    with pytest.raises(convert.LayerBlendRefused):
        commands.convert_to_indexed(doc, palette, strategy=CLOSEST)
    assert doc.kind is PixelKind.RGBA8


def test_the_refusal_names_the_topmost_offender_and_counts_the_rest():
    """Layers are stored bottom first, and a user reading the Layers panel
    top down meets L2 before L0."""
    doc = _round_tripped(layers=3)
    doc.layers[0].set_opacity(0.5)
    doc.layers[2].set_blend_mode(BlendMode.MULTIPLY)

    refused = convert.nonplain_refusal(doc)

    assert (refused.layer_name, refused.others) == ("L2", 1)
    assert str(refused) == (
        'Layer "L2" and 1 other layer have their own opacity or blend mode, '
        "which an indexed image cannot keep."
    )
    assert "and 2 other layers have" in str(convert.LayerBlendRefused("Glow", 2))
    with pytest.raises(convert.LayerBlendRefused) as caught:
        convert.to_indexed(doc)
    assert caught.value.layer_name == "L2"


def test_a_plain_stack_still_converts_into_a_valid_document():
    doc = _round_tripped(layers=3)
    doc.layers[1].set_visible(False)

    assert convert.nonplain_refusal(doc) is None
    commands.convert_to_indexed(doc)

    assert doc.kind is PixelKind.INDEX8
    doc.validate()


def test_the_check_reads_no_pixels():
    """Cheap enough for the window to ask before opening the dialog."""

    class NoPixels:
        name = "Glow"
        opacity = 0.5
        blend_mode = BlendMode.NORMAL

        @property
        def pixels(self):
            raise AssertionError("read a layer's pixels")

    class Stack:
        layers = [NoPixels()]

    assert convert.nonplain_refusal(Stack()).layer_name == "Glow"


# ----------------------------------------------------------------------
# A palette from the image's own colours
# ----------------------------------------------------------------------


def _rgba_doc(*layers) -> Document:
    """A truecolour document with no former palette, one layer per array."""
    height, width = layers[0].shape[:2]
    return Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=np.asarray(p, dtype=np.uint8), name=f"L{i}")
            for i, p in enumerate(layers)
        ],
    )


def test_an_own_colours_palette_converts_every_pixel_back_exactly():
    rng = np.random.default_rng(3)
    colours = rng.integers(0, 256, size=(40, 4), dtype=np.uint8)
    colours[:, 3] = rng.choice([255, 128, 1], size=40)
    pixels = colours[rng.integers(0, 40, size=(9, 11))]
    doc = _rgba_doc(pixels)

    palette = convert.palette_from_colours(doc)
    conversion = convert.to_indexed(doc, palette)

    np.testing.assert_array_equal(
        palette.lut_straight[conversion.layers[0].pixels], pixels
    )
    assert len(palette) == len(np.unique(pixels.reshape(-1, 4), axis=0))


def test_an_own_colours_palette_is_the_union_across_layers_in_rgba_order():
    """Hidden layers count too: the conversion converts them all."""
    first = np.array([[(9, 0, 0, 255), (1, 0, 0, 255)]], dtype=np.uint8)
    second = np.array([[(5, 0, 0, 255), (1, 0, 0, 255)]], dtype=np.uint8)
    doc = _rgba_doc(first, second)
    doc.layers[1].visible = False

    palette = convert.palette_from_colours(doc)

    np.testing.assert_array_equal(
        palette.entries, [(1, 0, 0, 255), (5, 0, 0, 255), (9, 0, 0, 255)]
    )
    assert palette.trns_length is None
    assert palette.transparent_index is None


def test_every_invisible_pixel_collapses_to_one_transparent_entry_at_zero():
    """An erased pixel keeps its RGB under alpha 0, so three leftover colours
    must not become three entries."""
    doc = _rgba_doc(
        np.array(
            [[(1, 2, 3, 0), (4, 5, 6, 0), (0, 0, 0, 0), (7, 7, 7, 255)]],
            dtype=np.uint8,
        )
    )

    palette = convert.palette_from_colours(doc)
    conversion = convert.to_indexed(doc, palette)

    np.testing.assert_array_equal(palette.entries, [(0, 0, 0, 0), (7, 7, 7, 255)])
    assert palette.transparent_index == 0
    assert palette.trns_length == 1
    np.testing.assert_array_equal(conversion.layers[0].pixels, [[0, 0, 0, 1]])


def test_a_partial_alpha_colour_is_covered_by_the_trns_length():
    """The PNG writer takes alpha from the first `trns_length` entries only,
    so a half-transparent colour past it would save opaque."""
    doc = _rgba_doc(
        np.array([[(1, 0, 0, 255), (200, 0, 0, 128)]], dtype=np.uint8)
    )

    palette = convert.palette_from_colours(doc)

    np.testing.assert_array_equal(
        palette.entries, [(1, 0, 0, 255), (200, 0, 0, 128)]
    )
    assert palette.trns_length == 2
    assert palette.to_alpha_bytes() == bytes([255, 128])


def test_more_than_256_colours_refuses_with_the_count_and_changes_nothing():
    pixels = np.zeros((1, 257, 4), dtype=np.uint8)
    pixels[0, :, 0] = np.arange(257) % 256
    pixels[0, :, 1] = np.arange(257) // 256
    pixels[0, :, 3] = 255
    doc = _rgba_doc(pixels)
    before = doc.layers[0].pixels.copy()

    with pytest.raises(convert.PaletteTooLarge) as caught:
        convert.palette_from_colours(doc)

    assert caught.value.count == 257
    assert "257" in str(caught.value)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.kind is PixelKind.RGBA8


def test_exactly_256_colours_including_the_transparent_entry_fit():
    pixels = np.zeros((1, 256, 4), dtype=np.uint8)
    pixels[0, 1:, 0] = np.arange(1, 256)
    pixels[0, 1:, 3] = 255
    pixels[0, 0] = (9, 9, 9, 0)
    doc = _rgba_doc(pixels)

    palette = convert.palette_from_colours(doc)

    assert len(palette) == 256
    assert palette.transparent_index == 0


def test_to_indexed_refuses_a_document_that_is_already_indexed():
    doc = make_indexed_doc(layers=1)
    with pytest.raises(ValueError, match="already indexed"):
        convert.to_indexed(doc)


def _doc_with_a_duplicated_entry() -> Document:
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[0] = (10, 20, 30, 255)
    entries[1] = (40, 50, 60, 255)
    entries[2] = (10, 20, 30, 255)  # a duplicate of index 0, all four channels
    entries[3] = (70, 80, 90, 255)
    return Document(
        size=Size(2, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.array([[2, 1]], dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=None),
    )


def test_first_match_wins_on_a_duplicated_palette_entry():
    """Where a palette holds the same RGBA twice, the lower index wins. Stated
    rather than incidental: it is what makes the mapping a function.

    The remembered indices are cleared so this still tests what it was written
    for: with them the pixel comes home on the index it left on, and
    first-match-wins is the *fallback*, reached whenever no hint applies.
    """
    doc = _doc_with_a_duplicated_entry()
    commands.convert_to_rgba(doc)
    doc.former_indices = None
    commands.convert_to_indexed(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, [[0, 1]])


def test_renumbering_an_ambiguous_colour_warns_rather_than_going_quiet():
    """Converting to truecolour destroys index identity, which is this
    program's founding rule in reverse. The picture is unchanged, but the bytes
    written to the file are not, and silently rewriting a file the user did
    not change is the behaviour this program exists to avoid.

    Real files do hit this on the fallback path, rarely, and always
    colour-identical.

    The remembered indices are cleared, because this is now the fallback path:
    where a hint survives there is no renumbering left to announce.
    """
    doc = _doc_with_a_duplicated_entry()
    commands.convert_to_rgba(doc)
    doc.former_indices = None
    commands.convert_to_indexed(doc)

    assert len(doc.warnings) == 1
    message = doc.warnings[0]
    assert "1 pixel(s)" in message
    assert "0 <- [2]" in message


def test_an_unambiguous_conversion_warns_about_nothing():
    """The negative control for the warning: it must not fire on the ordinary
    case, or it is noise rather than information."""
    doc = make_indexed_doc(layers=1)
    commands.convert_to_rgba(doc)
    commands.convert_to_indexed(doc)
    assert doc.warnings == []


def test_a_duplicate_entry_nobody_uses_does_not_warn():
    """The palette having duplicates is not the condition: a *pixel* landing
    on one is. Nearly every doom-style palette has duplicates somewhere."""
    doc = _doc_with_a_duplicated_entry()
    doc.layers[0].pixels[:] = [[1, 3]]
    commands.convert_to_rgba(doc)
    commands.convert_to_indexed(doc)
    assert doc.warnings == []


def test_a_pixel_on_the_lowest_of_its_duplicates_survives_a_manual_round_trip():
    """The positive control for the whole warning: a pixel that comes back on
    the index it left on has not been renumbered, so nothing is announced.

    Asked from colour after the conversion the two cases are indistinguishable
    (both pixels merely "used a colour the palette holds twice"), and the
    manual Convert to Truecolour / Convert to Indexed round trip is exactly
    where that mattered: duplicate palette colours are common in real indexed
    files, so it fired on a large share of them while only a handful renumbered.
    """
    doc = _doc_with_a_duplicated_entry()
    doc.layers[0].pixels[:] = [[0, 1]]  # index 0 is the first of its duplicates
    commands.convert_to_rgba(doc)
    commands.convert_to_indexed(doc)

    np.testing.assert_array_equal(doc.layers[0].pixels, [[0, 1]])
    assert doc.warnings == []


def test_the_renumbering_warning_is_not_appended_twice():
    """Converting back and forth repeatedly must not accumulate identical
    entries, a real defect the save path's own warning once had.

    On the fallback path, with the remembered indices cleared each time round:
    the hinted path has nothing to announce at all.
    """
    doc = _doc_with_a_duplicated_entry()
    for _ in range(3):
        commands.convert_to_rgba(doc)
        doc.former_indices = None
        commands.convert_to_indexed(doc)
    assert len(doc.warnings) == 1


def _ten_entry_doc(pixels, alpha_zero=()) -> Document:
    """Ten distinct opaque entries, no duplicates, with each `(index, rgb)` in
    `alpha_zero` made alpha 0 with that RGB."""
    entries = np.zeros((10, 4), dtype=np.uint8)
    for i in range(10):
        entries[i] = (20 + i * 20, 200 - i * 15, 30 + i * 7, 255)
    for index, rgb in alpha_zero:
        entries[index] = (*rgb, 0)
    pixels = np.array(pixels, dtype=np.uint8)
    return Document(
        size=Size(pixels.shape[1], pixels.shape[0]),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=Palette(entries=entries, trns_length=10 if alpha_zero else None),
    )


@pytest.mark.parametrize("pixels, alpha_zero, landing", [
    # An exact (0, 0, 0, 0) entry wins over a lower transparent one.
    ([[1, 12, 3], [7, 12, 2]], [(3, (9, 9, 9)), (7, (0, 0, 0))], 7),
    # The transparent entry, at 5 and holding a colour of its own.
    ([[1, 10, 5], [14, 2, 10]], [(5, (40, 50, 60))], 5),
    # No alpha-0 entry: the one appended at the end, so index 10 stays put.
    ([[1, 10, 13], [13, 2, 10]], [], 10),
    ([[1, 10, 4], [10, 2, 10]], [], None),
], ids=["exact-entry", "transparent-at-5", "appended-past", "appended-equal"])
def test_a_pixel_past_the_palettes_end_is_counted_where_the_fallback_moves_it(
    pixels, alpha_zero, landing
):
    """Such a pixel reads (0, 0, 0, 0) in truecolour, so converting back with
    no remembered index puts it wherever that colour goes. The warning says
    so, with the count and index the conversion itself then produces, and
    says nothing when the pixel lands on its own index. No palette here has a
    duplicate entry, so none of this comes from the duplicate-colour rule.

    Revert: leave the past-end sentence out of `renumbering_warnings`. Every
    case with a landing goes silent.
    """
    doc = _ten_entry_doc(pixels, alpha_zero)
    before = doc.layers[0].pixels.copy()

    message = convert.renumbering_warning(doc)
    commands.convert_to_rgba(doc)
    doc.former_indices = None
    commands.convert_to_indexed(doc)

    after = doc.layers[0].pixels
    moved = before != after
    if landing is None:
        assert message is None
        assert not moved.any()
        return
    assert np.all(after[moved] == landing)
    assert message is not None
    assert message.startswith(
        f"{int(moved.sum())} pixel(s) used an index past the end of the palette"
    )
    assert f"on index {landing}," in message
    assert doc.warnings == [message]


def test_opening_a_past_end_file_as_truecolour_announces_nothing_but_remembers_it():
    """The save back restores a past-end pixel exactly through its remembered
    index, so opening the file says nothing about it; the memo, which the
    fallback conversion shows, still carries the sentence.

    Revert: announce the whole text in `convert_to_rgba`. The warning appears.
    """
    doc = _ten_entry_doc([[1, 10, 5], [14, 2, 10]], [(5, (40, 50, 60))])
    before = doc.layers[0].pixels.copy()

    commands.convert_to_rgba(doc, restore_on_save=True)

    assert doc.warnings == []
    assert "past the end of the palette" in doc.former_renumbering_warning
    written = convert.writeback_to_source_palette(doc, save_flatten(doc))
    np.testing.assert_array_equal(written.indices, before)


def test_a_duplicate_and_a_past_end_pixel_are_both_said_and_only_one_announced():
    """Both kinds in one file: the memo joins the two sentences under one
    closing line, and opening as truecolour announces the duplicate alone.

    Revert: announce the whole text in `convert_to_rgba`. The announcement
    gains the past-end sentence.
    """
    doc = _ten_entry_doc([[1, 8, 5], [12, 2, 8]], [(5, (40, 50, 60))])
    entries = doc.palette.entries.copy()
    entries[8] = entries[2]  # a duplicate of index 2, all four channels
    doc.palette = Palette(entries=entries, trns_length=10)

    commands.convert_to_rgba(doc, restore_on_save=True)

    memo = doc.former_renumbering_warning
    closing = "The image looks identical; the indices saved to the file are not."
    assert memo.count(closing) == 1 and memo.endswith(closing)
    assert "2 pixel(s) used a colour that appears at more than one" in memo
    assert "1 pixel(s) used an index past the end of the palette" in memo
    assert len(doc.warnings) == 1
    assert "2 <- [8]" in doc.warnings[0] and doc.warnings[0].endswith(closing)
    assert "past the end" not in doc.warnings[0]


def test_a_remembered_round_trip_brings_past_end_pixels_home_and_says_nothing():
    doc = _ten_entry_doc([[1, 10, 5], [14, 2, 10]], [(5, (40, 50, 60))])
    before = doc.layers[0].pixels.copy()

    commands.convert_to_rgba(doc)
    commands.convert_to_indexed(doc)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.warnings == []


# ----------------------------------------------------------------------
# Writing back to the palette a document was opened from
# ----------------------------------------------------------------------


def _opened_as_truecolour(bit_depth: int = 8, layers: int = 1) -> Document:
    """What `load_path` produces with the truecolour-open preference on."""
    doc = make_indexed_doc(layers=layers, bit_depth=bit_depth)
    commands.convert_to_rgba(doc, restore_on_save=True)
    return doc


def test_the_writeback_recovers_the_original_indices_exactly():
    original = make_indexed_doc(layers=1)
    before = original.layers[0].pixels.copy()
    commands.convert_to_rgba(original, restore_on_save=True)

    result = convert.writeback_to_source_palette(original, save_flatten(original))
    assert result is not None
    np.testing.assert_array_equal(result.indices, before)


def test_the_writeback_is_declined_for_a_document_nobody_converted():
    """A truecolour file has no palette to go home to, and an indexed document
    is already home."""
    indexed = make_indexed_doc(layers=1)
    assert convert.writeback_to_source_palette(indexed, save_flatten(indexed)) is None

    native = Document(
        size=Size(2, 1),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((1, 2, 4), dtype=np.uint8))],
    )
    assert convert.writeback_to_source_palette(native, save_flatten(native)) is None


def test_the_writeback_is_declined_when_the_user_asked_for_truecolour():
    """`restore_on_save` is the whole difference between the program converting
    a file behind the user's back and the user choosing Convert to Truecolour.
    Without the flag the explicit command would undo itself at every save."""
    doc = make_indexed_doc(layers=1)
    commands.convert_to_rgba(doc)  # no restore_on_save
    assert doc.restore_indexed_on_save is False
    assert convert.writeback_to_source_palette(doc, save_flatten(doc)) is None


def test_the_writeback_is_declined_when_a_pixel_is_off_palette():
    """Not a refusal to save, a decision that the content has outgrown the
    palette, which the caller answers by writing a truecolour file."""
    doc = _opened_as_truecolour()
    doc.layers[0].pixels[0, 0] = (1, 2, 3, 255)
    assert convert.writeback_to_source_palette(doc, save_flatten(doc)) is None


def test_the_writeback_keeps_the_bit_depth_the_document_arrived_with():
    """`validate()` pins a truecolour document to depth 8, so reading
    `save_bit_depth` here would widen every 4-bit sprite that made the trip."""
    doc = _opened_as_truecolour(bit_depth=4)
    assert doc.save_bit_depth == 8
    result = convert.writeback_to_source_palette(doc, save_flatten(doc))
    assert result is not None
    assert result.bit_depth == 4


def test_renumbering_is_reported_when_the_document_is_converted():
    """The two ways an exact match falls short are different answers. A missing
    colour means the palette no longer fits and the file becomes truecolour; a
    duplicated one means only that the way back cannot tell which index a pixel
    came from, which is a smaller rewrite than changing the file's format.

    **The announcement is made when the document is converted, before anything
    is saved, and it describes the fallback.** With the layer's indices
    remembered, the save-back below now returns index 2 unchanged, so on this
    single-layer document the warning names a rewrite that will not happen.
    Pinned as the behaviour that exists rather than as the behaviour that is
    wanted: the announcement is computed in `convert_to_rgba`, which is
    upstream of everything the remembered indices touch.
    """
    doc = _doc_with_a_duplicated_entry()  # the one pixel uses index 2, not 0
    commands.convert_to_rgba(doc, restore_on_save=True)

    assert len(doc.warnings) == 1
    assert "0 <- [2]" in doc.warnings[0]
    assert "1 pixel(s)" in doc.warnings[0]

    result = convert.writeback_to_source_palette(doc, save_flatten(doc))
    assert result is not None
    np.testing.assert_array_equal(result.indices, [[2, 1]])  # bit-exact now

    # The fallback, still reachable and still first-match: without the memory
    # the announcement above is exactly right.
    doc.former_indices = None
    fallback = convert.writeback_to_source_palette(doc, save_flatten(doc))
    np.testing.assert_array_equal(fallback.indices, [[0, 1]])


def test_a_pixel_already_on_the_lowest_duplicate_is_not_reported():
    """The measurement that moved this check: asked from colour after the
    conversion, a duplicated palette entry looks like a renumbering whether or
    not the pixel was already on the index it will come back as. Over real
    indexed files that fires on a large share while only a handful renumber.
    A warning that is almost all noise is one the user learns to skip."""
    doc = _doc_with_a_duplicated_entry()
    doc.layers[0].pixels[:] = [[0, 1]]  # index 0 is the first of its duplicates
    commands.convert_to_rgba(doc, restore_on_save=True)
    assert doc.warnings == []

    result = convert.writeback_to_source_palette(doc, save_flatten(doc))
    assert result is not None
    np.testing.assert_array_equal(result.indices, [[0, 1]])


def test_a_deliberate_conversion_is_promised_no_way_home_and_so_says_nothing():
    """Without `restore_on_save` there is no save-back to warn about: the user
    asked for a truecolour document and will get a truecolour file."""
    doc = _doc_with_a_duplicated_entry()
    commands.convert_to_rgba(doc)
    assert doc.warnings == []


def test_the_paste_helper_stays_silent_about_renumbering():
    """`indices_for_rgba` drops the warning deliberately: a pasted block
    arrived as colour and has no index identity to lose, so it and the
    writeback must not be collapsed into one function."""
    doc = _doc_with_a_duplicated_entry()
    palette = doc.palette
    commands.convert_to_rgba(doc)

    indices = convert.indices_for_rgba(save_flatten(doc), palette)
    np.testing.assert_array_equal(indices, [[0, 1]])
    assert doc.warnings == []


def test_the_writeback_leaves_the_document_truecolour():
    """Only the encoding differs. A save that edited the document would be an
    unrecorded edit, and the editor would change mode under the user."""
    doc = _opened_as_truecolour()
    convert.writeback_to_source_palette(doc, save_flatten(doc))
    assert doc.kind is PixelKind.RGBA8
    assert doc.palette is None
    assert doc.warnings == []


def test_a_second_layer_with_partial_alpha_declines_the_writeback():
    """Surprising, and intended: an indexed document cannot blend, but once it
    is truecolour the user can add a layer and turn opacity down, and blending
    two palette colours makes a colour the palette does not have."""
    doc = _opened_as_truecolour(layers=2)
    doc.layers[1].opacity = 0.5
    assert convert.writeback_to_source_palette(doc, save_flatten(doc)) is None


@pytest.mark.parametrize(
    "max_index, entries, expected",
    [
        (0, 1, 1),
        (1, 2, 1),
        (2, 3, 2),
        (3, 16, 4),
        (15, 16, 4),
        (16, 17, 8),
        (0, 256, 8),
    ],
)
def test_the_depth_helper_agrees_with_required_bit_depth(max_index, entries, expected):
    """Both halves matter: `png_codec.encode` never checks that the palette fits
    the depth, so the entry count is the only guard against an invalid PLTE."""
    assert depth_for(max_index, entries) == expected

    palette = Palette(
        entries=np.zeros((entries, 4), dtype=np.uint8), trns_length=None
    )
    doc = Document(
        size=Size(1, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.array([[max_index]], dtype=np.uint8))],
        palette=palette,
    )
    assert doc.required_bit_depth() == expected


# ----------------------------------------------------------------------
# A feathered selection
# ----------------------------------------------------------------------

#: A soft shape over `SIZE` with values either side of 128 and a tail below
#: it, so its 50% shape is neither its bounds nor its `coverage > 0` region.
FEATHER = Rect(1, 0, 4, 3)
FEATHER_COVERAGE = np.array(
    [[255, 200, 90, 20], [255, 170, 60, 10], [40, 128, 127, 5]], dtype=np.uint8
)


def _feathered_truecolour(bounds: Rect, coverage: np.ndarray) -> Document:
    doc = make_indexed_doc(layers=1)
    commands.convert_to_rgba(doc)
    doc.selection = Selection.from_coverage(bounds, coverage)
    assert doc.selection.coverage is not None
    doc.validate()
    return doc


def test_converting_to_indexed_keeps_only_a_feathers_half_shape():
    """An indexed document cannot carry coverage. Skipping the threshold
    leaves the feather in place and `validate` raises."""
    doc = _feathered_truecolour(FEATHER, FEATHER_COVERAGE)

    commands.convert_to_indexed(doc)

    assert doc.kind is PixelKind.INDEX8
    assert doc.selection == Selection.from_mask(FEATHER, FEATHER_COVERAGE >= 128)
    assert doc.selection.coverage is None
    doc.validate()


def test_a_feather_with_nothing_at_half_converts_to_no_selection():
    """An empty selection is never left in a document; a selection tool
    deselects in the same case."""
    doc = _feathered_truecolour(
        Rect(0, 0, 2, 2), np.array([[10, 100], [60, 127]], dtype=np.uint8)
    )
    assert doc.selection.pixel_count == 0

    commands.convert_to_indexed(doc)

    assert doc.selection is None
    doc.validate()


def test_undoing_the_conversion_brings_the_feather_back_exactly():
    doc = _feathered_truecolour(FEATHER, FEATHER_COVERAGE)
    feathered = doc.selection

    commands.convert_to_indexed(doc)
    doc.history.undo(doc)

    assert doc.selection is feathered
    doc.validate()


# ----------------------------------------------------------------------
# Undo
# ----------------------------------------------------------------------


def test_undoing_a_conversion_restores_kind_palette_depth_and_every_buffer():
    doc = make_indexed_doc(layers=2, bit_depth=4)
    before = [layer.pixels.copy() for layer in doc.layers]
    uids = [layer.uid for layer in doc.layers]
    palette = doc.palette

    commands.convert_to_rgba(doc)
    doc.history.undo(doc)

    assert doc.kind is PixelKind.INDEX8
    assert doc.palette is palette
    assert doc.save_bit_depth == 4
    assert [layer.uid for layer in doc.layers] == uids
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    doc.validate()


def test_redoing_a_conversion_puts_the_same_layer_objects_back():
    doc = make_indexed_doc(layers=2)
    commands.convert_to_rgba(doc)
    converted = list(doc.layers)
    doc.history.undo(doc)
    doc.history.redo(doc)
    assert doc.layers == converted
    doc.validate()


def test_a_conversion_is_one_history_item():
    doc = make_indexed_doc(layers=3)
    commands.convert_to_rgba(doc)
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Convert to Truecolour"


# ----------------------------------------------------------------------
# The hard cases
# ----------------------------------------------------------------------


@pytest.mark.parametrize("name", hard_cases.indexed_names())
def test_a_hard_case_round_trips_indexed_to_rgba_and_back(name):
    """The indexed hard cases: a 4-bit file, two transparent indices, a
    partial-alpha ramp, duplicate palette colours (the one thing that could
    make this not bit-exact). The truecolour ones are filtered out at
    collection rather than skipped: with no palette to go back to they are not
    cases at all, and a skip would move the suite's skip count."""
    from daubed.io import png_doc

    doc = png_doc.load(hard_cases.path(name))
    before = [layer.pixels.copy() for layer in doc.layers]
    palette, depth = doc.palette, doc.save_bit_depth

    commands.convert_to_rgba(doc)
    assert doc.kind is PixelKind.RGBA8
    commands.convert_to_indexed(doc)

    assert doc.palette is palette
    assert doc.save_bit_depth == depth
    for layer, original in zip(doc.layers, before):
        if doc.warnings:
            # An index the palette holds twice cannot be told from its twin on
            # the way back, so pin the guarantee that does hold: every pixel's
            # colour is identical, even where an index is renumbered.
            np.testing.assert_array_equal(
                palette.lut_straight[layer.pixels], palette.lut_straight[original]
            )
        else:
            np.testing.assert_array_equal(layer.pixels, original)
    doc.validate()


def test_the_hard_case_set_is_actually_present():
    """A parametrize over an empty list is a silently-passing test file, and
    the filter above makes that easier to reach, not harder."""
    assert len(hard_cases.names()) >= hard_cases.MIN_FILES
    assert len(hard_cases.indexed_names()) >= hard_cases.MIN_INDEXED


# ----------------------------------------------------------------------
# The remembered indices: a hint that can only ever be unhelpful, never wrong
# ----------------------------------------------------------------------


def _doc_with_a_higher_duplicate() -> Document:
    """A fixture shaped like a real case: one RGBA at two indices with the pixel sitting
    on the *higher* one, so first-match-wins is visibly the wrong answer.

    The transparent index is 5 rather than 0 deliberately. Every other indexed
    fixture in this suite puts it at 0, which makes a blank `np.zeros` layer
    accidentally correct and hides the class of bug where index 0 is painted
    over everything.
    """
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[0] = (10, 20, 30, 255)
    entries[1] = (40, 50, 60, 255)
    entries[2] = (70, 80, 90, 255)
    entries[3] = (100, 110, 120, 255)
    entries[4] = (130, 140, 150, 255)
    entries[5] = (0, 0, 0, 0)  # the transparent index, deliberately not 0
    entries[6] = (160, 170, 180, 255)
    entries[7] = (40, 50, 60, 255)  # a duplicate of index 1, all four channels
    return Document(
        size=Size(3, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.array([[7, 5, 0]], dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=6),
    )


def test_a_pixel_on_the_higher_duplicate_comes_home_to_the_index_it_left_on():
    """The primary control. Without the remembered indices this pixel comes
    back on index 1, the lower of its two colour-identical entries, which is
    the measured defect: an unedited round trip rewrites the file's bytes."""
    doc = _doc_with_a_higher_duplicate()
    commands.convert_to_rgba(doc)
    commands.convert_to_indexed(doc)

    np.testing.assert_array_equal(doc.layers[0].pixels, [[7, 5, 0]])
    doc.validate()


def test_a_pixel_repainted_to_another_colour_falls_back_to_first_match():
    """The hint is verified against the pixel's *current* colour, so an edit
    made after the conversion simply stops matching. Nothing has to be
    invalidated by hand, which is the point of checking rather than trusting."""
    doc = _doc_with_a_higher_duplicate()
    commands.convert_to_rgba(doc)
    doc.layers[0].pixels[0, 0] = (70, 80, 90, 255)  # index 2's colour
    commands.convert_to_indexed(doc)

    np.testing.assert_array_equal(doc.layers[0].pixels, [[2, 5, 0]])


def test_a_pixel_repainted_to_exactly_its_remembered_colour_keeps_that_index():
    """Pinned as intended rather than left to look like an accident: the
    picture is unchanged, so the file's bytes are preserved, which is the whole
    goal. The hint can only ever choose among colour-identical indices."""
    doc = _doc_with_a_higher_duplicate()
    commands.convert_to_rgba(doc)
    doc.layers[0].pixels[0, 0] = (40, 50, 60, 255)  # what index 7 already held
    commands.convert_to_indexed(doc)

    np.testing.assert_array_equal(doc.layers[0].pixels, [[7, 5, 0]])


def test_an_index_past_the_end_of_a_short_palette_comes_home_exactly():
    """A free consequence of the rule, and worth its own test. Such an index
    resolves to (0, 0, 0, 0) on the way out, a colour the palette may hold at
    no index at all, so the way back could neither place it nor even refuse
    usefully. The hint restores it, which is why it is consulted *before* the
    missing-colour tally rather than after."""
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[0] = (10, 20, 30, 255)
    entries[1] = (40, 50, 60, 255)
    entries[2] = (70, 80, 90, 255)
    entries[3] = (100, 110, 120, 255)
    doc = Document(
        size=Size(2, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.array([[9, 1]], dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=None),
    )
    commands.convert_to_rgba(doc)
    commands.convert_to_indexed(doc)

    np.testing.assert_array_equal(doc.layers[0].pixels, [[9, 1]])
    doc.validate()


def test_an_index_past_the_end_still_comes_home_with_a_transparent_entry_present():
    """The same `(0, 0, 0, 0)` is an unmatched alpha-0 pixel, the kind the
    conversion now maps to the transparent entry. The hint must still win.

    Revert: drop the hint check from `_clear_to_transparent`. The pixel is
    recoloured before the hint is consulted and lands on 3.
    """
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[0] = (10, 20, 30, 255)
    entries[1] = (40, 50, 60, 255)
    entries[2] = (70, 80, 90, 255)
    entries[3] = (100, 110, 120, 0)
    doc = Document(
        size=Size(2, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.array([[9, 1]], dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=4),
    )
    commands.convert_to_rgba(doc)
    commands.convert_to_indexed(doc)

    np.testing.assert_array_equal(doc.layers[0].pixels, [[9, 1]])


def test_a_shape_that_no_longer_matches_drops_the_hint_and_the_memo_returns():
    """A crop between the two conversions. The hint is per-pixel, so it cannot
    apply to an array of another shape; dropping it silently is correct, and
    the fallback warning is what the user gets instead."""
    doc = _doc_with_a_higher_duplicate()
    commands.convert_to_rgba(doc)
    layer = doc.layers[0]
    doc.former_indices[layer.uid] = np.zeros((1, 2), dtype=np.uint8)
    commands.convert_to_indexed(doc)

    np.testing.assert_array_equal(doc.layers[0].pixels, [[1, 5, 0]])
    assert len(doc.warnings) == 1


def test_a_layer_added_after_the_conversion_leaves_the_mixed_case_warning():
    """The rule is "every layer had a hint", not "most did": a document with
    one unhinted layer still has index identity to lose, so the memo stands."""
    doc = _doc_with_a_higher_duplicate()
    commands.convert_to_rgba(doc)
    doc.layers.append(
        Layer(pixels=np.zeros((1, 3, 4), dtype=np.uint8))
    )
    commands.convert_to_indexed(doc)

    np.testing.assert_array_equal(doc.layers[0].pixels, [[7, 5, 0]])
    assert len(doc.warnings) == 1


def test_a_different_supplied_palette_ignores_the_hint():
    """Identity, not equality, exactly as the memo already is: a palette the
    caller supplied is one this document was never measured against, so the
    remembered indices say nothing about it."""
    doc = _doc_with_a_higher_duplicate()
    other = Palette(entries=np.array(doc.palette.entries), trns_length=6)
    commands.convert_to_rgba(doc)
    commands.convert_to_indexed(doc, other)

    np.testing.assert_array_equal(doc.layers[0].pixels, [[1, 5, 0]])


def test_a_fully_hinted_round_trip_announces_nothing():
    """The point of the whole arrangement, stated as its own assertion. The
    memo is still computed (it describes the fallback), but a conversion where
    every layer came home exactly has nothing to tell the user about.

    Separate from the bit-exactness test above deliberately: pinning the
    indices alone leaves the warning rule untested, and a warning that fires
    when nothing was renumbered is the false alarm this change exists to end.
    """
    doc = _doc_with_a_higher_duplicate()
    commands.convert_to_rgba(doc)
    assert doc.former_renumbering_warning is not None  # the fallback still would
    commands.convert_to_indexed(doc)

    assert doc.warnings == []


def test_the_writeback_restores_a_single_layers_remembered_indices():
    """The measured defect's own shape: the real files that renumber are
    single-layer PNGs, and every writing codec goes through this one function,
    so fixing it here fixes the save-back path for all of them at once."""
    doc = _doc_with_a_higher_duplicate()
    commands.convert_to_rgba(doc, restore_on_save=True)

    result = convert.writeback_to_source_palette(doc, save_flatten(doc))
    assert result is not None
    np.testing.assert_array_equal(result.indices, [[7, 5, 0]])


def test_a_multi_layer_composite_falls_back_without_raising():
    """A flattened composite has no per-layer index identity, so there is no
    hint that could apply to it. Falling back is the answer; refusing would
    rewrite the file's whole format to avoid renumbering a few pixels."""
    doc = _doc_with_a_higher_duplicate()
    doc.layers.append(Layer(pixels=np.full((1, 3), 5, dtype=np.uint8)))
    commands.convert_to_rgba(doc, restore_on_save=True)

    result = convert.writeback_to_source_palette(doc, save_flatten(doc))
    assert result is not None
    np.testing.assert_array_equal(result.indices, [[1, 5, 0]])


def test_naming_the_layer_restores_its_indices_in_a_multi_layer_document():
    """What the animated formats do: they write one frame per layer, so they
    can say which layer a buffer is and get the exact indices back even though
    the document has several."""
    doc = _doc_with_a_higher_duplicate()
    doc.layers.append(Layer(pixels=np.full((1, 3), 5, dtype=np.uint8)))
    commands.convert_to_rgba(doc, restore_on_save=True)

    first = doc.layers[0]
    result = convert.writeback_to_source_palette(doc, first.pixels, layer=first)
    assert result is not None
    np.testing.assert_array_equal(result.indices, [[7, 5, 0]])


def test_an_opaque_palette_with_room_gains_a_transparent_entry_for_invisible_pixels():
    """`#030405` at alpha 0 has no entry in a palette with no transparent one.
    With room left, a transparent entry is appended rather than refusing, and
    every existing entry keeps its number. Revert: drop the append from
    `to_indexed`, and the conversion refuses with a count of 1."""
    palette = _opaque_palette(255)
    doc = _rgba_row((3, 4, 5, 0), tuple(palette.entries[7]))

    conversion = convert.to_indexed(doc, palette)

    result = conversion.scalars.palette
    assert len(result) == 256
    assert tuple(result.entries[255]) == (0, 0, 0, 0)
    assert result.transparent_index == 255
    assert result.trns_length == 256
    np.testing.assert_array_equal(result.entries[:255], palette.entries)
    np.testing.assert_array_equal(conversion.layers[0].pixels, [[255, 7]])


def test_an_appended_transparent_entry_is_only_for_invisible_pixels():
    """A visible colour the palette lacks still refuses, and the count
    covers only it: the invisible pixel had somewhere to go."""
    palette = _opaque_palette(8)
    doc = _rgba_row((3, 4, 5, 0), (3, 4, 5, 255))

    with pytest.raises(ConversionRefused) as caught:
        convert.to_indexed(doc, palette)
    assert caught.value.pixel_count == 1
    assert caught.value.colors == ((3, 4, 5, 255),)


def test_a_palette_that_needs_nothing_appended_is_kept_as_it_is():
    """No invisible pixel, no new entry: the palette converted onto is the
    very object supplied."""
    palette = _opaque_palette(8)
    doc = _rgba_row(tuple(palette.entries[2]))

    assert convert.to_indexed(doc, palette).scalars.palette is palette


def test_an_appended_entry_past_a_four_bit_palette_promotes_the_save_depth():
    """A 16-entry palette saved at 4 bits has no index 16, so the converted
    document must save deeper or it is invalid."""
    palette = _opaque_palette(16)
    doc = Document(
        size=Size(2, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.array([[1, 2]], dtype=np.uint8))],
        palette=palette,
        save_bit_depth=4,
    )
    commands.convert_to_rgba(doc)
    doc.layers[0].pixels[0, 0] = (3, 4, 5, 0)

    commands.convert_to_indexed(doc)

    assert len(doc.palette) == 17
    assert doc.save_bit_depth == 8
    np.testing.assert_array_equal(doc.layers[0].pixels, [[16, 2]])
    doc.validate()
