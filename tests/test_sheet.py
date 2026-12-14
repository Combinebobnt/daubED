"""Slicing a sprite sheet into layers: `core/sheet.py`.

Qt-free like the module it tests. The indexed fixtures put the transparent
index at 5, not 0: with it at 0, a cell of zeros reads as empty by accident,
and a check comparing against 0 instead of asking the palette would pass.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from daubed.core import sheet
from daubed.core.color_profile import ColorProfile
from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.core.resolution import Resolution, ResolutionUnit
from daubed.core.sheet import PackLayout, PackRefused, SheetGrid, SliceRefused
from tools.make_corpus import corpus_files


def make_palette(count: int = 16, transparent: tuple[int, ...] = (5,)) -> Palette:
    """Distinct opaque colours, fully transparent only at `transparent`."""
    entries = np.zeros((count, 4), dtype=np.uint8)
    for i in range(count):
        entries[i] = (1 + (i * 11) % 254, 1 + (i * 37) % 254, 1 + (i * 71) % 254, 255)
    for i in transparent:
        entries[i] = (0, 0, 0, 0)
    return Palette(entries=entries, trns_length=count)


def indexed_sheet(pixels: np.ndarray, palette: Palette | None = None, **kwargs) -> Document:
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    doc = Document(
        size=Size(pixels.shape[1], pixels.shape[0]),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Sheet")],
        palette=palette if palette is not None else make_palette(),
        **kwargs,
    )
    doc.validate()
    return doc


def rgba_sheet(pixels: np.ndarray) -> Document:
    doc = Document(
        size=Size(pixels.shape[1], pixels.shape[0]),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.ascontiguousarray(pixels, dtype=np.uint8), name="Sheet")],
    )
    doc.validate()
    return doc


def numbered_cells(columns: int, rows: int, cell: Size) -> tuple[np.ndarray, list[int]]:
    """An indexed sheet whose cells are filled with their reading-order number,
    1-based and skipping 5 (the transparent index) so no cell reads as empty."""
    values = [v for v in range(1, 64) if v != 5][: columns * rows]
    pixels = np.zeros((rows * cell.h, columns * cell.w), dtype=np.uint8)
    for n, value in enumerate(values):
        row, column = divmod(n, columns)
        pixels[row * cell.h : (row + 1) * cell.h, column * cell.w : (column + 1) * cell.w] = value
    return pixels, values


# ----------------------------------------------------------------------
# Grid geometry
# ----------------------------------------------------------------------


def test_plain_grid_takes_every_whole_cell_in_reading_order():
    rects = sheet.grid_cells(Size(8, 6), SheetGrid(cell=Size(4, 3)))
    assert rects == [Rect(0, 0, 4, 3), Rect(4, 0, 4, 3), Rect(0, 3, 4, 3), Rect(4, 3, 4, 3)]


def test_margin_and_spacing_place_the_cells():
    grid = SheetGrid(cell=Size(3, 2), margin=Point(1, 2), spacing=Point(2, 1))
    rects = sheet.grid_cells(Size(14, 10), grid)
    # x: 1, 6, 11 (11 + 3 = 14 fits exactly); y: 2, 5, 8 (8 + 2 = 10 fits).
    xs = [1, 6, 11]
    ys = [2, 5, 8]
    assert rects == [Rect(x, y, 3, 2) for y in ys for x in xs]
    assert sheet.unused_extent(Size(14, 10), grid) == Size(0, 0)


def test_the_remainder_is_reported_and_not_padded_into_a_partial_cell():
    grid = SheetGrid(cell=Size(4, 4), margin=Point(1, 0), spacing=Point(1, 2))
    size = Size(14, 11)
    rects = sheet.grid_cells(size, grid)
    # Columns at 1, 6 (a third would end at 15); rows at 0, 6 (a third at 16).
    assert rects == [Rect(1, 0, 4, 4), Rect(6, 0, 4, 4), Rect(1, 6, 4, 4), Rect(6, 6, 4, 4)]
    assert all(r.right <= size.w and r.bottom <= size.h for r in rects)
    assert sheet.unused_extent(size, grid) == Size(4, 1)


def test_a_sheet_that_is_exactly_one_cell_gives_one_cell():
    assert sheet.grid_cells(Size(5, 7), SheetGrid(cell=Size(5, 7))) == [Rect(0, 0, 5, 7)]
    assert sheet.unused_extent(Size(5, 7), SheetGrid(cell=Size(5, 7))) == Size(0, 0)


def test_grid_shape_counts_without_refusing_zero():
    assert sheet.grid_shape(Size(10, 4), SheetGrid(cell=Size(3, 5))) == (3, 0)


@pytest.mark.parametrize(
    "size, columns, rows, margin, spacing",
    [
        (Size(12, 8), 3, 2, Point(0, 0), Point(0, 0)),
        (Size(10, 10), 4, 3, Point(0, 0), Point(0, 0)),
        (Size(100, 60), 3, 2, Point(20, 5), Point(0, 0)),
        (Size(50, 31), 4, 3, Point(2, 1), Point(3, 2)),
    ],
)
def test_grid_from_count_round_trips_to_the_equivalent_cell_size_grid(
    size, columns, rows, margin, spacing
):
    """The count grid's rects are the first `columns` x `rows` of the plain
    cell-size grid with the same cell, margin and spacing."""
    by_count = sheet.grid_from_count(size, columns, rows, margin, spacing)
    rects = sheet.grid_cells(size, by_count)
    assert len(rects) == columns * rows

    cell = by_count.cell
    by_size = sheet.grid_cells(size, SheetGrid(cell=cell, margin=margin, spacing=spacing))
    expected = [
        r for r in by_size
        if (r.x - margin.x) // (cell.w + spacing.x) < columns
        and (r.y - margin.y) // (cell.h + spacing.y) < rows
    ]
    assert rects == expected


def test_a_floored_count_grid_does_not_grow_an_extra_column():
    """10 wide into 4 columns floors to cells 2 wide, and five of those fit:
    without the cap the grid would return five columns, not the four asked."""
    grid = sheet.grid_from_count(Size(10, 2), 4, 1)
    assert grid.cell == Size(2, 2)
    uncapped = SheetGrid(cell=grid.cell)
    assert len(sheet.grid_cells(Size(10, 2), uncapped)) == 5
    assert [r.x for r in sheet.grid_cells(Size(10, 2), grid)] == [0, 2, 4, 6]
    assert sheet.unused_extent(Size(10, 2), grid) == Size(2, 0)


def test_grid_from_count_refuses_what_cannot_fit():
    with pytest.raises(SliceRefused, match="at least 1"):
        sheet.grid_from_count(Size(10, 10), 0, 2)
    with pytest.raises(SliceRefused, match="do not fit"):
        sheet.grid_from_count(Size(10, 10), 11, 1)
    with pytest.raises(SliceRefused, match="do not fit"):
        sheet.grid_from_count(Size(10, 10), 2, 2, margin=Point(5, 0))


# ----------------------------------------------------------------------
# Grid refusals
# ----------------------------------------------------------------------


def test_a_zero_cell_size_is_refused_as_a_value_error():
    with pytest.raises(ValueError, match="at least 1x1"):
        sheet.grid_cells(Size(8, 8), SheetGrid(cell=Size(0, 4)))


@pytest.mark.parametrize(
    "margin, spacing",
    [(Point(-1, 0), Point(0, 0)), (Point(0, 0), Point(0, -1))],
)
def test_negative_margin_or_spacing_is_refused(margin, spacing):
    with pytest.raises(SliceRefused, match="cannot be negative"):
        sheet.grid_cells(Size(8, 8), SheetGrid(cell=Size(2, 2), margin=margin, spacing=spacing))


def test_zero_whole_cells_is_refused():
    with pytest.raises(SliceRefused, match="No whole 9x2 cell fits in this 8x8 image"):
        sheet.grid_cells(Size(8, 8), SheetGrid(cell=Size(9, 2)))


def test_more_than_max_cells_is_refused_before_building_rects(monkeypatch):
    monkeypatch.setattr(sheet, "MAX_CELLS", 3)
    # 2x2 cells on a 4x4 sheet makes 4, one over the patched cap.
    with pytest.raises(SliceRefused, match="makes 4 cells, more than the 3"):
        sheet.grid_cells(Size(4, 4), SheetGrid(cell=Size(2, 2)))
    assert len(sheet.grid_cells(Size(4, 2), SheetGrid(cell=Size(2, 2)))) == 2


def test_max_cells_refusal_reaches_slice_sheet_before_any_copy(monkeypatch):
    monkeypatch.setattr(sheet, "MAX_CELLS", 3)
    doc = indexed_sheet(np.ones((4, 4), dtype=np.uint8))
    with pytest.raises(SliceRefused, match="more than the 3"):
        sheet.slice_sheet(doc, SheetGrid(cell=Size(2, 2)), name="s")


def test_max_cells_is_1024():
    assert sheet.MAX_CELLS == 1024


# ----------------------------------------------------------------------
# Slicing
# ----------------------------------------------------------------------


def test_reading_order_becomes_bottom_up_layer_order():
    """Pixel content per layer position, so a column-major traversal fails even
    though the names would still read 1..6 in order."""
    cell = Size(2, 3)
    pixels, values = numbered_cells(columns=3, rows=2, cell=cell)
    doc = indexed_sheet(pixels)

    sliced = sheet.slice_sheet(doc, SheetGrid(cell=cell), name="walk")

    assert [int(layer.pixels[0, 0]) for layer in sliced.layers] == values
    for layer, value in zip(sliced.layers, values):
        assert np.all(layer.pixels == value)
    assert [layer.name for layer in sliced.layers] == [f"walk {n}" for n in range(1, 7)]
    assert sliced.size == cell


@pytest.mark.parametrize("extension", [".apng", ".gif"])
def test_a_sliced_sheet_exports_as_an_animation_playing_in_cell_order(tmp_path, extension):
    """Decoded by Pillow, not this program's own readers, so a writer and
    reader agreeing on a wrong order cannot pass: frame i is cell i's colour."""
    from PIL import Image

    from daubed.io import formats

    cell = Size(2, 3)
    pixels, values = numbered_cells(columns=3, rows=2, cell=cell)
    doc = indexed_sheet(pixels)
    sliced = sheet.slice_sheet(doc, SheetGrid(cell=cell), name="walk")
    path = tmp_path / f"walk{extension}"
    formats.save_any(sliced, path)

    image = Image.open(path)
    assert image.n_frames == len(values)
    for frame, value in enumerate(values):
        image.seek(frame)
        rgba = np.asarray(image.convert("RGBA"))
        assert (rgba == doc.palette.entries[value]).all(), (frame, value)


def test_sliced_indices_equal_the_source_indices_exactly():
    rng = np.random.default_rng(7)
    palette = make_palette(count=16, transparent=(5,))
    pixels = rng.integers(0, 16, size=(9, 12), dtype=np.uint8)
    doc = indexed_sheet(pixels, palette=palette)
    grid = SheetGrid(cell=Size(3, 4), margin=Point(1, 0), spacing=Point(1, 1))

    sliced = sheet.slice_sheet(doc, grid, name="s", skip_empty=False)

    rects = sheet.grid_cells(doc.size, grid)
    assert len(sliced.layers) == len(rects)
    for layer, rect in zip(sliced.layers, rects):
        assert layer.pixels.dtype == np.uint8
        assert np.array_equal(layer.pixels, pixels[rect.slices()])


def test_the_cells_are_copies_not_views_of_the_sheet():
    pixels, _ = numbered_cells(columns=2, rows=2, cell=Size(3, 3))
    doc = indexed_sheet(pixels)
    before = doc.layers[0].pixels.copy()

    sliced = sheet.slice_sheet(doc, SheetGrid(cell=Size(3, 3)), name="s")
    for layer in sliced.layers:
        layer.pixels[:] = 9

    assert np.array_equal(doc.layers[0].pixels, before)


def test_the_sheet_document_is_left_untouched():
    pixels, _ = numbered_cells(columns=2, rows=1, cell=Size(2, 2))
    doc = indexed_sheet(pixels, offsets=Point(3, 4))
    revision, layer_revision = doc.revision, doc.layers[0].revision

    sheet.slice_sheet(doc, SheetGrid(cell=Size(2, 2)), name="s")

    assert doc.revision == revision
    assert doc.layers[0].revision == layer_revision
    assert len(doc.layers) == 1
    assert doc.offsets == Point(3, 4)


def test_the_sliced_document_carries_kind_palette_depth_resolution_and_profile_only():
    palette = make_palette(count=16, transparent=(5,))
    resolution = Resolution(Fraction(3780), Fraction(3780), ResolutionUnit.METRE)
    profile = ColorProfile(gamma=55555)
    pixels = np.full((4, 8), 3, dtype=np.uint8)
    doc = indexed_sheet(
        pixels, palette=palette, save_bit_depth=4, offsets=Point(2, 2),
        resolution=resolution, color_profile=profile, loop_count=0,
    )

    sliced = sheet.slice_sheet(doc, SheetGrid(cell=Size(4, 4)), name="s")

    assert sliced.kind is PixelKind.INDEX8
    assert sliced.palette is palette
    assert sliced.save_bit_depth == 4
    assert sliced.resolution == resolution
    assert sliced.color_profile == profile
    assert sliced.offsets is None
    assert sliced.source is None
    assert sliced.loop_count is None
    assert all(layer.frame is None for layer in sliced.layers)


def test_cells_carry_the_sheet_layers_opacity_and_blend_but_not_its_state():
    """The same fields an import keeps: a half-opaque Multiply sheet slices
    into half-opaque Multiply cells, while hidden and locked stay behind."""
    pixels = np.zeros((2, 4, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    doc = rgba_sheet(pixels)
    layer = doc.layers[0]
    layer.opacity = 0.5
    layer.blend_mode = BlendMode.MULTIPLY
    layer.visible = False
    layer.locked = True

    sliced = sheet.slice_sheet(doc, SheetGrid(cell=Size(2, 2)), name="s")

    assert [cell.opacity for cell in sliced.layers] == [0.5, 0.5]
    assert all(cell.blend_mode is BlendMode.MULTIPLY for cell in sliced.layers)
    assert all(cell.visible and not cell.locked for cell in sliced.layers)


# ----------------------------------------------------------------------
# Skipping empty cells
# ----------------------------------------------------------------------


def test_indexed_skip_asks_the_palette_with_transparent_at_5_not_0():
    """Cells: all 5 (empty), all 0 (opaque, kept), all 5 (empty), all 2."""
    pixels = np.zeros((2, 8), dtype=np.uint8)
    pixels[:, 0:2] = 5
    pixels[:, 2:4] = 0
    pixels[:, 4:6] = 5
    pixels[:, 6:8] = 2
    doc = indexed_sheet(pixels, palette=make_palette(transparent=(5,)))

    sliced = sheet.slice_sheet(doc, SheetGrid(cell=Size(2, 2)), name="s")

    assert [layer.name for layer in sliced.layers] == ["s 2", "s 4"]
    assert [int(layer.pixels[0, 0]) for layer in sliced.layers] == [0, 2]


def test_multiple_transparent_indices_all_count_as_empty():
    """A cell mixing 5 and 9, both transparent, is empty; one mixing 5 and 6 is not."""
    pixels = np.zeros((2, 6), dtype=np.uint8)
    pixels[:, 0:2] = [[5, 9], [9, 5]]
    pixels[:, 2:4] = [[5, 6], [5, 5]]
    pixels[:, 4:6] = 9
    doc = indexed_sheet(pixels, palette=make_palette(transparent=(5, 9)))

    sliced = sheet.slice_sheet(doc, SheetGrid(cell=Size(2, 2)), name="s")

    assert [layer.name for layer in sliced.layers] == ["s 2"]


def test_a_palette_with_no_transparent_index_skips_nothing():
    pixels = np.full((2, 4), 5, dtype=np.uint8)
    doc = indexed_sheet(pixels, palette=make_palette(transparent=()))

    sliced = sheet.slice_sheet(doc, SheetGrid(cell=Size(2, 2)), name="s")

    assert [layer.name for layer in sliced.layers] == ["s 1", "s 2"]


def test_truecolour_skip_reads_alpha_only():
    pixels = np.zeros((2, 6, 4), dtype=np.uint8)
    pixels[:, 0:2] = (200, 10, 10, 0)  # coloured but fully transparent: empty
    pixels[0, 3] = (0, 0, 0, 1)  # one barely visible pixel: kept
    pixels[:, 4:6] = (0, 0, 0, 255)
    doc = rgba_sheet(pixels)

    sliced = sheet.slice_sheet(doc, SheetGrid(cell=Size(2, 2)), name="s")

    assert [layer.name for layer in sliced.layers] == ["s 2", "s 3"]
    assert sliced.kind is PixelKind.RGBA8
    assert sliced.palette is None
    assert np.array_equal(sliced.layers[0].pixels, pixels[:, 2:4])


def test_empty_cells_reports_each_cell_in_reading_order():
    """The dialog's "(M empty)" figure: same rule as the skip, transparent at 5."""
    pixels = np.zeros((4, 4), dtype=np.uint8)
    pixels[0:2, 2:4] = 5
    pixels[2:4, 0:2] = 5
    doc = indexed_sheet(pixels, palette=make_palette(transparent=(5,)))
    grid = SheetGrid(cell=Size(2, 2))

    assert sheet.empty_cells(doc, grid) == (False, True, True, False)

    opaque = indexed_sheet(pixels, palette=make_palette(transparent=()))
    assert sheet.empty_cells(opaque, grid) == (False, False, False, False)


def test_skip_empty_off_keeps_every_cell():
    pixels = np.full((2, 4), 5, dtype=np.uint8)
    doc = indexed_sheet(pixels)

    sliced = sheet.slice_sheet(doc, SheetGrid(cell=Size(2, 2)), name="s", skip_empty=False)

    assert [layer.name for layer in sliced.layers] == ["s 1", "s 2"]


# ----------------------------------------------------------------------
# Slice refusals
# ----------------------------------------------------------------------


def test_a_multi_layer_sheet_is_refused_not_flattened():
    doc = indexed_sheet(np.ones((4, 4), dtype=np.uint8))
    doc.layers.append(Layer(pixels=np.ones((4, 4), dtype=np.uint8), name="Frame 2"))
    doc.layers.append(Layer(pixels=np.ones((4, 4), dtype=np.uint8), name="Frame 3"))

    with pytest.raises(SliceRefused, match="^This image has 3 layers; flatten it before slicing.$"):
        sheet.slice_sheet(doc, SheetGrid(cell=Size(2, 2)), name="s")
    assert len(doc.layers) == 3


def test_zero_cells_is_refused_by_slice_sheet():
    doc = indexed_sheet(np.ones((4, 4), dtype=np.uint8))
    with pytest.raises(SliceRefused, match="No whole"):
        sheet.slice_sheet(doc, SheetGrid(cell=Size(5, 5)), name="s")


def test_every_cell_empty_is_refused():
    doc = indexed_sheet(np.full((4, 4), 5, dtype=np.uint8))
    with pytest.raises(SliceRefused, match="All 4 cells are empty"):
        sheet.slice_sheet(doc, SheetGrid(cell=Size(2, 2)), name="s")


def test_slice_refused_is_a_value_error():
    assert issubclass(SliceRefused, ValueError)


# ----------------------------------------------------------------------
# Packing frames into a sheet
# ----------------------------------------------------------------------

FRAME = Size(4, 3)


def frames_doc(
    count: int,
    *,
    hidden: tuple[int, ...] = (),
    palette: Palette | None = None,
    **kwargs,
) -> Document:
    """An indexed document of `count` solid frames, frame k filled with
    `frame_value(k)`. Hidden layers get value 9 and are never packed."""
    layers = []
    for k in range(count):
        value = 9 if k in hidden else frame_value(k)
        layers.append(
            Layer(
                pixels=np.full((FRAME.h, FRAME.w), value, dtype=np.uint8),
                name=f"Frame {k}",
                visible=k not in hidden,
            )
        )
    doc = Document(
        size=FRAME,
        kind=PixelKind.INDEX8,
        layers=layers,
        palette=palette if palette is not None else make_palette(),
        **kwargs,
    )
    doc.validate()
    return doc


def frame_value(k: int) -> int:
    """Distinct per frame, never 5 (transparent) or 9 (the hidden marker)."""
    return [1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14][k]


@pytest.mark.parametrize(
    "count, layout, expected",
    [
        (4, PackLayout(columns=2), (2, 2, Size(8, 6))),
        (5, PackLayout(columns=2), (2, 3, Size(8, 9))),
        (3, PackLayout(columns=3, margin=Point(2, 1)), (3, 1, Size(16, 5))),
        (5, PackLayout(columns=3, margin=Point(1, 2), spacing=Point(3, 1)), (3, 2, Size(20, 11))),
        (3, PackLayout(columns=10), (3, 1, Size(12, 3))),
    ],
)
def test_pack_shape_puts_margin_on_every_side_and_spacing_between(count, layout, expected):
    assert sheet.pack_shape(count, FRAME, layout) == expected


def test_pack_cells_follow_reading_order_with_margin_and_spacing():
    layout = PackLayout(columns=2, margin=Point(1, 2), spacing=Point(3, 1))
    assert sheet.pack_cells(3, FRAME, layout) == [
        Rect(1, 2, 4, 3), Rect(8, 2, 4, 3), Rect(1, 6, 4, 3),
    ]


def test_frame_k_lands_in_cell_k():
    doc = frames_doc(5)
    layout = PackLayout(columns=2, margin=Point(1, 1), spacing=Point(2, 1))
    packed = sheet.pack_sheet(doc, layout)
    pixels = packed.layers[0].pixels
    for k, rect in enumerate(sheet.pack_cells(5, FRAME, layout)):
        assert (pixels[rect.slices()] == frame_value(k)).all(), k


def test_fill_is_the_transparent_index_at_5_not_0():
    packed = sheet.pack_sheet(
        frames_doc(3), PackLayout(columns=2, margin=Point(1, 1), spacing=Point(1, 1))
    )
    pixels = packed.layers[0].pixels
    assert pixels[0, 0] == 5  # margin
    assert pixels[1, 5] == 5  # gutter
    assert (pixels[5:8, 6:10] == 5).all()  # the trailing cell
    assert not (pixels == 0).any()


def test_truecolour_fill_is_transparent_black():
    layers = [
        Layer(pixels=np.full((FRAME.h, FRAME.w, 4), (10 * k, 20, 30, 255), dtype=np.uint8))
        for k in range(1, 4)
    ]
    doc = Document(size=FRAME, kind=PixelKind.RGBA8, layers=layers)
    packed = sheet.pack_sheet(doc, PackLayout(columns=2, margin=Point(1, 0)))
    pixels = packed.layers[0].pixels
    assert packed.kind is PixelKind.RGBA8
    assert (pixels[:, 0] == 0).all()
    assert (pixels[3:6, 5:9] == 0).all()
    assert (pixels[0:3, 1:5] == (10, 20, 30, 255)).all()


def test_hidden_layers_are_skipped_and_counted_in_the_notes():
    doc = frames_doc(4, hidden=(1,))
    packed = sheet.pack_sheet(doc, PackLayout(columns=3))
    pixels = packed.layers[0].pixels
    assert packed.size == Size(12, 3)
    assert not (pixels == 9).any()
    assert [int(pixels[0, 4 * c]) for c in range(3)] == [
        frame_value(0),
        frame_value(2),
        frame_value(3),
    ]
    assert "1 hidden layer skipped." in sheet.pack_notes(doc)


def test_pack_notes_count_frames_hidden_by_their_group():
    doc = frames_doc(4, hidden=(2,))
    parent = LayerGroup(next_uid(), "Hidden takes", visible=False)
    doc.layer_groups = (parent,)
    doc.layers[1].set_group(parent.uid)
    doc.layers[2].set_group(parent.uid)
    doc.validate()

    packed = sheet.pack_sheet(doc, PackLayout(columns=2))
    assert packed.size == Size(8, 3)
    assert [int(v) for v in packed.layers[0].pixels[0, ::4]] == [frame_value(0), frame_value(3)]
    assert sheet.pack_notes(doc) == ("2 hidden layers skipped.",)


def test_notes_name_opacity_blend_and_offsets_only_when_they_apply():
    doc = frames_doc(2)
    assert sheet.pack_notes(doc) == ()
    doc.layers[1].blend_mode = BlendMode.MULTIPLY
    doc.offsets = Point(2, 3)
    notes = sheet.pack_notes(doc)
    assert any("blend" in note for note in notes)
    assert any("offsets" in note for note in notes)
    assert not any("delays" in note for note in notes)
    doc.loop_count = 0
    assert any("delays" in note for note in sheet.pack_notes(doc))
    # A hidden layer's opacity is not a packed layer's.
    doc = frames_doc(3, hidden=(2,))
    doc.layers[2].opacity = 0.5
    assert sheet.pack_notes(doc) == ("1 hidden layer skipped.",)


def test_no_transparent_index_refuses_fill_and_packs_without():
    palette = make_palette(transparent=())
    doc = frames_doc(4, palette=palette)
    for layout in (
        PackLayout(columns=3),
        PackLayout(columns=2, margin=Point(1, 0)),
        PackLayout(columns=2, spacing=Point(0, 1)),
    ):
        with pytest.raises(PackRefused, match="transparent"):
            sheet.pack_sheet(doc, layout)
    packed = sheet.pack_sheet(doc, PackLayout(columns=2))
    assert packed.size == Size(8, 6)


def test_the_sheet_carries_kind_palette_depth_resolution_and_profile_only():
    resolution = Resolution(Fraction(72), Fraction(72), ResolutionUnit.INCH)
    profile = ColorProfile(gamma=55555)
    doc = frames_doc(
        2, save_bit_depth=4, resolution=resolution, color_profile=profile,
        offsets=Point(1, 2), loop_count=3,
    )
    doc.layers[0].frame = FrameInfo(delay_ms=100)
    packed = sheet.pack_sheet(doc, PackLayout(columns=2))
    assert packed.kind is PixelKind.INDEX8
    assert packed.palette is doc.palette
    assert packed.save_bit_depth == 4
    assert packed.resolution == resolution
    assert packed.color_profile == profile
    assert packed.offsets is None
    assert packed.loop_count is None
    assert [layer.name for layer in packed.layers] == ["Sheet"]
    assert packed.layers[0].frame is None


def test_packing_leaves_the_source_untouched():
    doc = frames_doc(3)
    before = [layer.pixels.copy() for layer in doc.layers]
    revision = doc.revision
    packed = sheet.pack_sheet(doc, PackLayout(columns=2, margin=Point(1, 1)))
    packed.layers[0].pixels[...] = 0
    assert doc.revision == revision
    assert len(doc.layers) == 3
    for layer, original in zip(doc.layers, before):
        assert np.array_equal(layer.pixels, original)


@pytest.mark.parametrize(
    "count, layout",
    [
        (5, PackLayout(columns=2, margin=Point(2, 1), spacing=Point(1, 3))),
        (7, PackLayout(columns=3, margin=Point(1, 1), spacing=Point(2, 2))),
        (6, PackLayout(columns=3)),
        # Margin past a cell plus a gutter: the uncapped cell-size grid finds
        # an extra column and row of fill in the trailing margin.
        (5, PackLayout(columns=2, margin=Point(6, 5), spacing=Point(1, 1))),
    ],
)
def test_a_packed_sheet_slices_back_into_its_frames(count, layout):
    doc = frames_doc(count)
    packed = sheet.pack_sheet(doc, layout)
    columns, rows, size = sheet.pack_shape(count, FRAME, layout)
    for grid in (
        SheetGrid(cell=FRAME, margin=layout.margin, spacing=layout.spacing),
        sheet.grid_from_count(size, columns, rows, layout.margin, layout.spacing),
    ):
        assert grid.cell == FRAME
        sliced = sheet.slice_sheet(packed, grid, name="f")
        assert len(sliced.layers) == count
        for k, layer in enumerate(sliced.layers):
            assert (layer.pixels == frame_value(k)).all(), (grid, k)


@pytest.mark.parametrize(
    "count, layout, match",
    [
        (1, PackLayout(columns=1), "two visible layers"),
        (3, PackLayout(columns=0), "at least 1"),
        (3, PackLayout(columns=2, margin=Point(-1, 0)), "negative"),
        (3, PackLayout(columns=2, spacing=Point(0, -1)), "negative"),
    ],
)
def test_pack_refusals(count, layout, match):
    with pytest.raises(PackRefused, match=match):
        sheet.pack_shape(count, FRAME, layout)


def test_a_one_frame_document_is_refused_by_pack_sheet():
    with pytest.raises(PackRefused):
        sheet.pack_sheet(frames_doc(2, hidden=(1,)), PackLayout(columns=1))


def test_the_cell_cap_counts_trailing_fill(monkeypatch):
    monkeypatch.setattr(sheet, "MAX_CELLS", 4)
    sheet.pack_shape(4, FRAME, PackLayout(columns=2))
    # 5 frames in 4 columns is 8 cells, 3 of them fill.
    with pytest.raises(PackRefused, match="8 cells"):
        sheet.pack_shape(5, FRAME, PackLayout(columns=4))


def test_the_side_cap_is_checked_before_allocating(monkeypatch):
    monkeypatch.setattr(sheet, "MAX_SHEET_SIDE", 12)
    doc = frames_doc(4)
    assert sheet.pack_sheet(doc, PackLayout(columns=3)).size == Size(12, 6)
    monkeypatch.setattr(np, "full", None)
    with pytest.raises(PackRefused, match="12 pixel"):
        sheet.pack_sheet(doc, PackLayout(columns=4))
    with pytest.raises(PackRefused, match="12 pixel"):
        sheet.pack_sheet(doc, PackLayout(columns=1, spacing=Point(0, 1)))


def test_pack_refused_is_a_value_error():
    assert issubclass(PackRefused, ValueError)


# Detection

BG = 5  # the transparent index in make_palette's default


def blank(h: int, w: int, value: int = BG) -> np.ndarray:
    return np.full((h, w), value, dtype=np.uint8)


def paint(pixels: np.ndarray, rect: Rect, value) -> None:
    pixels[rect.y : rect.bottom, rect.x : rect.right] = value


#: Five sprites at unequal gaps. The first row is ragged: the right-hand
#: sprite is the taller one and starts higher, so a sort by top edge alone
#: would put it first.
IRREGULAR = [
    Rect(2, 10, 6, 20),
    Rect(14, 4, 10, 30),
    Rect(30, 12, 3, 8),
    Rect(4, 40, 10, 6),
    Rect(20, 42, 2, 6),
]


def irregular_sheet() -> Document:
    pixels = blank(50, 60)
    for value, rect in zip((1, 2, 3, 4, 6), IRREGULAR):
        paint(pixels, rect, value)
    # A hole and a notch, so a box is the content's bounds, not a filled rect.
    pixels[20, 4] = BG
    pixels[4, 14] = BG
    return indexed_sheet(pixels)


def test_detection_finds_irregular_sprites_in_rows_then_columns():
    doc = irregular_sheet()
    assert sheet.detect_boxes(doc) == IRREGULAR
    background = sheet.detect_background(doc)
    assert (background.label, background.fill) == ("transparent", BG)


def test_a_short_box_starting_highest_does_not_split_a_top_aligned_row():
    # B is short and 1 px higher; the tall frames' centres fall below it.
    a, b, c = Rect(0, 1, 10, 40), Rect(20, 0, 10, 10), Rect(40, 1, 10, 40)
    pixels = blank(50, 60)
    for value, rect in zip((1, 2, 3), (a, b, c)):
        paint(pixels, rect, value)
    assert sheet.detect_boxes(indexed_sheet(pixels)) == [a, b, c]


def test_separate_rows_stay_separate():
    upper, lower = Rect(10, 2, 6, 10), Rect(2, 15, 6, 10)
    pixels = blank(30, 20)
    paint(pixels, upper, 1)
    paint(pixels, lower, 2)
    assert sheet.detect_boxes(indexed_sheet(pixels)) == [upper, lower]


def _two_pieces(gap: int, direction: str) -> Document:
    pixels = blank(40, 40)
    paint(pixels, Rect(3, 3, 2, 2), 1)
    dx = gap + 2 if direction in ("h", "d") else 0
    dy = gap + 2 if direction in ("v", "d") else 0
    paint(pixels, Rect(3 + dx, 3 + dy, 2, 2), 2)
    return indexed_sheet(pixels)


@pytest.mark.parametrize("merge", [2, 4, 5])
@pytest.mark.parametrize("direction", ["h", "v", "d"])
def test_pieces_join_exactly_within_the_merge_distance(merge, direction):
    assert len(sheet.detect_boxes(_two_pieces(merge, direction), merge)) == 1
    assert len(sheet.detect_boxes(_two_pieces(merge, direction), merge - 1)) == 2
    assert len(sheet.detect_boxes(_two_pieces(merge + 1, direction), merge)) == 2


def test_a_sprite_touching_the_right_or_bottom_edge_keeps_its_box():
    pixels = blank(20, 30)
    corner = Rect(26, 15, 4, 5)
    side = Rect(10, 17, 3, 3)
    paint(pixels, corner, 1)
    paint(pixels, side, 2)
    paint(pixels, Rect(2, 2, 3, 3), 3)
    assert sheet.detect_boxes(indexed_sheet(pixels), 2) == [Rect(2, 2, 3, 3), side, corner]


def test_merge_zero_and_negative_merge():
    assert len(sheet.detect_boxes(_two_pieces(1, "h"), 0)) == 2
    with pytest.raises(SliceRefused, match="negative"):
        sheet.detect_boxes(_two_pieces(1, "h"), -1)


def test_no_foreground_is_refused():
    with pytest.raises(SliceRefused, match="No sprites"):
        sheet.detect_boxes(indexed_sheet(blank(8, 8)))


def test_two_transparent_indices_are_one_background_class():
    pixels = blank(10, 10, 7)
    pixels[0, :4] = BG
    paint(pixels, Rect(3, 3, 2, 2), 1)
    doc = indexed_sheet(pixels, make_palette(transparent=(5, 7)))
    background = sheet.detect_background(doc)
    # The padding is the transparent index the border uses most.
    assert (background.label, background.fill) == ("transparent", 7)
    assert sheet.detect_boxes(doc) == [Rect(3, 3, 2, 2)]


def test_a_transparent_index_the_border_never_uses_is_not_the_background():
    pixels = blank(10, 10, 3)
    paint(pixels, Rect(3, 3, 2, 2), 1)
    doc = indexed_sheet(pixels)  # index 5 is transparent, the border is 3
    background = sheet.detect_background(doc)
    assert (background.label, background.fill) == ("index 3", 3)
    assert sheet.detect_boxes(doc) == [Rect(3, 3, 2, 2)]


def test_a_palette_with_no_transparent_index_uses_the_border_value():
    pixels = blank(10, 10, 3)
    paint(pixels, Rect(4, 2, 3, 5), 1)
    doc = indexed_sheet(pixels, make_palette(transparent=()))
    assert sheet.detect_background(doc).label == "index 3"
    assert sheet.detect_boxes(doc) == [Rect(4, 2, 3, 5)]


def test_truecolour_alpha_zero_is_transparent_whatever_the_rgb():
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 256, (12, 16, 4), dtype=np.uint8)
    pixels[:, :, 3] = 0
    pixels[0:3, 0:2] = (10, 20, 30, 255)  # a sprite in a corner
    pixels[6:9, 8:11] = (40, 50, 60, 128)  # partial alpha is foreground
    doc = rgba_sheet(pixels)
    background = sheet.detect_background(doc)
    assert (background.label, background.fill) == ("transparent", (0, 0, 0, 0))
    assert sheet.detect_boxes(doc) == [Rect(0, 0, 2, 3), Rect(8, 6, 3, 3)]


def test_an_opaque_truecolour_border_is_the_background():
    pixels = np.zeros((10, 12, 4), dtype=np.uint8)
    pixels[...] = (255, 0, 255, 255)
    pixels[2:5, 3:9] = (0, 0, 0, 0)  # transparent pixels are foreground here
    doc = rgba_sheet(pixels)
    assert sheet.detect_background(doc).label == "#ff00ff"
    assert sheet.detect_boxes(doc) == [Rect(3, 2, 6, 3)]


def test_mixed_corners_are_settled_by_the_border_majority():
    pixels = blank(10, 10, 3)
    pixels[0, 0] = 9
    pixels[9, 9] = 9
    assert sheet.detect_background(indexed_sheet(pixels)).label == "index 3"


def test_a_busy_border_is_refused():
    pixels = np.arange(100, dtype=np.uint8).reshape(10, 10)
    with pytest.raises(SliceRefused, match="No plain background"):
        sheet.detect_boxes(indexed_sheet(pixels, make_palette(count=128)))


def test_detection_refuses_a_multi_layer_sheet():
    doc = irregular_sheet()
    doc.layers.append(Layer(pixels=blank(50, 60), name="Two"))
    with pytest.raises(SliceRefused, match="2 layers"):
        sheet.detect_boxes(doc)


def test_slice_boxes_pads_into_the_largest_width_by_largest_height():
    doc = irregular_sheet()
    boxes = sheet.detect_boxes(doc)
    sliced = sheet.slice_boxes(doc, boxes, name="walk")
    assert sliced.size == Size(10, 30) == sheet.boxes_cell(boxes)
    assert [layer.name for layer in sliced.layers] == [f"walk {n}" for n in range(1, 6)]
    assert sliced.palette is doc.palette
    assert sliced.offsets is None


@pytest.mark.parametrize(
    "align, origin",
    [
        (sheet.Align.BOTTOM, (1, 3)),
        (sheet.Align.CENTRE, (1, 1)),
        (sheet.Align.TOP_LEFT, (0, 0)),
    ],
)
def test_each_alignment_places_the_box_with_odd_padding_right_and_down(align, origin):
    pixels = blank(20, 30)
    paint(pixels, Rect(2, 2, 6, 5), 1)  # sets the cell to 6x5
    small = Rect(20, 3, 3, 2)
    paint(pixels, small, 2)
    pixels[3, 20] = 4  # the small box's top-left pixel
    doc = indexed_sheet(pixels)
    boxes = sheet.detect_boxes(doc)
    sliced = sheet.slice_boxes(doc, boxes, name="s", align=align)
    cell = sliced.layers[1].pixels
    x, y = origin
    assert cell[y, x] == 4
    assert np.array_equal(cell[y : y + 2, x : x + 3], pixels[small.slices()])
    outside = np.ones(cell.shape, dtype=bool)
    outside[y : y + 2, x : x + 3] = False
    assert (cell[outside] == BG).all()


def test_truecolour_cells_carry_the_sheet_layers_opacity_and_blend():
    pixels = np.zeros((10, 10, 4), dtype=np.uint8)
    pixels[2:4, 2:5] = (9, 8, 7, 255)
    doc = rgba_sheet(pixels)
    doc.layers[0].opacity = 0.5
    doc.layers[0].blend_mode = BlendMode.MULTIPLY
    (layer,) = sheet.slice_boxes(doc, sheet.detect_boxes(doc), name="s").layers
    assert (layer.opacity, layer.blend_mode) == (0.5, BlendMode.MULTIPLY)


def _padding(doc: Document):
    boxes = sheet.detect_boxes(doc)
    sliced = sheet.slice_boxes(doc, boxes, name="s")
    # The second box is 1x1 inside a cell sized by the first; (0, 0) is padding.
    return sliced.layers[1].pixels[0, 0]


def test_padding_is_the_detected_background_value():
    pixels = blank(10, 16)
    paint(pixels, Rect(1, 1, 3, 3), 1)
    pixels[8, 12] = 2
    assert _padding(indexed_sheet(pixels)) == BG
    pixels = blank(10, 16, 3)
    paint(pixels, Rect(1, 1, 3, 3), 1)
    pixels[8, 12] = 2
    assert _padding(indexed_sheet(pixels, make_palette(transparent=()))) == 3
    rgba = np.zeros((10, 16, 4), dtype=np.uint8)
    rgba[...] = (255, 0, 255, 255)
    rgba[1:4, 1:4] = (1, 2, 3, 255)
    rgba[8, 12] = (4, 5, 6, 255)
    assert tuple(_padding(rgba_sheet(rgba))) == (255, 0, 255, 255)
    rgba[...] = (90, 80, 70, 0)
    rgba[1:4, 1:4] = (1, 2, 3, 255)
    rgba[8, 12] = (4, 5, 6, 255)
    assert tuple(_padding(rgba_sheet(rgba))) == (0, 0, 0, 0)


def test_slice_boxes_copies_indices_exactly_and_leaves_the_sheet_alone():
    rng = np.random.default_rng(7)
    pixels = blank(30, 30)
    texture = rng.choice([i for i in range(16) if i != BG], (6, 7)).astype(np.uint8)
    pixels[4:10, 5:12] = texture
    pixels[20:26, 15:22] = texture[::-1]
    resolution = Resolution(Fraction(72), Fraction(72), ResolutionUnit.INCH)
    doc = indexed_sheet(pixels, save_bit_depth=4, resolution=resolution)
    before = pixels.copy()
    sliced = sheet.slice_boxes(doc, sheet.detect_boxes(doc), name="s")
    assert np.array_equal(sliced.layers[0].pixels, texture)
    assert np.array_equal(sliced.layers[1].pixels, texture[::-1])
    assert np.array_equal(doc.layers[0].pixels, before)
    for layer in sliced.layers:
        assert not np.shares_memory(layer.pixels, doc.layers[0].pixels)
    assert sliced.save_bit_depth == 4
    assert sliced.resolution == doc.resolution


def test_leaving_boxes_out_keeps_the_numbering():
    doc = irregular_sheet()
    boxes = sheet.detect_boxes(doc)
    sliced = sheet.slice_boxes(doc, boxes, name="s", keep={0, 2, 4})
    assert [layer.name for layer in sliced.layers] == ["s 1", "s 3", "s 5"]
    assert sliced.size == sheet.boxes_cell(boxes, {0, 2, 4}) == Size(6, 20)
    with pytest.raises(SliceRefused, match="left out"):
        sheet.slice_boxes(doc, boxes, name="s", keep=set())
    assert sheet.boxes_cell(boxes, set()) == Size(0, 0)


def test_box_at_prefers_the_smallest_box_then_the_nearest_within_tolerance():
    # An L shape's bbox holds a separate sprite in its empty corner.
    boxes = [Rect(0, 0, 10, 10), Rect(6, 6, 3, 3), Rect(20, 0, 4, 4)]
    assert sheet.box_at(boxes, (7.5, 7.5), 0) == 1
    assert sheet.box_at(boxes, (1, 1), 0) == 0
    assert sheet.box_at(boxes, (12, 5), 3) == 0
    assert sheet.box_at(boxes, (17, 2), 3) == 2
    assert sheet.box_at(boxes, (15, 2), 1) is None
    assert sheet.box_at(boxes, (50, 50), 3) is None


def test_the_run_cap_is_checked_before_runs_are_listed(monkeypatch):
    doc = irregular_sheet()  # 5 sprites, well over 4 runs
    monkeypatch.setattr(sheet, "MAX_DETECT_RUNS", 4)

    def entered(*_args):
        raise AssertionError("the run loop was entered")

    monkeypatch.setattr(sheet, "_band_runs", entered)
    with pytest.raises(SliceRefused, match="too busy"):
        sheet.detect_boxes(doc, 0)


def test_the_box_cap_is_shared_with_the_grid_slicer(monkeypatch):
    monkeypatch.setattr(sheet, "MAX_CELLS", 4)
    with pytest.raises(SliceRefused, match="5 separate parts"):
        sheet.detect_boxes(irregular_sheet())


def test_the_byte_cap_is_checked_before_any_cell_is_allocated(monkeypatch):
    doc = irregular_sheet()
    boxes = sheet.detect_boxes(doc)
    # Five 10x30 indexed cells are 1500 bytes.
    monkeypatch.setattr(sheet, "MAX_SLICE_BYTES", 1500)
    assert sheet.slice_boxes_refusal(doc, boxes) is None
    monkeypatch.setattr(sheet, "MAX_SLICE_BYTES", 1499)
    assert "MiB" in sheet.slice_boxes_refusal(doc, boxes)
    monkeypatch.setattr(np, "empty", None)
    with pytest.raises(SliceRefused, match="MiB"):
        sheet.slice_boxes(doc, boxes, name="s")


def _corpus_sprites(wanted: int):
    """Up to `wanted` trimmed indexed corpus sprites sharing one palette with
    exactly one transparent index, each detecting as one box on its own."""
    from daubed.io import png_codec
    from daubed.io.png_doc import document_from_png

    groups: dict[bytes, list] = {}
    for file in corpus_files():
        img = png_codec.decode(file.data)
        if img.color_type != 3 or img.bit_depth != 8:
            continue
        doc = document_from_png(img)
        if len(doc.palette.transparent_indices) != 1 or len(doc.layers) != 1:
            continue
        bg = doc.palette.transparent_index
        pixels = doc.layers[0].pixels
        ys, xs = np.nonzero(pixels != bg)
        if not len(ys) or ys.max() - ys.min() > 120 or xs.max() - xs.min() > 120:
            continue
        trimmed = pixels[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        alone = np.full((trimmed.shape[0] + 6, trimmed.shape[1] + 6), bg, np.uint8)
        alone[3:-3, 3:-3] = trimmed
        probe = Document(
            size=Size(alone.shape[1], alone.shape[0]),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=alone, name="p")],
            palette=doc.palette,
        )
        if len(sheet.detect_boxes(probe)) != 1:
            continue
        key = bytes(doc.palette.entries.tobytes())
        group = groups.setdefault(key, [doc.palette, []])
        group[1].append(trimmed)
        if len(group[1]) == wanted:
            return group
    return max(groups.values(), key=lambda g: len(g[1]), default=(None, []))


def test_corpus_sprites_at_irregular_offsets_detect_in_placement_order():
    palette, sprites = _corpus_sprites(12)
    assert len(sprites) >= 8, "too few corpus sprites qualified"
    bg = palette.transparent_index
    rng = np.random.default_rng(11)
    placed = []
    rows = [sprites[: len(sprites) // 2], sprites[len(sprites) // 2 :]]
    width = 8 + sum(s.shape[1] + 9 for s in sprites)
    height = 8 + sum(max(s.shape[0] for s in row) + 12 for row in rows)
    pixels = np.full((height, width), bg, np.uint8)
    ground = 4
    for row in rows:
        ground += max(s.shape[0] for s in row) + 2
        x = 4
        for sprite in row:
            h, w = sprite.shape
            bottom = ground - int(rng.integers(0, 3))
            rect = Rect(x, bottom - h, w, h)
            pixels[rect.slices()] = sprite
            placed.append(rect)
            x += w + int(rng.integers(3, 10))
        ground += 8
    doc = indexed_sheet(pixels, palette)
    assert sheet.detect_boxes(doc) == placed
