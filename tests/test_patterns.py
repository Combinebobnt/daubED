"""Absolute-phase rendering, native writes and maze connectivity."""

import math
from collections import deque

import numpy as np
import pytest

from daubed.core.geometry import Point, Rect, Size
from daubed.core.noise import hash32
from daubed.core.palette import Palette
from daubed.core.patterns import checkerboard_mask, grid_mask, maze_mask, stripes_mask
from daubed.core.selection import Selection
from daubed.ops import (
    CheckerboardOperation,
    GridOperation,
    MazeOperation,
    StripesOperation,
    patterns,
)
from tests.ops_fixtures import indexed_doc, rgba_doc


def _marked(*rows):
    return np.array([[c == "#" for c in row] for row in rows])


_GRID = dict(cell_width=5, cell_height=7, line_width=2, offset_x=-1, offset_y=-2, divisions=2)
_CHECKER = dict(cell_width=3, cell_height=2)
_STRIPES = dict(angle=135, width_a=1, width_b=2)
_MAZE = dict(cell_size=4, wall_width=1, seed=1, tileable=False)


def test_grid_negative_offset_and_nondivisible_subdivisions():
    part, full = "##..###.", "########"
    expected = _marked(part, full, part, part, part, full, full, part)
    np.testing.assert_array_equal(grid_mask(Rect(0, 0, 8, 8), 1, **_GRID), expected)


def test_grid_caps_major_width_and_minor_count_to_the_cell():
    rect = Rect(1, 2, 9, 7)
    assert grid_mask(rect, 2, **{**_GRID, "line_width": 15}).all()
    assert grid_mask(rect, 2, **{**_GRID, "divisions": 16}).all()


def test_checkerboard_rectangular_and_partial_cells():
    expected = _marked("###...##", "###...##", "...###..", "...###..", "###...##")
    np.testing.assert_array_equal(checkerboard_mask(Rect(0, 0, 8, 5), 1, **_CHECKER), expected)


@pytest.mark.parametrize("angle, rows", [
    (0, ("########", "........", "........", "########", "........", "........")),
    (90, ("#..#..#.",) * 6),
    (135, ("##...#..", ".##...#.", "..##...#", "#..##...", "##..##..", ".##..##.")),
])
def test_stripes_unequal_bands_at_cardinal_and_signed_oblique_angles(angle, rows):
    actual = stripes_mask(Rect(0, 0, 8, 6), 1, **{**_STRIPES, "angle": angle})
    np.testing.assert_array_equal(actual, _marked(*rows))


def test_stripes_quantise_the_coefficient_before_testing_half_open_boundaries():
    # At 30 degrees, Q24 sine is exactly 1/2. A float sine falls just below
    # that, putting x=2 on the wrong side of the Width A boundary.
    actual = stripes_mask(Rect(0, 0, 7, 1), 1, angle=30, width_a=1, width_b=2)
    np.testing.assert_array_equal(actual, _marked("##....#"))


def test_maze_golden_rasters_for_two_seeds_and_uneven_cells():
    rect = Rect(0, 0, 14, 10)
    closed, across = "##############", "#............#"
    for seed, middle, bottom in (
        (1, "#...##########", across),
        (3, "#...#####....#", "#.......#....#"),
    ):
        pixels = maze_mask(rect, 1, size=rect.size, **{**_MAZE, "seed": seed})
        np.testing.assert_array_equal(
            pixels, _marked(closed, *[across] * 3, middle, *[bottom] * 4, closed)
        )


def _cuts(size, pitch):
    count = max(1, size // pitch)
    return [i * size // count for i in range(count + 1)]


def _scalar_pattern(name, size, x, y, **values):
    if name == "grid":
        for pos, size_key, offset_key in (
            (x, "cell_width", "offset_x"),
            (y, "cell_height", "offset_y"),
        ):
            dim = values[size_key]
            phase = (pos - values[offset_key]) % dim
            divisions = min(dim, values["divisions"])
            if phase < values["line_width"] or phase in [
                k * dim // divisions for k in range(1, divisions)
            ]:
                return True
        return False
    if name == "checkerboard":
        return (x // values["cell_width"] + y // values["cell_height"]) % 2 == 0
    if name == "stripes":
        q = 2**24
        angle = math.radians(values["angle"])
        distance = x * round(math.sin(angle) * q) + y * round(math.cos(angle) * q)
        return (
            divmod(distance, q * (values["width_a"] + values["width_b"]))[1] < values["width_a"] * q
        )

    wall, seed, wrap = values["wall_width"], values["seed"], values["tileable"]
    width, height = size.w - (0 if wrap else wall), size.h - (0 if wrap else wall)
    if min(width, height) <= wall or x >= width or y >= height:
        return True
    pitch = max(values["cell_size"], wall + 1)
    xs, ys = _cuts(width, pitch), _cuts(height, pitch)
    col = next(i for i in range(len(xs) - 1) if xs[i] <= x < xs[i+1])
    row = next(i for i in range(len(ys) - 1) if ys[i] <= y < ys[i+1])
    on_left, on_top = x < xs[col] + wall, y < ys[row] + wall
    if on_left and on_top:
        return True
    if not (on_left or on_top):
        return False
    if on_left and col == 0:
        return not (wrap and row == hash32(0, 0, seed, 0x600) % (len(ys) - 1))
    if on_top and row == 0:
        return not (wrap and col == hash32(0, 0, seed, 0x700) % (len(xs) - 1))
    if row == 0:
        return on_top
    if col == 0:
        return on_left
    return on_left == bool(hash32(col, row, seed, 0x500) & 1)


_CASES = [
    (GridOperation, grid_mask, _GRID, "line"),
    (CheckerboardOperation, checkerboard_mask, _CHECKER, "a"),
    (StripesOperation, stripes_mask, {**_STRIPES, "angle": 137}, "a"),
    (MazeOperation, maze_mask, {**_MAZE, "wall_width": 2}, "wall"),
    (MazeOperation, maze_mask, {**_MAZE, "tileable": True}, "wall"),
]


@pytest.mark.parametrize("operation,mask,values,_endpoint", _CASES)
def test_stepped_masks_match_scalar_at_uneven_window(operation, mask, values, _endpoint):
    rect, size, step = Rect(7, 4, 17, 13), Size(27, 19), 3
    expected = tuple(
        tuple(
            _scalar_pattern(operation.name, size, x, y, **values)
            for x in range(rect.x, rect.right, step)
        )
        for y in range(rect.y, rect.bottom, step)
    )
    kwargs = {"size": size} if operation is MazeOperation else {}
    np.testing.assert_array_equal(mask(rect, step, **values, **kwargs), expected)


def _assert_one_passage_component(walls):
    height, width = walls.shape
    first = tuple(np.argwhere(~walls)[0])
    visited = {first}
    remaining = deque([first])
    while remaining:
        y, x = remaining.popleft()
        for pos in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            ny, nx = pos
            if 0 <= ny < height and 0 <= nx < width and not walls[pos] and pos not in visited:
                visited.add(pos)
                remaining.append(pos)
    assert len(visited) == np.count_nonzero(~walls)


def test_finite_maze_has_one_tree_and_closed_outer_walls():
    rect = Rect(0, 0, 61, 47)
    walls = maze_mask(rect, 1, size=rect.size, cell_size=12, wall_width=2, seed=1, tileable=False)
    assert walls[:2].all() and walls[-2:].all() and walls[:, :2].all() and walls[:, -2:].all()
    xs, ys = _cuts(59, 12), _cuts(45, 12)
    left = ~walls[np.ix_(np.array(ys[:-1]) + 2, xs[1:-1])]
    top = ~walls[np.ix_(ys[1:-1], np.array(xs[:-1]) + 2)]
    assert left.sum() + top.sum() == (len(xs) - 1) * (len(ys) - 1) - 1
    _assert_one_passage_component(walls)


def test_maze_opens_exactly_the_two_predicted_tracks_across_three_by_three_tiles():
    """Removing just the left seam still leaves a finite tree, but fails here."""
    rect = Rect(0, 0, 61, 47)
    walls = maze_mask(rect, 1, size=rect.size, cell_size=12, wall_width=2, seed=1, tileable=True)
    tiled = np.tile(walls, (3, 3))
    for i in (1, 2):
        across_x = np.flatnonzero(~tiled[:, i*61 - 1] & ~tiled[:, i*61])
        across_y = np.flatnonzero(~tiled[i*47 - 1, :] & ~tiled[i*47, :])
        assert across_x.tolist() == [copy*47 + y for copy in range(3) for y in range(33, 47)]
        assert across_y.tolist() == [copy*61 + x for copy in range(3) for x in range(14, 24)]
    _assert_one_passage_component(tiled)


def test_single_cell_axis_and_too_small_to_open_a_passage():
    rect = Rect(0, 0, 3, 16)
    options = {**_MAZE, "wall_width": 2}
    assert maze_mask(rect, 1, size=rect.size, **options).all()
    wrapped = maze_mask(rect, 1, size=rect.size, **{**options, "tileable": True})
    assert (~wrapped[:, :1]).any() and (~wrapped[:1, :]).any()
    _assert_one_passage_component(np.tile(wrapped, (3, 3)))


@pytest.mark.parametrize("tile", [5, 13])
@pytest.mark.parametrize("operation,_mask,values,_endpoint", _CASES)
def test_off_origin_preview_matches_commit_at_three_steps(
    monkeypatch, tile, operation, _mask, values, _endpoint
):
    """Resetting the coordinates at a tile origin breaks these comparisons."""
    doc = rgba_doc(w=29, h=24)
    effect = operation()
    rect = Rect(3, 5, 23, 16)
    monkeypatch.setattr(patterns, "_TILE", tile)
    render = effect.preview_window(values, doc)
    previews = [render(rect, step) for step in (1, 2, 3)]
    # Use one large render tile for the reference, not the preview's partition.
    monkeypatch.setattr(patterns, "_TILE", 256)
    assert effect.apply(doc, values)
    for step, preview in enumerate(previews, 1):
        np.testing.assert_array_equal(
            preview, doc.active_layer.pixels[rect.slices()][::step, ::step]
        )


@pytest.mark.parametrize("operation,_mask,values,_endpoint", _CASES)
@pytest.mark.parametrize("builder", [indexed_doc, rgba_doc])
def test_selection_with_a_hole_clips_but_does_not_reanchor(
    operation, _mask, values, _endpoint, builder
):
    selected, whole = [builder(w=29, h=24) for _ in range(2)]
    rect, view = Rect(6, 3, 20, 18), Rect(1, 2, 24, 20)
    mask = np.ones((rect.h, rect.w), dtype=bool)
    mask[4:10, 7:13] = False
    selected.selection = Selection.from_mask(rect, mask)
    expected = selected.active_layer.pixels.copy()
    effect = operation()
    preview = effect.preview_window(values, selected)(view, 3)
    assert effect.apply(whole, values)
    expected[rect.slices()][mask] = whole.active_layer.pixels[rect.slices()][mask]
    assert effect.apply(selected, values)
    np.testing.assert_array_equal(selected.active_layer.pixels, expected)
    np.testing.assert_array_equal(preview, expected[view.slices()][::3, ::3])


@pytest.mark.parametrize("operation,_mask,values,endpoint", _CASES)
def test_feather_blends_exactly_once_and_leaves_zero_coverage_alone(
    operation, _mask, values, endpoint
):
    doc, full = [rgba_doc(w=15, h=11) for _ in range(2)]
    for item in (doc, full):
        item.active_layer.pixels[...] = (20, 40, 60, 255)
    values = {**values, f"colour_{endpoint}": (220, 180, 100, 255)}
    coverage = np.full((11, 15), 128, dtype=np.uint8)
    coverage[2, :] = 0
    coverage[-2:, :] = 255
    doc.selection = Selection.from_coverage(doc.rect, coverage)
    effect = operation()
    assert effect.apply(full, values)
    before = doc.active_layer.pixels.astype(np.int32)
    expected = (before * (255 - coverage[:, :, None]) + full.active_layer.pixels.astype(np.int32)
                * coverage[:, :, None] + 127) // 255
    assert np.any((expected != before) & (coverage == 128)[:, :, None])
    rendered = effect.preview_window(values, doc)(Rect(1, 2, 12, 8), 2)
    assert effect.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    np.testing.assert_array_equal(rendered, expected[2:10:2, 1:13:2])


def test_duplicate_colour_indices_remain_distinct_through_preview_commit_and_undo():
    palette = Palette(
        np.array([(30, 40, 50, 255), (30, 40, 50, 255), (8, 0, 9, 0)], dtype=np.uint8)
    )
    doc = indexed_doc(palette, w=5, h=3)
    doc.save_bit_depth = 2
    doc.offsets = Point(-7, 11)
    doc.active_layer.pixels[:] = 2
    before = doc.active_layer.pixels.copy()
    palette_before = palette.entries.copy()
    effect = CheckerboardOperation()
    values = {"cell_width": 2, "cell_height": 2, "index_a": 0, "index_b": 1}
    expected = np.array([[0, 0, 1, 1, 0], [0, 0, 1, 1, 0], [1, 1, 0, 0, 1]], dtype=np.uint8)
    np.testing.assert_array_equal(effect.preview_window(values, doc)(doc.rect), expected)
    assert effect.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.palette is palette and doc.offsets == Point(-7, 11) and doc.save_bit_depth == 2
    np.testing.assert_array_equal(palette.entries, palette_before)


def test_overflowing_index_clamps_to_the_transparent_last_entry():
    palette = Palette(np.array([(1, 2, 3, 255), (4, 5, 6, 0)], dtype=np.uint8))
    doc = indexed_doc(palette, w=4, h=3)
    doc.active_layer.pixels[:] = 0
    values = {"index_line": 200, "cell_width": 2, "cell_height": 2}
    assert GridOperation().apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, _marked("####", "#.#.", "####"))
    assert values["index_line"] == 200


def test_a_single_entry_palette_leaves_no_undo_when_every_pixel_is_already_that_index():
    palette = Palette(np.array([(1, 2, 3, 255)], dtype=np.uint8))
    doc = indexed_doc(palette, w=19, h=18)
    assert not MazeOperation().apply(doc, {"index_wall": 255, "index_passage": 2})
    assert not doc.history.can_undo


def test_transparent_grid_replaces_lines_and_keeps_unpainted_hidden_rgb():
    doc = rgba_doc(w=4, h=4)
    doc.active_layer.pixels[1, 1] = (12, 34, 56, 0)
    doc.active_layer.pixels[0, 1] = (11, 22, 33, 255)
    expected = doc.active_layer.pixels.copy()
    transparent = (66, 77, 88, 0)
    expected[0, :] = expected[:, 0] = transparent
    assert GridOperation().apply(doc, {"colour_line": transparent})
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
