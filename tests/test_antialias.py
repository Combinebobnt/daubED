"""Anti-alias: the Scale3x-plus-box-average effect end to end.

The separating property from an ordinary blur is the one asserted hardest
here: flat areas, isolated pixels and horizontal and vertical one-pixel lines
come back byte-identical and record no history at all.

Verified by reverting the implementation and watching each control turn red,
not by reading it.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.colour_match import tolerance_to_limit
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.scale3x import scale3x_selectors
from daubed.core.selection import Selection
from daubed.ops.antialias import (
    OUTLINE_ON_INDEXED_REASON,
    AntialiasOperation,
    antialias_kernel,
)
from daubed.ops.blur import premultiply, unpremultiply
from daubed.ops.kernel import EdgeBehaviour, tiled, unplaced
from tests.ops_fixtures import indexed_doc, rgba_doc


def _doc_from(pixels: np.ndarray) -> Document:
    height, width = pixels.shape[:2]
    return Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels.copy(), name="L0")],
    )


def _opaque(rows: list[str]) -> np.ndarray:
    """An opaque RGBA picture from '.' (black) and '#' (white)."""
    lookup = {".": 0, "#": 255}
    data = np.array([[lookup[ch] for ch in row] for row in rows], dtype=np.uint8)
    pixels = np.zeros((*data.shape, 4), dtype=np.uint8)
    pixels[:, :, 0] = data
    pixels[:, :, 1] = data
    pixels[:, :, 2] = data
    pixels[:, :, 3] = 255
    return pixels


STAIRCASE = [
    "....####",
    "....####",
    "..######",
    "..######",
    "########",
    "########",
    "########",
    "########",
]


# ----------------------------------------------------------------------
# Control 5: the shapes that must not move, end to end.
#
# This is the control that separates the effect from a blur: replacing the
# kernel with a Gaussian reddens every one of these.
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,rows",
    [
        ("flat interior", ["....", "....", "....", "...."]),
        ("isolated pixel", [".....", ".....", "..#..", ".....", "....."]),
        ("1px horizontal line", [".....", ".....", "#####", ".....", "....."]),
        ("1px vertical line", ["..#..", "..#..", "..#..", "..#..", "..#.."]),
    ],
)
def test_a_shape_with_no_stair_step_is_byte_identical_and_records_nothing(name, rows):
    """Revert: replace the kernel with a Gaussian blur."""
    pixels = _opaque(rows)
    doc = _doc_from(pixels)

    assert AntialiasOperation().apply(doc, {"strength": 100}) is False, name

    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)
    assert doc.history.undo_items() == ()


def test_a_staircase_does_change():
    """The guard that the control above can fail at all: if nothing ever
    changed, "byte-identical" would be trivially true everywhere."""
    doc = _doc_from(_opaque(STAIRCASE))

    assert AntialiasOperation().apply(doc, {"strength": 100}) is True


# ----------------------------------------------------------------------
# Control 6: the exact averaged byte at a staircase corner
# ----------------------------------------------------------------------


def test_a_staircase_corner_is_the_mean_of_the_nine_selectors():
    """Derived from the nine selectors rather than from the implementation's
    own output. Reverts: the identity (every selector `E`), and separately,
    summing the nine without dividing."""
    pixels = _opaque(STAIRCASE)
    doc = _doc_from(pixels)
    AntialiasOperation().apply(doc, {"strength": 100})

    source = premultiply(pixels)
    selectors = scale3x_selectors(source)
    total = np.zeros(pixels.shape, dtype=np.float64)
    for selector in selectors:
        total += selector
    expected_premultiplied = np.clip(np.floor(total / 9.0 + 0.5), 0, 255)

    # Fully opaque, so premultiplied and straight agree and the round trip is
    # exact: the expected value can be read straight off.
    np.testing.assert_array_equal(
        doc.layers[0].pixels[:, :, 0], expected_premultiplied[:, :, 0].astype(np.uint8)
    )

    # And the corner genuinely gained an in-between value, rather than the
    # assertion above holding because nothing moved.
    interior = doc.layers[0].pixels[1:-1, 1:-1, 0]
    assert ((interior != 0) & (interior != 255)).any()


# ----------------------------------------------------------------------
# Controls 7 and 8: premultiplied averaging and premultiplied comparison
# ----------------------------------------------------------------------


def test_colour_under_alpha_zero_does_not_tint_a_visible_neighbour():
    """Revert: drop the premultiply/unpremultiply pair."""
    pixels = np.zeros((6, 6, 4), dtype=np.uint8)
    pixels[:, :, 1] = 255  # green everywhere, but transparent
    pixels[2:4, 2:4] = (255, 0, 0, 255)  # an opaque red block
    doc = _doc_from(pixels)

    AntialiasOperation().apply(doc, {"strength": 100})
    after = doc.layers[0].pixels

    visible = after[:, :, 3] > 0
    assert after[:, :, 1][visible].max() == 0, "green leaked into a visible pixel"


def test_two_documents_differing_only_under_alpha_zero_give_identical_output():
    """Revert: compare straight RGBA instead of premultiplied, and the
    invisible variation reads as a field of edges to soften."""
    base = _opaque(STAIRCASE)
    base[:, :, 3] = 255
    base[0, :, 3] = 0

    first = base.copy()
    first[0, :, :3] = (11, 22, 33)
    second = base.copy()
    second[0, :, :3] = (200, 100, 50)

    doc_a, doc_b = _doc_from(first), _doc_from(second)
    AntialiasOperation().apply(doc_a, {"strength": 100})
    AntialiasOperation().apply(doc_b, {"strength": 100})

    np.testing.assert_array_equal(doc_a.layers[0].pixels, doc_b.layers[0].pixels)


# ----------------------------------------------------------------------
# Control 9: Strength
# ----------------------------------------------------------------------


def test_strength_zero_returns_false_and_records_nothing():
    """Revert: ignore `strength`."""
    pixels = _opaque(STAIRCASE)
    doc = _doc_from(pixels)

    assert AntialiasOperation().apply(doc, {"strength": 0}) is False

    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)
    assert doc.history.undo_items() == ()


def test_strength_one_hundred_is_the_unblended_average():
    """100 % is bit-identical to the average rather than merely close.

    Note this does *not* discriminate single from double rounding: at
    strength 100 the blend is the identity, so rounding the average first
    changes nothing. The control for that is the next test, which needs an
    intermediate strength and more than two levels to bite.
    """
    pixels = _opaque(STAIRCASE)
    doc = _doc_from(pixels)
    AntialiasOperation().apply(doc, {"strength": 100})

    source = premultiply(pixels)
    total = np.zeros(pixels.shape, dtype=np.float64)
    for selector in scale3x_selectors(source):
        total += selector
    unblended = np.clip(np.floor(total / 9.0 + 0.5), 0, 255).astype(np.uint8)

    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, 0], unblended[:, :, 0])


def test_there_is_exactly_one_rounding_step_in_the_pipeline():
    """Revert: round the average before blending toward the original.

    Finding a case that distinguishes the two took a search: on a two-colour
    staircase the double rounding is inert at **every** strength from 1 to
    99, because the averages all land on multiples of 255/9 and the extra
    rounding never crosses a .5 boundary. It takes more than two levels and
    an intermediate strength. This fixture and strength were found by
    exhaustive search and differ at twelve values, so the test states what it
    is pinning rather than hoping a generic fixture happens to catch it.
    """
    rng = np.random.default_rng(0)
    levels = np.array([0, 85, 170, 255], dtype=np.uint8)[rng.integers(0, 4, size=(12, 12))]
    pixels = np.zeros((12, 12, 4), dtype=np.uint8)
    for channel in range(3):
        pixels[:, :, channel] = levels
    pixels[:, :, 3] = 255

    strength = 15
    got = antialias_kernel(strength)(pixels)

    source = premultiply(pixels).astype(np.float64)
    total = np.zeros(pixels.shape, dtype=np.float64)
    for selector in scale3x_selectors(premultiply(pixels)):
        total += selector
    average = total / 9.0
    factor = strength / 100.0

    single = np.clip(np.floor(source + (average - source) * factor + 0.5), 0, 255)
    double = np.clip(
        np.floor(source + (np.floor(average + 0.5) - source) * factor + 0.5), 0, 255
    )
    assert (single != double).any(), "this fixture no longer discriminates"

    np.testing.assert_array_equal(got[:, :, 0], single[:, :, 0].astype(np.uint8))


def test_strength_fifty_lands_strictly_between():
    """Revert: ignore `strength`, and 50 equals 100."""
    pixels = _opaque(STAIRCASE)
    original = _doc_from(pixels)
    half = _doc_from(pixels)
    full = _doc_from(pixels)
    AntialiasOperation().apply(half, {"strength": 50})
    AntialiasOperation().apply(full, {"strength": 100})

    start = original.layers[0].pixels[:, :, 0].astype(np.int64)
    middle = half.layers[0].pixels[:, :, 0].astype(np.int64)
    end = full.layers[0].pixels[:, :, 0].astype(np.int64)

    assert not np.array_equal(middle, start)
    assert not np.array_equal(middle, end)
    moved = start != end
    assert (np.abs(middle - start)[moved] <= np.abs(end - start)[moved]).all()


# ----------------------------------------------------------------------
# Tolerance
# ----------------------------------------------------------------------


def _noisy_staircase() -> tuple[np.ndarray, np.ndarray]:
    """`(pixels, labels)`: `STAIRCASE` as colours 40 and 200, with the same
    offset `(x + 3y) mod 9` added to every channel.

    That offset differs between any two pixels Scale3x ever compares (two
    apart in a row or a column, or diagonal neighbours), so no two of them
    are exactly equal and no rule fires at Tolerance 0. The largest
    difference between two pixels of one colour is 8.
    """
    labels = np.array([[ch == "#" for ch in row] for row in STAIRCASE])
    ys, xs = np.mgrid[0 : labels.shape[0], 0 : labels.shape[1]]
    noise = (xs + 3 * ys) % 9
    value = np.where(labels, 200, 40) + noise
    pixels = np.zeros((*labels.shape, 4), dtype=np.uint8)
    for channel in range(3):
        pixels[:, :, channel] = value
    pixels[:, :, 3] = 255
    return pixels, labels


def _flat_neighbourhood(labels: np.ndarray) -> np.ndarray:
    """Where every pixel of the clamped 3x3 around a pixel has its label."""
    padded = np.pad(labels, 1, mode="edge")
    height, width = labels.shape
    flat = np.ones(labels.shape, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            flat &= padded[dy : dy + height, dx : dx + width] == labels
    return flat


def test_tolerance_lets_a_noisy_staircase_soften_and_leaves_its_flats_alone():
    """Revert: ignore the limit.

    At 0 nothing is exactly equal, so nothing moves. At the smallest
    percentage whose limit reaches the noise's largest difference (8), the
    two noisy colours read as flat and the staircase between them softens,
    while every pixel with only one colour around it stays exactly as it was.
    """
    pixels, labels = _noisy_staircase()
    percent = next(p for p in range(101) if tolerance_to_limit(p) >= 8)
    assert tolerance_to_limit(percent) == 8 and percent == 3

    exact = _doc_from(pixels)
    assert AntialiasOperation().apply(exact, {"strength": 100, "tolerance": 0}) is False

    loose = _doc_from(pixels)
    assert AntialiasOperation().apply(loose, {"strength": 100, "tolerance": percent}) is True
    after = loose.layers[0].pixels
    flat = _flat_neighbourhood(labels)
    np.testing.assert_array_equal(after[flat], pixels[flat])
    assert not np.array_equal(after[~flat], pixels[~flat])


# ----------------------------------------------------------------------
# Edges: outline only and inside only
# ----------------------------------------------------------------------

#: A red sprite on transparency with a stair-stepped outline, holding a blue
#: block whose own upper-left edge is a staircase, two pixels clear of the
#: outline so no 3x3 meets both.
SPRITE = [
    "..............",
    "..............",
    "......rrrrrr..",
    "......rrrrrr..",
    "....rrrrrrrr..",
    "....rrrrrrrr..",
    "..rrrrrrbbrr..",
    "..rrrrrrbbrr..",
    "..rrrrbbbbrr..",
    "..rrrrbbbbrr..",
    "..rrrrrrrrrr..",
    "..rrrrrrrrrr..",
    "..............",
    "..............",
]


def _sprite() -> np.ndarray:
    colours = {".": (0, 0, 0, 0), "r": (255, 0, 0, 255), "b": (0, 0, 255, 255)}
    return np.array([[colours[ch] for ch in row] for row in SPRITE], dtype=np.uint8)


def _uniform_alpha_3x3(pixels: np.ndarray) -> np.ndarray:
    """Where the clamped 3x3 around a pixel holds one alpha."""
    alpha = pixels[:, :, 3]
    padded = np.pad(alpha, 1, mode="edge")
    height, width = alpha.shape
    uniform = np.ones(alpha.shape, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            uniform &= padded[dy : dy + height, dx : dx + width] == alpha
    return uniform


def test_outline_only_softens_the_silhouette_and_leaves_an_interior_colour_edge():
    """Revert: compare all four channels (no alpha-only key).

    Inside the sprite every pixel is opaque, so the blue staircase is no edge
    at all to an alpha-only test. The outline gains in-between alpha, and the
    colour under it is still the sprite's red, premultiplied averaging having
    kept the transparent pixels' colour out.
    """
    pixels = _sprite()
    doc = _doc_from(pixels)

    assert AntialiasOperation().apply(doc, {"edges": "outline"}) is True
    after = doc.layers[0].pixels

    interior = _uniform_alpha_3x3(pixels) & (pixels[:, :, 3] == 255)
    np.testing.assert_array_equal(after[interior], pixels[interior])
    partial = (after[:, :, 3] > 0) & (after[:, :, 3] < 255)
    assert partial.any(), "the outline did not soften"
    assert (after[partial][:, :3] == (255, 0, 0)).all(), "a halo crept into the outline"


def test_all_edges_softens_the_interior_colour_edge_the_outline_scope_skips():
    """The guard for the control above: the blue staircase is a real edge
    when every channel is compared."""
    pixels = _sprite()
    doc = _doc_from(pixels)
    AntialiasOperation().apply(doc, {"edges": "all"})
    after = doc.layers[0].pixels

    interior = _uniform_alpha_3x3(pixels) & (pixels[:, :, 3] == 255)
    assert not np.array_equal(after[interior], pixels[interior])


def test_inside_only_keeps_the_silhouette_band_and_softens_the_interior():
    """Revert: drop the uniform-alpha mask.

    The band is every pixel whose 3x3 holds more than one alpha; each comes
    back byte-identical, alpha included, while the blue staircase inside
    still softens.
    """
    pixels = _sprite()
    doc = _doc_from(pixels)

    assert AntialiasOperation().apply(doc, {"edges": "inside"}) is True
    after = doc.layers[0].pixels

    band = ~_uniform_alpha_3x3(pixels)
    np.testing.assert_array_equal(after[band], pixels[band])
    assert not np.array_equal(after[~band], pixels[~band])


# ----------------------------------------------------------------------
# Wrap around edges
# ----------------------------------------------------------------------

#: The top edge of the shape steps from row 2 (columns 6 and 7) up to row 1
#: (column 0 onwards), so on a tiling image that step crosses the seam
#: between the last column and the first.
SEAM_STAIRCASE = [
    "........",
    "######..",
    "########",
    "########",
    "########",
    "########",
    "########",
    "########",
]


def test_wrap_smooths_a_staircase_across_the_left_and_right_edges():
    """Revert: pass `CLAMP` whatever Wrap says.

    Column 0 softens only when its left neighbour is read from column 7, and
    the wrapped result is exactly the centre of the same picture tiled three
    by three and run with clamping, where every pixel has real neighbours.
    """
    pixels = _opaque(SEAM_STAIRCASE)
    height, width = pixels.shape[:2]

    wrapped = _doc_from(pixels)
    assert AntialiasOperation().apply(wrapped, {"wrap": True}) is True
    clamped = _doc_from(pixels)
    AntialiasOperation().apply(clamped, {"wrap": False})
    tiles = _doc_from(np.tile(pixels, (3, 3, 1)))
    AntialiasOperation().apply(tiles, {"wrap": False})

    after = wrapped.layers[0].pixels
    assert not np.array_equal(after[:, 0], pixels[:, 0]), "column 0 did not soften"
    assert not np.array_equal(after[:, 0], clamped.layers[0].pixels[:, 0])
    centre = tiles.layers[0].pixels[height : 2 * height, width : 2 * width]
    np.testing.assert_array_equal(after, centre)


# ----------------------------------------------------------------------
# Along edges
# ----------------------------------------------------------------------


def _canvas(size: int, points) -> list[str]:
    """`size` square rows of '.', with '#' at each `(x, y)` in `points`."""
    marked = set(points)
    return ["".join("#" if (x, y) in marked else "." for x in range(size)) for y in range(size)]


#: Lines a pixel wide, with both ends well inside the canvas so a clamped
#: read never extends one past its end.
ALONG_EDGES_STILL_SHAPES = [
    ("flat interior", _canvas(13, [])),
    ("isolated pixel", _canvas(13, [(6, 6)])),
    ("1px horizontal line across", _canvas(13, [(x, 6) for x in range(13)])),
    ("1px vertical line across", _canvas(13, [(6, y) for y in range(13)])),
    ("1px horizontal segment", _canvas(13, [(x, 6) for x in range(4, 9)])),
    ("1px vertical segment", _canvas(13, [(6, y) for y in range(4, 9)])),
    ("45-degree segment", _canvas(15, [(i, i) for i in range(5, 10)])),
    ("135-degree segment", _canvas(15, [(14 - i, i) for i in range(5, 10)])),
]


@pytest.mark.parametrize("reach", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "name,rows", ALONG_EDGES_STILL_SHAPES, ids=[case[0] for case in ALONG_EDGES_STILL_SHAPES]
)
def test_along_edges_leaves_a_shape_with_no_stair_step_alone(name, rows, reach):
    """Reverts: remove the thin-feature guard (a segment's ends move), and
    separately, a plain 3x3 box in place of the average along the tangent.

    A 45-degree line is here too, unlike under Stair-steps: the pixels beside
    it have their tangent parallel to it, so they average only their own
    colour.
    """
    pixels = _opaque(rows)
    doc = _doc_from(pixels)

    values = {"method": "along_edges", "reach": reach}
    assert AntialiasOperation().apply(doc, values) is False, name

    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)
    assert doc.history.undo_items() == ()


def _four_to_one_staircase() -> np.ndarray:
    """White where `x < 4 * y`, on 20 columns: each row's edge steps four
    pixels right of the one above."""
    rows = ["".join("#" if x < 4 * y else "." for x in range(20)) for y in range(6)]
    return _opaque(rows)


def test_stair_steps_leaves_the_runs_of_a_four_to_one_staircase_alone():
    """The case Along edges exists for: away from each step's two corner
    pixels, every pixel's left and right neighbours match, so Scale3x never
    fires there."""
    pixels = _four_to_one_staircase()
    doc = _doc_from(pixels)
    AntialiasOperation().apply(doc, {"method": "scale3x"})
    after = doc.layers[0].pixels[:, :, 0]

    for y in (2, 3, 4):
        step = 4 * y
        for x in (step - 2, step + 1):
            assert after[y, x] == pixels[y, x, 0], (x, y)


@pytest.mark.parametrize("reach", [2, 3, 4])
def test_along_edges_ramps_each_step_of_a_four_to_one_staircase(reach):
    """Revert: the tangent along the gradient instead of across it.

    Two pixels either side of each step land strictly between black and
    white, and the row falls monotonically from white to black across it.
    At reach 2 the ramp is exactly those four pixels: the next pixel out on
    either side averages only its own colour along the row.
    """
    pixels = _four_to_one_staircase()
    doc = _doc_from(pixels)
    assert AntialiasOperation().apply(doc, {"method": "along_edges", "reach": reach}) is True
    after = doc.layers[0].pixels[:, :, 0].astype(int)

    for y in (2, 3, 4):
        step = 4 * y
        ramp = after[y, step - 2 : step + 2]
        assert ((ramp > 0) & (ramp < 255)).all(), (y, ramp)
        row = after[y, step - 4 : min(step + 4, 20)]
        assert (np.diff(row) <= 0).all(), (y, row)
        if reach == 2:
            assert after[y, step - 3] == 255 and after[y, step + 2] == 0, y


def _sobel_bound(pixels: np.ndarray) -> int:
    """The largest Sobel `|gx| + |gy|` over any channel of `pixels`'
    premultiplied RGBA, clamped, divided by 4 and rounded up: the edge
    strength the noise reaches."""
    source = premultiply(pixels).astype(int)
    padded = np.pad(source, ((1, 1), (1, 1), (0, 0)), mode="edge")
    height, width = pixels.shape[:2]

    def at(dx, dy):
        return padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]

    gx = at(1, -1) + 2 * at(1, 0) + at(1, 1) - at(-1, -1) - 2 * at(-1, 0) - at(-1, 1)
    gy = at(-1, 1) + 2 * at(0, 1) + at(1, 1) - at(-1, -1) - 2 * at(0, -1) - at(1, -1)
    return int(np.ceil((np.abs(gx) + np.abs(gy)).max() / 4))


def test_tolerance_gates_along_edges_on_noise():
    """Revert: ignore the limit in the edge-strength test.

    A grey field with every channel noised by up to 3 either way. Its edge
    strength reaches the bound measured here (at most 9 for noise of
    amplitude 3); at the smallest percentage whose limit reaches it nothing
    moves, and at 0 the noise reads as edges and smooths.
    """
    rng = np.random.default_rng(5)
    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    pixels[:, :, :3] = 128 + rng.integers(-3, 4, size=(16, 16, 3))
    pixels[:, :, 3] = 255
    bound = _sobel_bound(pixels)
    assert 0 < bound <= 9
    percent = next(p for p in range(101) if tolerance_to_limit(p) >= bound)

    values = {"method": "along_edges", "reach": 2}
    quiet = _doc_from(pixels)
    assert AntialiasOperation().apply(quiet, {**values, "tolerance": percent}) is False
    np.testing.assert_array_equal(quiet.layers[0].pixels, pixels)

    noisy = _doc_from(pixels)
    assert AntialiasOperation().apply(noisy, {**values, "tolerance": 0}) is True


@pytest.mark.parametrize("reach", [1, 4])
def test_the_operations_radius_is_the_reach_under_along_edges(reach):
    """Revert: a fixed radius of 1 in `_kernel`."""
    built = AntialiasOperation()._kernel({"method": "along_edges", "reach": reach}, rgba_doc())
    assert built[1] == reach


def test_a_tiled_along_edges_run_matches_a_whole_image_run(monkeypatch):
    """Revert: a fixed radius of 1 in `_kernel`.

    With tiles of 8 and a reach of 4, a halo of 1 would leave every tile
    edge reading clamped copies of itself. Built through the operation, not
    through `tiled` by hand: a test that names its own radius cannot see the
    one the operation passes.
    """
    from daubed.ops import antialias

    rng = np.random.default_rng(13)
    levels = np.array([0, 90, 180, 255], dtype=np.uint8)
    pixels = np.zeros((30, 30, 4), dtype=np.uint8)
    pixels[:, :, :3] = levels[rng.integers(0, 4, size=(30, 30))][:, :, None]
    pixels[:, :, 3] = 255
    values = {"method": "along_edges", "reach": 4}

    whole = antialias_kernel(100, method="along_edges", reach=4)(pixels)
    monkeypatch.setattr(antialias, "TILE", 8)
    doc = _doc_from(pixels)
    assert AntialiasOperation().apply(doc, values) is True

    np.testing.assert_array_equal(doc.layers[0].pixels, whole)


def test_along_edges_colour_under_alpha_zero_does_not_tint_a_visible_neighbour():
    """Revert: average straight RGBA instead of premultiplied."""
    pixels = np.zeros((8, 8, 4), dtype=np.uint8)
    pixels[:, :, 1] = 255  # green everywhere, but transparent
    pixels[2:6, 2:5] = (255, 0, 0, 255)  # an opaque red block
    doc = _doc_from(pixels)

    assert AntialiasOperation().apply(doc, {"method": "along_edges", "reach": 3}) is True
    after = doc.layers[0].pixels

    visible = after[:, :, 3] > 0
    assert after[:, :, 1][visible].max() == 0, "green leaked into a visible pixel"


def _two_colour_sprite() -> np.ndarray:
    """An opaque sprite two pixels inside a transparent border, red above a
    four-to-one staircase and blue below, the staircase running into the
    outline at both sides."""
    height, width = 16, 24
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    for y in range(2, height - 2):
        for x in range(2, width - 2):
            blue = y >= 4 + x // 4
            pixels[y, x] = (0, 0, 255, 255) if blue else (255, 0, 0, 255)
    return pixels


def test_inside_only_under_along_edges_keeps_everything_within_reach_of_the_outline():
    """Revert: the 3x3 uniform-alpha mask Stair-steps uses, under Along
    edges too.

    At reach 4 a pixel up to four from the outline still averages along a
    tangent that runs into the transparent border, so every pixel within 4
    of a different alpha must come back byte-identical, alpha included,
    while the staircase in the middle still softens.
    """
    pixels = _two_colour_sprite()
    doc = _doc_from(pixels)
    values = {"method": "along_edges", "reach": 4, "edges": "inside"}
    assert AntialiasOperation().apply(doc, values) is True
    after = doc.layers[0].pixels

    alpha = pixels[:, :, 3]
    padded = np.pad(alpha, 4, mode="edge")
    height, width = alpha.shape
    near = np.zeros(alpha.shape, dtype=bool)
    for dy in range(9):
        for dx in range(9):
            near |= padded[dy : dy + height, dx : dx + width] != alpha
    np.testing.assert_array_equal(after[near], pixels[near])
    assert not np.array_equal(after[~near], pixels[~near])


# ----------------------------------------------------------------------
# Indexed documents: the nearest palette shade
# ----------------------------------------------------------------------

BLACK, WHITE, GREY = (0, 0, 0, 255), (255, 255, 255, 255), (128, 128, 128, 255)
CLEAR = (128, 128, 128, 0)


def _palette(*entries) -> Palette:
    array = np.array(entries, dtype=np.uint8)
    partial = np.flatnonzero(array[:, 3] != 255)
    return Palette(entries=array, trns_length=int(partial[-1]) + 1 if partial.size else None)


def _indexed_from(rows: list[str], palette: Palette, lookup: dict[str, int]) -> Document:
    indices = np.array([[lookup[ch] for ch in row] for row in rows], dtype=np.uint8)
    height, width = indices.shape
    return Document(
        size=Size(width, height),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=indices, name="L0")],
        palette=palette,
    )


def test_an_indexed_staircase_takes_the_midpoint_shade_where_the_palette_has_one():
    """Corners whose smoothed colour lands nearer the grey than either side
    take the grey's index, and nothing else moves to anything but grey."""
    doc = _indexed_from(STAIRCASE, _palette(BLACK, WHITE, GREY), {".": 0, "#": 1})
    before = doc.layers[0].pixels.copy()

    assert AntialiasOperation().apply(doc, {}) is True
    after = doc.layers[0].pixels

    changed = after != before
    assert changed.any()
    assert (after[changed] == 2).all()


def test_an_indexed_staircase_with_only_its_own_two_colours_is_left_alone():
    """Revert: drop the strictly-closer test.

    The palette holds each colour twice and the image uses the second copy
    of each, so a smoothed colour nearest to a pixel's own colour ties with
    the lower duplicate. Only a strictly closer entry may replace a pixel's
    index, so nothing changes and nothing is recorded.
    """
    palette = _palette(BLACK, WHITE, WHITE, BLACK)
    for method in ("scale3x", "along_edges"):
        doc = _indexed_from(STAIRCASE, palette, {".": 3, "#": 2})
        before = doc.layers[0].pixels.copy()

        assert AntialiasOperation().apply(doc, {"method": method}) is False, method
        np.testing.assert_array_equal(doc.layers[0].pixels, before)
        assert doc.history.undo_items() == ()


#: A black and white staircase on a transparent border.
BORDERED_STAIRCASE = [
    "............",
    "......####..",
    "......####..",
    "....######..",
    "....######..",
    "..########..",
    "..########..",
    "..########..",
    "............",
]


def test_the_transparent_index_away_from_zero_is_never_written_or_left():
    """Reverts: let alpha-0 entries be candidates and drop the own-alpha
    restriction together (an opaque corner then lands on the transparent
    index 5, which ties in RGB with the opaque grey 6 and comes first; the
    own-alpha rule alone already excludes 5); and separately, search
    transparent pixels too, which fails by raising, since their alpha group
    then has no candidate.

    Index 5 is transparent with a grey RGB, and 6 duplicates that grey at
    alpha 255. Transparent pixels stay 5, no opaque pixel becomes 5, and the
    opaque grey is never picked for a transparent pixel.
    """
    palette = _palette(BLACK, WHITE, BLACK, BLACK, BLACK, CLEAR, GREY)
    assert palette.transparent_index == 5
    # Stair-stepped outside as well as inside, so transparent pixels at the
    # outline's inner corners are moved by the method and have to be held.
    rows = [
        "............",
        "......bbbw..",
        "......bbbw..",
        "....bbbwww..",
        "....bbbwww..",
        "..bbbwwwww..",
        "..bbbwwwww..",
        "..wwwwwwww..",
        "............",
    ]
    # Along edges moves the transparent pixels at the outline here but finds
    # no inside corner near enough the grey, so only Stair-steps has to land
    # an opaque pixel on it.
    for method, lands_on_grey in (("scale3x", True), ("along_edges", False)):
        doc = _indexed_from(rows, palette, {".": 5, "w": 1, "b": 0})
        before = doc.layers[0].pixels.copy()

        assert AntialiasOperation().apply(doc, {"method": method}) is lands_on_grey, method
        after = doc.layers[0].pixels

        transparent = before == 5
        assert (after[transparent] == 5).all(), method
        assert not (after[~transparent] == 5).any(), method
        assert bool((after[~transparent] == 6).any()) is lands_on_grey, method


def _random_indexed(seed: int) -> Document:
    document = indexed_doc(w=14, h=12)
    rng = np.random.default_rng(seed)
    document.layers[0].pixels[...] = rng.choice(
        np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8), size=(12, 14)
    )
    return document


@pytest.mark.parametrize("method", ["scale3x", "along_edges"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_indexed_output_is_a_palette_index_of_the_pixels_own_alpha(seed, method):
    """Revert: average the index values themselves and round them.

    On a palette with per-entry partial alpha, an index never lands on an
    entry of another alpha, nor past the palette's end.
    """
    doc = _random_indexed(seed)
    palette = doc.palette
    before = doc.layers[0].pixels.copy()

    assert AntialiasOperation().apply(doc, {"method": method}) is True
    after = doc.layers[0].pixels

    assert (after < len(palette)).all()
    np.testing.assert_array_equal(palette.entries[after, 3], palette.entries[before, 3])


INDEXED_STILL_SHAPES = [
    ("flat interior", _canvas(9, []), ("scale3x", "along_edges")),
    ("isolated pixel", _canvas(9, [(4, 4)]), ("scale3x", "along_edges")),
    ("1px horizontal line", _canvas(9, [(x, 4) for x in range(9)]), ("scale3x", "along_edges")),
    ("1px vertical line", _canvas(9, [(4, y) for y in range(9)]), ("scale3x", "along_edges")),
    ("45-degree segment", _canvas(15, [(i, i) for i in range(5, 10)]), ("along_edges",)),
]


@pytest.mark.parametrize(
    "name,rows,methods", INDEXED_STILL_SHAPES, ids=[case[0] for case in INDEXED_STILL_SHAPES]
)
def test_an_indexed_shape_with_no_stair_step_is_byte_identical(name, rows, methods):
    """Stair-steps moves the pixels beside a 45-degree line a ninth of the way
    toward it, so that line is pinned under Along edges only. The palette
    holds a grey both colours would happily move to."""
    for method in methods:
        doc = _indexed_from(rows, _palette(BLACK, WHITE, GREY), {".": 0, "#": 1})
        before = doc.layers[0].pixels.copy()

        assert AntialiasOperation().apply(doc, {"method": method}) is False, (name, method)
        np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_outline_only_is_a_greyed_choice_on_indexed_and_live_on_truecolour():
    """Revert: return no `disabled_choices`."""
    operation = AntialiasOperation()

    indexed = operation.option_state("edges", indexed_doc())
    assert indexed.enabled is True
    assert indexed.disabled_choices == (("outline", OUTLINE_ON_INDEXED_REASON),)

    truecolour = operation.option_state("edges", rgba_doc())
    assert truecolour.disabled_choices == ()


def test_a_stored_outline_only_shows_and_runs_as_all_edges_on_indexed():
    """Revert: drop the coercion in the apply path (the shown value alone
    is not enough: a dialog hands back stored values it never displayed)."""
    operation = AntialiasOperation()
    operation.set_option("edges", "outline")
    assert operation.option_state("edges", indexed_doc()).value == "all"
    assert operation.option_state("edges", rgba_doc()).value == "outline"

    palette = _palette(BLACK, WHITE, GREY)
    outline = _indexed_from(STAIRCASE, palette, {".": 0, "#": 1})
    every = _indexed_from(STAIRCASE, palette, {".": 0, "#": 1})
    assert operation.apply(outline, {"edges": "outline"}) is True
    operation.apply(every, {"edges": "all"})

    np.testing.assert_array_equal(outline.layers[0].pixels, every.layers[0].pixels)


def test_an_indexed_selected_run_reads_real_neighbours_across_the_selection_edge():
    """A pixel one in from the selection edge must match its no-selection
    value. Revert: pass `radius=0` to `apply_kernel`."""
    rows = [
        "....########",
        "....########",
        "..##########",
        "..##########",
        "############",
        "############",
        "..##########",
        "..##########",
        "....########",
        "....########",
        "......######",
        "......######",
    ]
    palette = _palette(BLACK, WHITE, GREY)
    whole = _indexed_from(rows, palette, {".": 0, "#": 1})
    AntialiasOperation().apply(whole, {})
    expected = whole.layers[0].pixels

    partial = _indexed_from(rows, palette, {".": 0, "#": 1})
    original = partial.layers[0].pixels.copy()
    partial.selection = Selection.from_rect(Rect(2, 3, 6, 6))
    AntialiasOperation().apply(partial, {})
    after = partial.layers[0].pixels

    inside = (slice(3, 9), slice(2, 8))
    assert not np.array_equal(expected[inside], original[inside]), "nothing to compare"
    np.testing.assert_array_equal(after[inside], expected[inside])


@pytest.mark.parametrize("method", ["scale3x", "along_edges"])
def test_an_indexed_sprite_gets_no_dark_rim(method):
    """Revert: compare against the premultiplied target.

    An opaque one-colour staircase on the transparent index, with a darker
    shade of that colour in the palette. At the outline the premultiplied
    average is a darkened copy of the colour; unpremultiplied it is the
    colour itself, so nothing moves.
    """
    red, dark_red = (200, 40, 40, 255), (120, 24, 24, 255)
    palette = _palette(CLEAR, red, dark_red)
    doc = _indexed_from(BORDERED_STAIRCASE, palette, {".": 0, "#": 1})
    before = doc.layers[0].pixels.copy()

    assert AntialiasOperation().apply(doc, {"method": method}) is False
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("method", ["scale3x", "along_edges"])
def test_an_opaque_indexed_pixel_never_takes_a_half_transparent_entry(method):
    """Revert: let candidates of any alpha in.

    The half-transparent grey is nearer to a corner's smoothed colour than
    black or white is, which is exactly what makes it tempting."""
    palette = _palette(BLACK, WHITE, (128, 128, 128, 128))
    doc = _indexed_from(STAIRCASE, palette, {".": 0, "#": 1})

    AntialiasOperation().apply(doc, {"method": method})

    assert not (doc.layers[0].pixels == 2).any()


def test_indexed_strength_zero_keeps_a_partial_alpha_pixel_off_its_near_twin():
    """At alpha 64 the premultiplied round trip turns (40, 50, 60) into
    (40, 52, 60), which is entry 1 exactly. A pixel the method did not move
    must keep its index whatever that round trip says. Revert: search every
    pixel whose target differs from its own colour, moved or not."""
    palette = _palette((40, 50, 60, 64), (40, 52, 60, 64), BLACK, WHITE)
    doc = _indexed_from(STAIRCASE, palette, {".": 0, "#": 3})
    before = doc.layers[0].pixels.copy()

    assert AntialiasOperation().apply(doc, {"strength": 0}) is False
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Controls 10 to 13: availability, selection, tiling, history
# ----------------------------------------------------------------------


def test_antialias_is_available_on_an_indexed_document():
    """It picks the nearest palette shade there instead of refusing."""
    assert AntialiasOperation().availability(indexed_doc(w=16, h=16)).enabled is True


@pytest.mark.parametrize("selected", [False, True])
def test_antialias_is_available_on_truecolour_with_and_without_a_selection(selected):
    doc = rgba_doc(w=16, h=16)
    if selected:
        doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))

    assert AntialiasOperation().availability(doc).enabled is True


def test_a_selected_run_reads_real_neighbours_across_the_selection_edge():
    """A pixel one in from the selection edge must match its no-selection
    value, which it can only do if the read window was grown.
    Revert: pass `radius=0` to `apply_kernel`."""
    pixels = _opaque(
        [
            "....########",
            "....########",
            "..##########",
            "..##########",
            "############",
            "############",
            "..##########",
            "..##########",
            "....########",
            "....########",
            "......######",
            "......######",
        ]
    )
    whole = _doc_from(pixels)
    AntialiasOperation().apply(whole, {"strength": 100})
    expected = whole.layers[0].pixels

    partial = _doc_from(pixels)
    region = Rect(2, 3, 6, 6)
    partial.selection = Selection.from_rect(region)
    AntialiasOperation().apply(partial, {"strength": 100})
    after = partial.layers[0].pixels

    inside = (slice(3, 9), slice(2, 8))
    np.testing.assert_array_equal(after[inside], expected[inside])

    untouched = np.ones(after.shape[:2], dtype=bool)
    untouched[inside] = False
    np.testing.assert_array_equal(after[untouched], pixels[untouched])


def test_tiled_output_is_bit_identical_to_the_kernel_called_directly():
    """Revert: a tile-local clamp instead of a real `read_window` halo."""
    rng = np.random.default_rng(3)
    data = (rng.integers(0, 3, size=(30, 30)) * 127).astype(np.uint8)
    window = np.zeros((30, 30, 4), dtype=np.uint8)
    for channel in range(3):
        window[:, :, channel] = data
    window[:, :, 3] = 255

    kernel = antialias_kernel(100)
    direct = kernel(window)
    via_tiles = tiled(
        unplaced(kernel), radius=1, edge=EdgeBehaviour.CLAMP, tile=8
    )(window, Rect(0, 0, 30, 30))

    np.testing.assert_array_equal(via_tiles, direct)


def test_apply_records_exactly_one_snapshot_described_anti_alias():
    """Revert: record before `touch()`, or record twice."""
    doc = _doc_from(_opaque(STAIRCASE))
    layer = doc.layers[0]
    revision_before = layer.revision

    assert AntialiasOperation().apply(doc, {"strength": 100}) is True

    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Anti-alias"


def _strength_only_reference(pixels: np.ndarray, strength: int) -> np.ndarray:
    """The effect as it was before it had any option but Strength: exact
    equality, every edge, clamped at the canvas."""
    source = premultiply(pixels)
    total = np.zeros(pixels.shape, dtype=np.float64)
    for selector in scale3x_selectors(source):
        total += selector
    original = source.astype(np.float64)
    blended = original + (total / 9.0 - original) * (strength / 100.0)
    return unpremultiply(np.clip(np.floor(blended + 0.5), 0, 255).astype(np.uint8))


def _partial_alpha_levels() -> np.ndarray:
    rng = np.random.default_rng(17)
    pixels = (rng.integers(0, 3, size=(14, 14, 4)) * 120).astype(np.uint8)
    pixels[:, :, 3] = np.where(pixels[:, :, 3] == 0, 255, pixels[:, :, 3])
    return pixels


def test_a_strength_only_apply_is_what_it_always_was():
    """Revert: read any newer option without a default.

    A direct `apply` call does not pass through the dialog or macro replay,
    which fill every missing key, so it hands over Strength alone.
    """
    pixels = _partial_alpha_levels()
    doc = _doc_from(pixels)

    assert AntialiasOperation().apply(doc, {"strength": 60}) is True

    np.testing.assert_array_equal(doc.layers[0].pixels, _strength_only_reference(pixels, 60))


def test_a_macro_step_holding_strength_alone_replays_as_it_always_did():
    """A regression pin rather than a control: replay fills every missing key
    from the schema default, so it cannot fail for a read without one."""
    from daubed.ops.macro import Macro, MacroStep, replay

    pixels = _partial_alpha_levels()
    doc = _doc_from(pixels)

    outcome = replay(Macro("m", "M", (MacroStep("antialias", {"strength": 60}),)), doc)

    assert outcome.applied == 1
    np.testing.assert_array_equal(doc.layers[0].pixels, _strength_only_reference(pixels, 60))


def test_apply_with_no_values_uses_the_schema_default():
    doc = _doc_from(_opaque(STAIRCASE))
    assert AntialiasOperation().apply(doc, {}) is True
