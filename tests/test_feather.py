"""Feather: multiply alpha by a ramp on the distance to the nearest alpha-0 pixel.

**Every fully transparent pixel in these fixtures carries non-zero RGB**, and
that is load-bearing rather than decorative. If transparent pixels were RGB
zero, "RGB is byte-identical everywhere" would pass on any implementation
including one that blurs all four channels, because there would be nothing
for a premultiply bug to bleed. A Doom palette's transparent index (usually
247, which repeats the black at index 0) can duplicate an opaque colour, so an
indexed sprite converted to truecolour has exactly that shape.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.ops.feather import (
    DEFAULT_RADIUS,
    INDEXED_UNAVAILABLE_REASON,
    FeatherOperation,
    feather_kernel,
    feather_selection,
)
from daubed.ops.kernel import EdgeBehaviour, apply_kernel, unplaced
from tests.ops_fixtures import indexed_doc

BLOCK = (200, 40, 90)

#: Never zero: see the module docstring.
BACKDROP = (17, 23, 29)


def _document(pixels: np.ndarray) -> Document:
    h, w = pixels.shape[:2]
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _sprite(*, w: int = 40, h: int = 20, block: Rect = Rect(10, 4, 20, 12)) -> Document:
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :, :3] = BACKDROP
    pixels[block.y : block.y + block.h, block.x : block.x + block.w, :3] = BLOCK
    pixels[block.y : block.y + block.h, block.x : block.x + block.w, 3] = 255
    return _document(pixels)


def _alpha(document) -> np.ndarray:
    return document.layers[0].pixels[:, :, 3]


def test_alpha_never_increases_at_any_pixel():
    """The control that makes this inward rather than a plain alpha blur. A
    symmetric blur over a hard edge raises alpha outside the silhouette as
    much as it lowers it inside, and the pixels it raises show whatever RGB
    was sitting under alpha 0. Revert: blur the alpha with
    `separable(gaussian_weights(radius))` and write the blur back as is."""
    document = _sprite()
    before = np.array(_alpha(document), copy=True)

    assert FeatherOperation().apply(document, {"radius": 4}) is True

    assert (_alpha(document) <= before).all()


def test_the_edge_actually_softens():
    """The other half of the claim above: "never increases" alone is
    satisfied by doing nothing at all."""
    document = _sprite()

    FeatherOperation().apply(document, {"radius": 4})

    row = _alpha(document)[10]
    assert 0 < int(row[10]) < 255, "the first opaque column should be partial now"
    assert int(row[19]) == 255, "the interior should be untouched"


def _half_up(value: float) -> int:
    return math.floor(value + 0.5)


#: Where `_hard_edge`'s opaque region starts.
EDGE_X = 10


def _hard_edge(*, alpha: int = 255, w: int = 40, h: int = 5) -> Document:
    """Transparent left of `EDGE_X`, `alpha` from there to the right-hand
    border and over the full height, so the one edge within reach is the
    vertical one: the canvas border is not an edge."""
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :, :3] = BACKDROP
    pixels[:, EDGE_X:, :3] = BLOCK
    pixels[:, EDGE_X:, 3] = alpha
    return _document(pixels)


@pytest.mark.parametrize("radius", [2, 4, 8, 16])
def test_the_outermost_pixel_of_a_hard_edge_keeps_only_half_a_step(radius):
    """The reported defect: a blur is about 50% on a hard edge itself, so the
    blur-then-minimum this replaced left the outermost pixel near half alpha
    at every radius (154 at 4, 141 at 8), a dimmed outline rather than a
    fade. Revert: restore `minimum(alpha, separable(gaussian_weights(r)))`."""
    document = _hard_edge()

    FeatherOperation().apply(document, {"radius": radius})

    assert int(_alpha(document)[2, EDGE_X]) == _half_up(255 * 0.5 / radius)


@pytest.mark.parametrize("radius", [2, 4, 8, 16])
def test_a_straight_edge_ramps_linearly_over_exactly_radius_columns(radius):
    """Column k in from the edge (1-based) keeps `(k - 0.5) / radius` of its
    alpha and everything past `radius` columns is untouched. Revert: drop the
    `- 0.5` (Pinta's `d / radius`), which fades over `radius - 1` columns."""
    document = _hard_edge()

    FeatherOperation().apply(document, {"radius": radius})

    alpha = _alpha(document)
    ramp = [_half_up(255 * (k - 0.5) / radius) for k in range(1, radius + 1)]
    expected = [0] * EDGE_X + ramp + [255] * (alpha.shape[1] - EDGE_X - radius)
    assert alpha[2].tolist() == expected
    assert (alpha == alpha[2]).all()


def test_radius_1_halves_the_edge_pixel_and_nothing_else():
    """Radius 1 is not a no-op: under `d / radius` the edge pixel, one away
    from the background, would keep all of its alpha. Revert: drop the
    `- 0.5`."""
    document = _hard_edge()

    FeatherOperation().apply(document, {"radius": 1})

    assert int(_alpha(document)[2, EDGE_X]) == 128
    assert (_alpha(document)[:, EDGE_X + 1 :] == 255).all()


def test_the_distance_is_euclidean_not_chessboard():
    """One transparent pixel in an opaque field: the pixel 3 across and 4
    down from it is 5 away, so radius 8 leaves it 4.5 / 8 of its alpha.
    Chessboard distance says 4 and gives 112. Revert: in the horizontal pass
    take the larger of `dx**2` and the column's squared distance instead of
    their sum."""
    pixels = np.zeros((21, 21, 4), dtype=np.uint8)
    pixels[:, :, :3] = BLOCK
    pixels[:, :, 3] = 255
    pixels[10, 10] = (*BACKDROP, 0)
    document = _document(pixels)

    FeatherOperation().apply(document, {"radius": 8})

    assert int(_alpha(document)[14, 13]) == _half_up(255 * 4.5 / 8) == 143


def test_partial_alpha_is_multiplied_not_capped():
    """Alpha 100 one pixel in at radius 2 keeps a quarter of it. Capping at
    `255 * t` instead gives 64 there and makes a second run a no-op. Revert:
    write `minimum(alpha, 255 * t)`."""
    document = _hard_edge(alpha=100)

    FeatherOperation().apply(document, {"radius": 2})

    assert _alpha(document)[2, EDGE_X : EDGE_X + 3].tolist() == [25, 75, 100]


def test_alpha_1_is_object_not_background():
    """A one-pixel ring of alpha 1 round an opaque block is the object's own
    edge, so the block's first column is 2 from the background, not 1, and
    keeps 1.5 / 4 of its alpha. The ring rounds to 0 either way, so it is not
    what this checks. Revert: count `alpha <= 20` as background (Pinta's
    default tolerance), which gives 32."""
    pixels = np.zeros((30, 30, 4), dtype=np.uint8)
    pixels[:, :, :3] = BACKDROP
    pixels[5:25, 5:25] = (*BLOCK, 1)
    pixels[6:24, 6:24, 3] = 255
    document = _document(pixels)

    FeatherOperation().apply(document, {"radius": 4})

    assert int(_alpha(document)[15, 6]) == 96


def _brute_force_feather(alpha: np.ndarray, radius: int) -> np.ndarray:
    """The feathered alpha from `math.hypot` to every alpha-0 pixel within
    `radius` on both axes, one pixel at a time. Cells past the canvas are
    skipped: under `CLAMP` such a cell repeats an edge pixel, which is nearer."""
    reach = range(-radius, radius + 1)
    table = np.array([[math.hypot(dx, dy) for dx in reach] for dy in reach])
    h, w = alpha.shape
    out = alpha.copy()
    for y in range(h):
        for x in range(w):
            y0, y1 = max(y - radius, 0), min(y + radius + 1, h)
            x0, x1 = max(x - radius, 0), min(x + radius + 1, w)
            background = alpha[y0:y1, x0:x1] == 0
            if not background.any():
                continue
            near = table[y0 - y + radius : y1 - y + radius, x0 - x + radius : x1 - x + radius]
            t = min(max((float(near[background].min()) - 0.5) / radius, 0.0), 1.0)
            out[y, x] = math.floor(int(alpha[y, x]) * t + 0.5)
    return out


def _ramp_shapes() -> dict[str, np.ndarray]:
    size = 32
    ys, xs = np.mgrid[0:size, 0:size]
    centre = (xs - 15.5) ** 2 + (ys - 14.5) ** 2
    slant = np.full((size, size), 255)
    slant[xs == (ys * 2) // 3 + 5] = 0
    corner = np.zeros((size, size))
    corner[:20, :18] = 255
    shapes = {
        "disc": np.where(centre <= 11**2, 255, 0),
        "ring": np.where((centre <= 12**2) & (centre > 6**2), 255, 0),
        "a slanting one-pixel transparent line": slant,
        "block touching the canvas edge": corner,
    }
    for seed, density in ((180, 0.03), (181, 0.15)):
        rng = np.random.default_rng(seed)
        partial = rng.integers(1, 256, size=(size, size))
        partial[rng.random((size, size)) < density] = 0
        shapes[f"random partial alpha, seed {seed}"] = partial
    return {name: alpha.astype(np.uint8) for name, alpha in shapes.items()}


_RAMP_SHAPES = _ramp_shapes()


@pytest.mark.parametrize("radius", [1, 2, 3, 7, 16])
@pytest.mark.parametrize("shape", sorted(_RAMP_SHAPES))
def test_the_distance_transform_matches_a_brute_force_search(shape, radius):
    """Revert: stop the horizontal pass one offset short (`range(1, cap)`),
    which leaves a pixel exactly `radius` columns in from a vertical edge
    finding no background and untouched. That bites only because the pass
    stops at `radius` offsets: a background `radius + 1` away is always
    beyond the ramp, so scanning that far would hide the same mistake."""
    alpha = _RAMP_SHAPES[shape]
    pixels = np.zeros(alpha.shape + (4,), dtype=np.uint8)
    pixels[:, :, :3] = np.where(alpha[:, :, None] == 0, BACKDROP, BLOCK)
    pixels[:, :, 3] = alpha
    document = _document(pixels)

    FeatherOperation().apply(document, {"radius": radius})

    np.testing.assert_array_equal(_alpha(document), _brute_force_feather(alpha, radius))


def _alpha_lost(radius: int) -> float:
    document = _sprite()
    before = float(_alpha(document).sum())
    FeatherOperation().apply(document, {"radius": radius})
    return 1.0 - float(_alpha(document).sum()) / before


def test_radius_1_is_subtle_and_radius_50_nearly_dissolves_the_sprite():
    """Measured on this 20x12 block: 12.5%, 44.2% and 95.1% of the alpha gone
    at radius 1, 4 and 50, with nothing above 28 left at 50. Radius 1 halves
    the 60-pixel perimeter and touches nothing else, which is all of its
    12.5%. Revert: read the radius as `DEFAULT_RADIUS` in
    `FeatherOperation._kernel`."""
    assert _alpha_lost(1) < 0.15
    assert _alpha_lost(1) < _alpha_lost(4) < _alpha_lost(50)
    assert _alpha_lost(50) > 0.8

    document = _sprite()
    FeatherOperation().apply(document, {"radius": 50})
    assert int(_alpha(document).max()) < 64


def test_a_second_run_softens_further():
    """Feather scales the alpha it is given rather than capping it. Revert:
    write `minimum(alpha, 255 * t)` in `feather_kernel` instead of the
    product, which makes a second run give back exactly the first."""
    document = _sprite()
    FeatherOperation().apply(document, {"radius": 4})
    once = np.array(_alpha(document), copy=True)

    assert FeatherOperation().apply(document, {"radius": 4}) is True

    twice = _alpha(document)
    assert (twice <= once).all()
    assert int(twice.sum()) < int(once.sum())
    assert len(document.history.undo_items()) == 2


def test_one_undo_restores_the_hard_edge_exactly():
    """Revert: take `apply_kernel`'s `before` snapshot after the write."""
    document = _sprite()
    before = np.array(document.layers[0].pixels, copy=True)

    FeatherOperation().apply(document, {"radius": 4})
    assert document.history.undo_description == "Feather Alpha"
    document.history.undo(document)

    np.testing.assert_array_equal(document.layers[0].pixels, before)


def test_a_saved_png_keeps_the_soft_edge(tmp_path):
    """Read back by Pillow, not by this project's own decoder. Revert: have
    the PNG writer choose colour type 2 (RGB) for a truecolour document."""
    from PIL import Image

    from daubed.io import png_doc

    document = _sprite()
    FeatherOperation().apply(document, {"radius": 4})
    alpha = np.array(_alpha(document), copy=True)
    assert ((alpha > 0) & (alpha < 255)).any()

    path = tmp_path / "feathered.png"
    png_doc.save(document, path)
    with Image.open(path) as image:
        assert image.mode == "RGBA"
        reloaded = np.asarray(image)

    np.testing.assert_array_equal(reloaded[:, :, 3], alpha)


def test_rgb_is_byte_identical_everywhere_including_under_alpha_zero():
    document = _sprite()
    before = np.array(document.layers[0].pixels[:, :, :3], copy=True)

    FeatherOperation().apply(document, {"radius": 4})

    assert np.array_equal(document.layers[0].pixels[:, :, :3], before)


def test_a_selection_bisecting_the_sprite_matches_an_unselected_feather_inside_it():
    """The geometry is measured, not guessed. A selection boundary in the
    fully transparent margin, or deeper inside the block than the radius,
    does *not* discriminate: there the window already holds every pixel's
    nearest background, so it gives the same answer with or without a halo.
    Sweeping the boundary over x=4, 6 and 8 to 16 against a zero-halo
    revert, only 10 to 13 diverge, the positions cutting through the fading
    band just inside the alpha edge at x=10; x=12 is one of them.

    Stated as "inside the selection, the result equals an unselected feather"
    rather than as "no soft edge along the selection line", because the
    latter is also true of an implementation that simply does less work near
    the boundary.
    """
    reference = _sprite()
    FeatherOperation().apply(reference, {"radius": 4})

    document = _sprite()
    document.selection = Selection.from_rect(Rect(12, 0, 28, 20))

    assert FeatherOperation().apply(document, {"radius": 4}) is True

    assert np.array_equal(_alpha(document)[:, 12:], _alpha(reference)[:, 12:])


def test_a_selection_leaves_everything_outside_it_untouched():
    document = _sprite()
    document.selection = Selection.from_rect(Rect(12, 0, 28, 20))
    before = np.array(document.layers[0].pixels, copy=True)

    FeatherOperation().apply(document, {"radius": 4})

    assert np.array_equal(document.layers[0].pixels[:, :12], before[:, :12])


def test_tiled_output_is_bit_identical_to_untiled():
    """The block position is measured, not guessed. `apply_kernel` reads the
    whole document expanded by the radius before `tiled` splits it, so the
    256px tile grid sits eight pixels off the document's own coordinates and
    the seam lands at x=248. A block whose *solid interior* covers that
    column does not discriminate at all: the tile on either side of the seam
    already holds each pixel's nearest background, with or without a halo.
    Sweeping the block's left edge from x=230 to 265 against a halved halo,
    only 241 to 244 diverge, which are the positions putting the fading band
    itself across the seam.
    """
    document = _sprite(w=600, h=40, block=Rect(244, 8, 40, 24))
    untiled = _sprite(w=600, h=40, block=Rect(244, 8, 40, 24))

    FeatherOperation().apply(document, {"radius": 8})
    apply_kernel(
        untiled,
        unplaced(feather_kernel(8)),
        radius=8,
        edge=EdgeBehaviour.CLAMP,
        description="Feather Alpha",
    )

    assert np.array_equal(document.layers[0].pixels, untiled.layers[0].pixels)


def test_a_sprite_touching_the_canvas_edge_does_not_fade_there():
    """`EdgeBehaviour.CLAMP` rather than `TRANSPARENT`: the canvas border is
    not an edge of the artwork, so a sprite that runs off it must not acquire
    a fade along the border it never had."""
    document = _sprite(block=Rect(0, 0, 20, 20))

    FeatherOperation().apply(document, {"radius": 4})

    # The block runs from x=0 to x=19, so only columns more than a radius
    # from its own right edge are testing the canvas border rather than the
    # artwork's real edge, which is supposed to fade.
    assert (_alpha(document)[:, 0] == 255).all()
    assert (_alpha(document)[0, :15] == 255).all()
    assert (_alpha(document)[-1, :15] == 255).all()


def test_a_fully_opaque_layer_records_no_history_item():
    document = _sprite()
    document.layers[0].pixels[:, :, 3] = 255

    assert FeatherOperation().apply(document, {"radius": 4}) is False
    assert document.history.undo_items() == ()


def test_an_indexed_document_is_refused_with_a_reason():
    operation = FeatherOperation()
    document = indexed_doc()

    refusal = operation.availability(document)

    assert refusal.enabled is False
    assert refusal.reason == INDEXED_UNAVAILABLE_REASON
    assert operation.apply(document, {"radius": DEFAULT_RADIUS}) is False


def test_a_truecolour_document_with_a_selection_is_not_refused():
    document = _sprite()
    document.selection = Selection.from_rect(Rect(0, 0, 4, 4))

    assert FeatherOperation().availability(document).enabled is True


# ----------------------------------------------------------------------
# feather_selection: a Gaussian over a selection's coverage
# ----------------------------------------------------------------------


@pytest.mark.parametrize("radius", [1, 4, 8, 50])
def test_a_feathered_straight_edge_keeps_its_50_percent_contour_in_place(radius):
    """A half-plane selection: the interior edge at x == 20 is where the ants
    were, and a symmetric blur must leave them there to the pixel."""
    document_rect = Rect(0, 0, 80, 30)
    feathered = feather_selection(
        Selection.from_rect(Rect(0, 0, 20, 30)), radius, document_rect
    )
    assert feathered.coverage is not None
    half = feathered.to_mask(Size(80, 30))
    assert half[:, :20].all()
    assert not half[:, 20:].any()
    assert feathered.bounds == Rect(0, 0, 20 + radius, 30)


def test_a_feathered_edge_on_the_document_boundary_stays_solid():
    """Only the interior side fades. Zero-padding past the document would
    fade the left, top and bottom edges as well."""
    feathered = feather_selection(
        Selection.from_rect(Rect(0, 0, 20, 30)), 4, Rect(0, 0, 40, 30)
    )
    coverage = feathered.coverage_window(Rect(0, 0, 40, 30))
    assert (coverage[:, :15] == 255).all()
    assert (coverage == coverage[15]).all()
    assert 0 < coverage[0, 21] < 128


def test_every_interior_edge_of_a_feathered_square_fades_symmetrically():
    feathered = feather_selection(
        Selection.from_rect(Rect(10, 10, 20, 20)), 4, Rect(0, 0, 60, 60)
    )
    assert feathered.bounds == Rect(6, 6, 28, 28)
    row = feathered.coverage_window(Rect(0, 20, 60, 1))[0]
    column = feathered.coverage_window(Rect(20, 0, 1, 60))[:, 0]
    assert np.array_equal(row, column)
    assert np.array_equal(row[6:20], row[33:19:-1])
    assert row[10] >= 128 > row[9]
    assert row[29] >= 128 > row[30]


def test_a_feathered_rectangle_keeps_straight_edges_rounds_its_corners_and_fades_past():
    """Radius 8 in the middle of an image, the eyes-on case: the 50% shape
    (where the ants go) keeps every straight edge, loses each corner pixel,
    and the coverage (the wash) falls steadily past the edge."""
    rect = Rect(10, 10, 30, 30)
    feathered = feather_selection(Selection.from_rect(rect), 8, Rect(0, 0, 60, 60))
    half = feathered.to_mask(Size(60, 60))
    coverage = feathered.coverage_window(Rect(0, 0, 60, 60)).astype(np.int64)

    middle = 25
    assert np.array_equal(np.flatnonzero(half[middle]), np.arange(10, 40))
    assert np.array_equal(np.flatnonzero(half[:, middle]), np.arange(10, 40))
    for x, y in ((10, 10), (39, 10), (10, 39), (39, 39)):
        assert not half[y, x], (x, y)
    assert half[12, 12] and half[37, 37]

    outward = coverage[middle, middle:]
    assert (np.diff(outward) <= 0).all()
    assert outward[40 - middle] > 0, "the wash stops at the ants"
    assert outward[48 - middle] == 0


def test_feathering_select_all_is_a_no_op():
    size = Size(12, 9)
    everything = Selection.all_of(size)
    assert feather_selection(everything, 4, Rect.from_size(size)) == everything


def test_feathering_select_all_hands_it_back_without_running_the_blur(monkeypatch):
    """The blur would give the same rectangle back at a 5000x5000 image's
    full cost, so Select All is answered before it runs."""
    import daubed.ops.feather as feather_module

    def refuse(*_args):
        raise AssertionError("the blur ran for Select All")

    monkeypatch.setattr(feather_module, "separable", refuse)
    size = Size(12, 9)
    everything = Selection.all_of(size)
    assert feather_selection(everything, 4, Rect.from_size(size)) is everything


def test_feathering_a_feather_blurs_its_coverage_again():
    document_rect = Rect(0, 0, 60, 60)
    once = feather_selection(Selection.from_rect(Rect(10, 10, 20, 20)), 2, document_rect)
    twice = feather_selection(once, 2, document_rect)
    assert twice.bounds == once.bounds.expanded(2)
    assert twice != once


def test_a_large_feather_on_a_tiny_selection_keeps_its_faint_coverage():
    """Nothing reaches 50%, so no ants and nothing counted, but the tail is
    still selected. Collapsing it would deselect, which Photoshop does not."""
    feathered = feather_selection(
        Selection.from_rect(Rect(48, 48, 4, 4)), 50, Rect(0, 0, 100, 100)
    )
    assert feathered.coverage is not None
    assert feathered.coverage.max() > 0
    assert feathered.pixel_count == 0
    assert not feathered.is_empty


def test_feather_selection_refuses_a_radius_below_one():
    with pytest.raises(ValueError, match="at least 1"):
        feather_selection(Selection.from_rect(Rect(0, 0, 2, 2)), 0, Rect(0, 0, 4, 4))


# ----------------------------------------------------------------------
# feather_selection's progress: one report per blur tap, same result
# ----------------------------------------------------------------------


def _reference_feather_selection(
    selection: Selection, radius: int, document_rect: Rect
) -> Selection:
    """`feather_selection` as it stood before it reported progress, written
    out in full rather than calling `separable`, so a change to the shared
    blur cannot move this and the result it checks together. Kept
    permanently: a checkpoint inside the blur must never change a byte."""
    if selection == Selection.from_rect(document_rect):
        return selection
    work = selection.bounds.expanded(radius).intersect(document_rect)
    array = selection.filled_coverage_window(work).astype(np.float64)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    sigma = max(radius / 2.0, 1e-6)
    weights = np.exp(-(offsets * offsets) / (2.0 * sigma * sigma))
    weights = weights / weights.sum()
    for axis in (1, 0):
        size = array.shape[axis]
        acc = np.zeros(array.shape, dtype=np.float64)
        for offset, weight in zip(range(-radius, radius + 1), weights):
            idx = np.clip(np.arange(size) + offset, 0, size - 1)
            acc += np.take(array, idx, axis=axis) * weight
        array = acc
    blurred = np.clip(np.floor(array + 0.5), 0, 255).astype(np.uint8)
    return Selection.from_coverage(work, blurred).clipped_to(document_rect)


def _ring_selection() -> Selection:
    """A non-rectangular shape: a frame with a hole, off-centre."""
    mask = np.ones((23, 31), dtype=bool)
    mask[6:15, 9:20] = False
    return Selection.from_mask(Rect(17, 9, 31, 23), mask)


_SHAPES = {
    "interior": (Selection.from_rect(Rect(40, 20, 30, 18)), Rect(0, 0, 120, 70)),
    "touching the canvas edge": (
        Selection.from_rect(Rect(0, 30, 45, 40)),
        Rect(0, 0, 120, 70),
    ),
    "non-square canvas, tall selection": (
        Selection.from_rect(Rect(5, 3, 7, 60)),
        Rect(0, 0, 33, 90),
    ),
    "masked with a hole": (_ring_selection(), Rect(0, 0, 80, 50)),
    "already feathered": (
        _reference_feather_selection(
            Selection.from_rect(Rect(20, 10, 40, 30)), 3, Rect(0, 0, 90, 60)
        ),
        Rect(0, 0, 90, 60),
    ),
}


@pytest.mark.parametrize("radius", [1, 4, 50])
@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_reporting_progress_leaves_every_feathered_byte_as_it_was(shape, radius):
    from daubed.core.progress import RecordingProgress

    selection, document_rect = _SHAPES[shape]
    expected = _reference_feather_selection(selection, radius, document_rect)
    got = feather_selection(
        selection, radius, document_rect, progress=RecordingProgress()
    )
    assert got.bounds == expected.bounds
    assert np.array_equal(
        got.filled_coverage_window(got.bounds),
        expected.filled_coverage_window(expected.bounds),
    )
    assert got == expected


@pytest.mark.parametrize("radius", [1, 50])
def test_the_blur_reports_once_per_tap_per_pass_up_to_the_total(radius):
    from daubed.core.progress import RecordingProgress

    recorder = RecordingProgress()
    feather_selection(
        Selection.from_rect(Rect(10, 10, 20, 12)), radius, Rect(0, 0, 60, 40),
        progress=recorder,
    )
    total = 2 * (2 * radius + 1)
    assert recorder.calls == [(done, total, "") for done in range(1, total + 1)]


def test_a_cancel_mid_blur_propagates_out_of_feather_selection():
    """The caller catches it; nothing is handed back to record."""
    from daubed.core.progress import CancelAfter, Cancelled

    progress = CancelAfter(3)
    with pytest.raises(Cancelled):
        feather_selection(
            Selection.from_rect(Rect(10, 10, 20, 12)), 8, Rect(0, 0, 60, 40),
            progress=progress,
        )
    assert len(progress.calls) == 3


# A strip budget small enough that every window below walks several strips on
# both passes; the shipped one gives a window this size a single strip a pass.
_SMALL_STRIP_BYTES = 4096


def _multi_strip(monkeypatch) -> list:
    from daubed.ops import kernel as kernel_module
    from tests.separable_reference import spy_strips

    monkeypatch.setattr(kernel_module, "_STRIP_BYTES", _SMALL_STRIP_BYTES)
    return spy_strips(monkeypatch)


@pytest.mark.parametrize("radius", [4, 50])
def test_a_multi_strip_blur_reports_once_per_tap_per_strip_up_to_the_total(
    monkeypatch, radius
):
    """Revert: report once per strip (`done += taps` after the tap loop)."""
    from daubed.core.progress import RecordingProgress

    calls = _multi_strip(monkeypatch)
    recorder = RecordingProgress()
    feather_selection(
        Selection.from_rect(Rect(10, 10, 20, 12)), radius, Rect(0, 0, 60, 40),
        progress=recorder,
    )
    strips1, strips2 = calls
    assert len(strips1) > 1 and len(strips2) > 1
    total = (2 * radius + 1) * (len(strips1) + len(strips2))
    assert recorder.calls == [(done, total, "") for done in range(1, total + 1)]


@pytest.mark.parametrize("radius", [4, 50])
@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_a_multi_strip_feather_leaves_every_byte_as_it_was(monkeypatch, shape, radius):
    from daubed.core.progress import RecordingProgress

    calls = _multi_strip(monkeypatch)
    selection, document_rect = _SHAPES[shape]
    expected = _reference_feather_selection(selection, radius, document_rect)
    got = feather_selection(
        selection, radius, document_rect, progress=RecordingProgress()
    )
    assert len(calls) == 2 and all(len(strips) > 1 for strips in calls)
    assert got == expected


def test_a_cancel_in_a_later_strip_propagates_out_of_feather_selection(monkeypatch):
    """Cancelled three taps into pass 1's second strip."""
    from daubed.core.progress import CancelAfter, Cancelled

    calls = _multi_strip(monkeypatch)
    radius = 4
    taps = 2 * radius + 1
    progress = CancelAfter(taps + 3)
    with pytest.raises(Cancelled):
        feather_selection(
            Selection.from_rect(Rect(10, 10, 20, 12)), radius, Rect(0, 0, 60, 40),
            progress=progress,
        )
    assert len(calls[0]) > 1
    assert len(progress.calls) == taps + 3
