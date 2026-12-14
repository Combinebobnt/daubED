"""Affine selection transforms: the resampler against an independent oracle.

The compositor's arrangement, one module down: the fast path is checked against
a slow, obviously-correct implementation rather than against hand-written
expected arrays, because the interesting failures here are the ones that look
right. A resampler off by half a pixel produces a mask that is the correct shape
and the wrong place, and a rotation that quantises twice produces one that is
merely a bit rougher than it should be. Neither shows up in a spot check of
four corners.

**The oracle re-derives the matrix from the documented composition order and
inverts it with `numpy.linalg`**, so it shares no arithmetic with
`Matrix2x3.inverse`. An oracle that called the code under test to find its
source pixel would only be checking the loop.

The properties worth pinning beyond oracle agreement are all about *storage*,
which is `selection.py`'s whole shape: a whole-pixel move must not allocate, and
a quarter turn of a rectangle must come back a rectangle rather than as a raster
that merely compares equal to one.
"""

from __future__ import annotations

import decimal
import math

import numpy as np
import pytest

from daubed.core import bands as bands_module
from daubed.core import clipboard, rotsprite
from daubed.core import transform as transform_module
from daubed.core.clipboard import PixelBlock
from daubed.core.geometry import Point, Rect
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import RecordingProgress
from daubed.core.selection import Selection
from daubed.core.transform import (
    RESAMPLE_CHOICES,
    RESAMPLE_TIPS,
    AffineTransform,
    Matrix2x3,
    PointF,
    Quad,
    Resample,
    prepare_rotsprite,
    resample_coverage,
    resample_mask,
    resample_pixels,
    resample_rotsprite,
    rotation_handle,
    transformed_block,
    transformed_selection,
)

QUARTER_TURN = math.pi / 2.0


def ragged_mask(rect: Rect) -> np.ndarray:
    """An L over `rect`: asymmetric on both axes, so a transposed or flipped
    result cannot pass by accident the way a symmetric blob would."""
    mask = np.zeros((rect.h, rect.w), dtype=bool)
    mask[0, :] = True
    mask[:, 0] = True
    return mask


# ----------------------------------------------------------------------
# The oracle
# ----------------------------------------------------------------------


def oracle_matrix(transform: AffineTransform) -> np.ndarray:
    """The 3x3 homogeneous matrix, built straight from the documented order:
    scale about the pivot, then rotate about it, then translate."""
    cos, sin = math.cos(transform.angle), math.sin(transform.angle)
    rotate = np.array([[cos, -sin], [sin, cos]], dtype=np.float64)
    scale = np.diag([transform.sx, transform.sy]).astype(np.float64)
    linear = rotate @ scale
    pivot = np.array([transform.pivot.x, transform.pivot.y], dtype=np.float64)
    shift = pivot + np.array([transform.dx, transform.dy]) - linear @ pivot
    full = np.eye(3, dtype=np.float64)
    full[:2, :2] = linear
    full[:2, 2] = shift
    return full


def oracle_resample(
    mask: np.ndarray,
    src_rect: Rect,
    transform: AffineTransform,
    dst_rect: Rect,
) -> np.ndarray:
    """One destination pixel at a time, inverted with `numpy.linalg`."""
    inverse = np.linalg.inv(oracle_matrix(transform))
    out = np.zeros((dst_rect.h, dst_rect.w), dtype=bool)
    for row in range(dst_rect.h):
        for column in range(dst_rect.w):
            point = inverse @ np.array(
                [dst_rect.x + column + 0.5, dst_rect.y + row + 0.5, 1.0]
            )
            source_x = int(math.floor(point[0])) - src_rect.x
            source_y = int(math.floor(point[1])) - src_rect.y
            if 0 <= source_x < src_rect.w and 0 <= source_y < src_rect.h:
                out[row, column] = bool(mask[source_y, source_x])
    return out


def oracle_resample_pixels(
    pixels: np.ndarray,
    src_rect: Rect,
    transform: AffineTransform,
    dst_rect: Rect,
) -> np.ndarray:
    """`oracle_resample` over values rather than bits, zero outside the source.

    A second loop rather than one parametrised over dtype: the whole point of an
    oracle is that it shares no arithmetic with the code under test, and the
    zero fill is a property of `resample_pixels` worth restating independently
    rather than inheriting.
    """
    inverse = np.linalg.inv(oracle_matrix(transform))
    out = np.zeros((dst_rect.h, dst_rect.w) + pixels.shape[2:], dtype=pixels.dtype)
    for row in range(dst_rect.h):
        for column in range(dst_rect.w):
            point = inverse @ np.array(
                [dst_rect.x + column + 0.5, dst_rect.y + row + 0.5, 1.0]
            )
            source_x = int(math.floor(point[0])) - src_rect.x
            source_y = int(math.floor(point[1])) - src_rect.y
            if 0 <= source_x < src_rect.w and 0 <= source_y < src_rect.h:
                out[row, column] = pixels[source_y, source_x]
    return out


def ramp_indices(rect: Rect) -> np.ndarray:
    """Every cell a different value, so a misplaced sample cannot pass.

    Starts at 1, deliberately: 0 is `resample_pixels`'s fill for an unsourced
    cell, and a source that contained it could not tell the two apart.
    """
    return (np.arange(rect.h * rect.w, dtype=np.uint8) % 200 + 1).reshape(
        rect.h, rect.w
    )


def ramp_rgba(rect: Rect) -> np.ndarray:
    indices = ramp_indices(rect)
    out = np.zeros((rect.h, rect.w, 4), dtype=np.uint8)
    out[..., 0] = indices
    out[..., 1] = 255 - indices
    out[..., 2] = (indices.astype(np.uint16) * 3 % 256).astype(np.uint8)
    out[..., 3] = 255
    return out


ORACLE_CASES = (
    ("half-pixel move", AffineTransform(dx=1.5, dy=-2.5)),
    ("double", AffineTransform(sx=2.0, sy=2.0, pivot=PointF(4.0, 5.0))),
    ("squash one axis", AffineTransform(sx=0.4, sy=1.0, pivot=PointF(4.0, 5.0))),
    (
        "non-uniform scale then rotate",
        AffineTransform(
            sx=2.5, sy=0.75, angle=0.7, pivot=PointF(4.0, 5.0), dx=3.0, dy=-1.0
        ),
    ),
    ("quarter turn", AffineTransform(angle=QUARTER_TURN, pivot=PointF(4.0, 5.0))),
    ("small angle", AffineTransform(angle=0.15, pivot=PointF(0.0, 0.0))),
    ("negative angle and move", AffineTransform(angle=-1.9, dx=-6.0, dy=4.0)),
)


@pytest.mark.parametrize(
    "transform",
    [case for _name, case in ORACLE_CASES],
    ids=[name for name, _case in ORACLE_CASES],
)
def test_the_resampler_matches_a_per_pixel_oracle(transform):
    src_rect = Rect(2, 3, 6, 5)
    mask = ragged_mask(src_rect)
    dst_rect = transform.bbox_of(src_rect)
    assert not dst_rect.is_empty
    assert np.array_equal(
        resample_mask(mask, src_rect, transform, dst_rect),
        oracle_resample(mask, src_rect, transform, dst_rect),
    )


def test_the_destination_rect_holds_every_surviving_cell():
    """`bbox_of` rounds outward, so nothing the transform produced may land
    outside it: a bbox one column short would silently shave an edge."""
    src_rect = Rect(2, 3, 6, 5)
    mask = ragged_mask(src_rect)
    transform = AffineTransform(sx=1.7, sy=2.3, angle=0.6, pivot=PointF(4.0, 5.0))
    dst_rect = transform.bbox_of(src_rect)
    grown = resample_mask(mask, src_rect, transform, dst_rect.expanded(3))
    tight = resample_mask(mask, src_rect, transform, dst_rect)
    assert int(grown.sum()) == int(tight.sum())


# ----------------------------------------------------------------------
# The exact path, which is what a drag actually spends its time in
# ----------------------------------------------------------------------


def test_a_whole_pixel_move_keeps_a_rectangle_free():
    source = Selection.from_rect(Rect(2, 3, 4, 5))
    moved = transformed_selection(source, AffineTransform(dx=3.0, dy=-1.0))
    assert moved.bounds == Rect(5, 2, 4, 5)
    assert moved.packed is None
    assert moved.nbytes == 0


def test_a_whole_pixel_move_hands_the_same_mask_on_rather_than_resampling():
    """The reason the fast path exists. Re-rasterising a lasso on every mouse
    move would allocate per frame and, worse, quantise the shape again each
    time: a drag out and back would not come home to the same pixels."""
    source = Selection.from_mask(Rect(2, 3, 4, 4), ragged_mask(Rect(2, 3, 4, 4)))
    moved = transformed_selection(source, AffineTransform(dx=7.0, dy=9.0))
    assert moved.packed is source.packed
    assert moved.bounds == Rect(9, 12, 4, 4)


def test_the_identity_transform_returns_the_same_region():
    source = Selection.from_mask(Rect(2, 3, 4, 4), ragged_mask(Rect(2, 3, 4, 4)))
    assert transformed_selection(source, AffineTransform()) == source


def test_a_fractional_move_leaves_the_fast_path():
    """Half a pixel is not a whole pixel, and taking the exact branch anyway
    would round the drag to the nearest pixel while claiming to be exact."""
    assert not AffineTransform(dx=0.5).is_integral_translation
    assert AffineTransform(dx=2.0, dy=-3.0).is_integral_translation


def test_nothing_is_clipped_to_any_document():
    """Off-canvas while floating is lossless by design: the tool holds the
    untransformed source plus a transform and clips only when it writes, so a
    region dragged past the edge and back within one gesture loses nothing."""
    source = Selection.from_rect(Rect(0, 0, 4, 4))
    moved = transformed_selection(source, AffineTransform(dx=-10.0, dy=-10.0))
    assert moved.bounds == Rect(-10, -10, 4, 4)


# ----------------------------------------------------------------------
# Rotation and scale
# ----------------------------------------------------------------------


def test_a_quarter_turn_of_a_rectangle_normalises_back_to_a_rectangle():
    """The one rotation that costs nothing, and it has to be *checked* rather
    than assumed: the resample runs through floating-point trigonometry, so the
    result is a mask that happens to be entirely True, and only `_tighten`'s
    all-True branch turns it back into the free form."""
    source = Selection.from_rect(Rect(0, 0, 4, 6))
    turned = transformed_selection(
        source, AffineTransform(angle=QUARTER_TURN, pivot=PointF(2.0, 3.0))
    )
    assert turned.bounds == Rect(-1, 1, 6, 4)
    assert turned.packed is None
    assert turned.nbytes == 0


def test_a_one_pixel_sliver_survives_a_doubling():
    """The case the pixel-centre convention exists for. Sampling at corners
    instead would let a thin shape fall between two destination centres and
    vanish partway through a resize."""
    src_rect = Rect(0, 0, 1, 6)
    mask = np.ones((6, 1), dtype=bool)
    source = Selection.from_mask(src_rect, mask)
    scaled = transformed_selection(
        source, AffineTransform(sx=2.0, sy=2.0, pivot=PointF(0.0, 0.0))
    )
    assert scaled.bounds == Rect(0, 0, 2, 12)
    assert scaled.packed is None


def test_a_rotated_rectangle_stops_being_free():
    """Stated as a pinned cost, not a defect: the model cannot hold a rotated
    rectangle for nothing, so the bytes are real and worth being visible."""
    source = Selection.from_rect(Rect(0, 0, 20, 20))
    turned = transformed_selection(
        source, AffineTransform(angle=0.4, pivot=PointF(10.0, 10.0))
    )
    assert turned.packed is not None
    assert turned.nbytes > 0


def test_scaling_an_axis_to_nothing_refuses_rather_than_guessing():
    """There is no source pixel a destination pixel came from once an extent is
    zero. The tool keeps a one-pixel floor so a drag cannot reach this."""
    with pytest.raises(ValueError, match="singular"):
        AffineTransform(sx=0.0).inverse()


def test_an_empty_selection_transforms_to_an_empty_one():
    empty = Selection(bounds=Rect(0, 0, 0, 0))
    assert transformed_selection(empty, AffineTransform(dx=1.0, dy=1.0)).is_empty


# ----------------------------------------------------------------------
# The same gather, over pixels
# ----------------------------------------------------------------------


PIXEL_SOURCES = (("indices", ramp_indices), ("rgba", ramp_rgba))


@pytest.mark.parametrize(
    "build", [build for _name, build in PIXEL_SOURCES], ids=[
        name for name, _build in PIXEL_SOURCES
    ]
)
@pytest.mark.parametrize(
    "transform",
    [case for _name, case in ORACLE_CASES],
    ids=[name for name, _case in ORACLE_CASES],
)
def test_the_pixel_resampler_matches_a_per_pixel_oracle(transform, build):
    """The mask resampler's own pin, over values. Both array shapes go through
    it, because one gather serving indices and straight RGBA identically is the
    whole reason there is not a third resampler."""
    src_rect = Rect(2, 3, 6, 5)
    pixels = build(src_rect)
    dst_rect = transform.bbox_of(src_rect)
    assert not dst_rect.is_empty
    assert np.array_equal(
        resample_pixels(pixels, src_rect, transform, dst_rect),
        oracle_resample_pixels(pixels, src_rect, transform, dst_rect),
    )


def test_a_one_pixel_sliver_of_pixels_survives_a_doubling():
    """`test_a_one_pixel_sliver_survives_a_doubling`'s case on colour: sampling
    at corners instead of centres would let a thin run of pixels fall between
    two destination centres and vanish partway through a resize."""
    src_rect = Rect(0, 0, 1, 6)
    pixels = ramp_indices(src_rect)
    doubled = resample_pixels(
        pixels,
        src_rect,
        AffineTransform(sx=2.0, sy=2.0, pivot=PointF(0.0, 0.0)),
        Rect(0, 0, 2, 12),
    )
    assert (doubled != 0).all(), "no source column may go missing"
    assert np.array_equal(doubled[0], np.repeat(pixels[0], 2))


def test_pixels_that_do_not_match_their_rect_are_refused():
    with pytest.raises(ValueError, match="source rect"):
        resample_pixels(
            np.zeros((2, 3), dtype=np.uint8),
            Rect(0, 0, 2, 2),
            AffineTransform(),
            Rect(0, 0, 2, 2),
        )


# Written out rather than read from `Resample`: a new member has to be placed
# in one list or the other deliberately, and `test_the_modes_split_...` checks it.
INTERPOLATING = [
    Resample.BILINEAR,
    Resample.BICUBIC,
    Resample.LANCZOS3,
    Resample.SUPERSAMPLE,
]
SELECTING = [Resample.NEAREST, Resample.ROTSPRITE]


def test_the_modes_split_into_selecting_and_interpolating():
    assert set(INTERPOLATING) | set(SELECTING) == set(Resample)
    assert [member for member in Resample if member.selects] == SELECTING


@pytest.mark.parametrize("filter", INTERPOLATING, ids=lambda member: member.value)
def test_every_interpolating_filter_runs_on_straight_rgba(filter):
    for transform in (AffineTransform(sx=2.0), AffineTransform(angle=0.4)):
        out = resample_pixels(
            np.zeros((2, 2, 4), dtype=np.uint8),
            Rect(0, 0, 2, 2),
            transform,
            Rect(0, 0, 4, 4),
            filter,
        )
        assert out.shape == (4, 4, 4)


# Control: dropping the `ndim == 2` refusal lets indices reach the RGBA shape
# check instead, whose message names no transparent index; all four went red.
@pytest.mark.parametrize("filter", INTERPOLATING, ids=lambda member: member.value)
def test_interpolating_palette_indices_is_refused_permanently(filter):
    """Indices refuse every interpolating mode with their own message, about
    labels and the duplicated transparent colour, whatever the mode."""
    with pytest.raises(ValueError, match="transparent index"):
        resample_pixels(
            np.zeros((2, 2), dtype=np.uint8),
            Rect(0, 0, 2, 2),
            AffineTransform(sx=2.0),
            Rect(0, 0, 4, 4),
            filter,
        )


@pytest.mark.parametrize("filter", INTERPOLATING, ids=lambda member: member.value)
def test_a_selection_mask_refuses_every_interpolating_filter(filter):
    """A mask is one bit per cell, so it resamples nearest only, refused
    permanently (a `ValueError`, not a not-built one) rather than silently
    running as nearest."""
    with pytest.raises(ValueError, match="one bit per cell"):
        resample_mask(
            np.ones((2, 2), dtype=bool),
            Rect(0, 0, 2, 2),
            AffineTransform(sx=2.0),
            Rect(0, 0, 4, 4),
            filter,
        )


def _two_pixel_step(low: int, high: int) -> tuple[Rect, np.ndarray]:
    """A 1x2 truecolour source, flat `low` then flat `high`, so a resample
    across the seam has exactly one place to blend."""
    rect = Rect(0, 0, 2, 1)
    pixels = np.zeros((1, 2, 4), dtype=np.uint8)
    pixels[0, 0] = (low, low, low, 255)
    pixels[0, 1] = (high, high, high, 255)
    return rect, pixels


def test_bilinear_blends_rather_than_replicating_blocks():
    """The discriminator against nearest: a destination pixel that straddles
    the seam between two flat source pixels reads as neither of them."""
    src_rect, pixels = _two_pixel_step(0, 255)
    dst_rect = Rect(0, 0, 8, 1)
    nearest = resample_pixels(
        pixels, src_rect, AffineTransform(sx=4.0), dst_rect, Resample.NEAREST
    )
    bilinear = resample_pixels(
        pixels, src_rect, AffineTransform(sx=4.0), dst_rect, Resample.BILINEAR
    )
    assert set(nearest[0, :, 0].tolist()) == {0, 255}
    reds = bilinear[0, :, 0].tolist()
    assert any(0 < value < 255 for value in reds), reds


def test_bilinear_is_monotonic_across_a_two_colour_step():
    """A blend between two flat values must not overshoot past either end -
    unlike the cubic kernel below, a straight-line blend cannot ring."""
    src_rect, pixels = _two_pixel_step(20, 220)
    dst_rect = Rect(0, 0, 8, 1)
    bilinear = resample_pixels(
        pixels, src_rect, AffineTransform(sx=4.0), dst_rect, Resample.BILINEAR
    )
    reds = bilinear[0, :, 0].tolist()
    assert reds == sorted(reds)
    assert min(reds) >= 20 and max(reds) <= 220


def test_bilinear_edge_taps_clamp_rather_than_reading_the_zero_fill():
    """A uniform source resized larger must stay uniform to its very edge -
    proof the boundary tap is clamped (edge-replicated), not zero-filled the
    way a wholly-outside destination pixel is."""
    src_rect = Rect(0, 0, 3, 3)
    pixels = np.full((3, 3, 4), 200, dtype=np.uint8)
    pixels[..., 3] = 255
    dst_rect = Rect(0, 0, 12, 12)
    bilinear = resample_pixels(
        pixels, src_rect, AffineTransform(sx=4.0, sy=4.0), dst_rect, Resample.BILINEAR
    )
    assert (bilinear[..., :3] == 200).all()
    assert (bilinear[..., 3] == 255).all()


def test_bicubic_roughly_agrees_with_bilinear_on_a_smooth_ramp():
    """Both filters answer the same underlying question on content with no
    sharp edge to ring against, so away from the source's own edges (where
    the two disagree about the boundary tap) they should land close."""
    src_rect = Rect(0, 0, 8, 1)
    pixels = np.zeros((1, 8, 4), dtype=np.uint8)
    pixels[0, :, 0] = np.linspace(0, 255, 8).astype(np.uint8)
    pixels[0, :, 3] = 255
    dst_rect = Rect(0, 0, 32, 1)
    bilinear = resample_pixels(
        pixels, src_rect, AffineTransform(sx=4.0), dst_rect, Resample.BILINEAR
    )
    bicubic = resample_pixels(
        pixels, src_rect, AffineTransform(sx=4.0), dst_rect, Resample.BICUBIC
    )
    diff = np.abs(
        bilinear[0, 4:-4, 0].astype(int) - bicubic[0, 4:-4, 0].astype(int)
    )
    assert diff.max() <= 12, diff.tolist()


def test_bicubic_overshoot_is_clamped_not_wrapped_to_uint8():
    """**The defect this guards against**: a cubic kernel overshoots past a
    sharp edge (measured here: -17.6 and +273.8 against an 0..255 source on
    this exact fixture, before clipping), and an unclipped `round().astype
    (uint8)` wraps rather than saturates - a value that should dip slightly
    below 0 would read as *near 255* instead of near 0, putting a bright
    artefact on the dark side of the step, and vice versa past it."""
    src_rect, pixels = _two_pixel_step(0, 255)
    dst_rect = Rect(0, 0, 16, 1)
    bicubic = resample_pixels(
        pixels, src_rect, AffineTransform(sx=8.0), dst_rect, Resample.BICUBIC
    )
    reds = bicubic[0, :, 0]
    assert reds[:2].max() < 60, reds.tolist()
    assert reds[-2:].min() > 195, reds.tolist()


# ----------------------------------------------------------------------
# Premultiplied interpolation, the downscale prefilter and the edge rule
# ----------------------------------------------------------------------


def test_the_mode_list_is_ordered_and_every_mode_has_a_tip():
    assert [label for _member, label in RESAMPLE_CHOICES] == [
        "Nearest Neighbor",
        "Bilinear",
        "Bicubic",
        "Lanczos",
        "Supersampling",
        "RotSprite",
    ]
    assert [member for member, _label in RESAMPLE_CHOICES] == list(Resample)
    assert set(RESAMPLE_TIPS) == set(Resample)
    assert all(tip.strip() for tip in RESAMPLE_TIPS.values())


# Control: interpolating straight RGBA (no premultiply in, no divide out) gave
# reds of 191 and 64 at the seam; red.
def test_bilinear_upscale_leaves_no_dark_fringe_beside_transparency():
    """Opaque red beside transparent black. Blending straight RGBA pulls the
    transparent pixel's black into the red, a dark halo round every sprite;
    premultiplied, a transparent pixel carries no colour to pull."""
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    pixels[:, 0] = (255, 0, 0, 255)
    out = resample_pixels(
        pixels,
        Rect(0, 0, 2, 2),
        AffineTransform(sx=2.0, sy=2.0),
        Rect(0, 0, 4, 4),
        Resample.BILINEAR,
    )
    alpha = out[..., 3]
    assert ((alpha > 0) & (alpha < 255)).any(), "the fixture must blend at the seam"
    visible = out[alpha > 0][:, :3].astype(int)
    assert (np.abs(visible - (255, 0, 0)) <= 1).all(), visible.tolist()


def _checkerboard(size: int) -> np.ndarray:
    rows, columns = np.mgrid[:size, :size]
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    pixels[(rows + columns) % 2 == 0, :3] = 255
    return pixels


# Control: building the weights at unit support (filterscale 1) left each
# output pixel one source pixel, black or white; all four red.
@pytest.mark.parametrize(
    ("filter", "size", "target"),
    [
        (Resample.BILINEAR, 63, 21),
        (Resample.BICUBIC, 63, 21),
        (Resample.LANCZOS3, 63, 21),
        (Resample.SUPERSAMPLE, 64, 16),
    ],
    ids=lambda value: getattr(value, "value", value),
)
def test_a_downscale_averages_what_it_drops(filter, size, target):
    """A 1-pixel checkerboard shrunk comes out flat grey, not black or white.

    **Two ratios, because an even one cannot fail for three of the modes.** At
    4x every destination centre lands on a pixel boundary, so even an
    unwidened symmetric kernel reads one black and one white tap and averages
    to grey. 3x puts each centre on a pixel centre instead. The box needs an
    even ratio to be uniform at all, since a 3x3 box of a checkerboard is 5:4.
    """
    out = resample_pixels(
        _checkerboard(size),
        Rect(0, 0, size, size),
        AffineTransform(sx=target / size, sy=target / size),
        Rect(0, 0, target, target),
        filter,
    )
    grey = out[..., :3].astype(int)
    assert np.abs(grey - 128).max() <= 3, (grey.min(), grey.max())


# Control: dropping `_unpremultiplied`'s clamp and casting directly wrapped the
# undershoot to near-white on the dark side; all four red.
@pytest.mark.parametrize("filter", [Resample.BICUBIC, Resample.LANCZOS3], ids=lambda m: m.value)
@pytest.mark.parametrize("transparent", [False, True], ids=["black", "transparent"])
def test_overshoot_on_the_last_pass_is_clamped_not_wrapped(filter, transparent):
    """A hard edge enlarged 8x down the column, so the ringing arises in the
    vertical pass, after the only other clamp. Black-to-white rings in the
    colour; transparent-to-white rings in alpha, and a colour past its own
    alpha would come back brighter than 255."""
    pixels = np.zeros((2, 1, 4), dtype=np.uint8)
    pixels[1] = 255
    if not transparent:
        pixels[0, 0, 3] = 255
    out = resample_pixels(
        pixels, Rect(0, 0, 1, 2), AffineTransform(sy=8.0), Rect(0, 0, 1, 16), filter
    )
    channel = out[:, 0, 3 if transparent else 0].astype(int)
    assert channel[:2].max() < 60, channel.tolist()
    assert channel[-2:].min() > 195, channel.tolist()
    visible = out[out[..., 3] > 0][:, :3].astype(int)
    if transparent:
        assert (visible >= 254).all(), "white stays white at every alpha"


def _interior(mask: np.ndarray) -> np.ndarray:
    """Cells whose whole 3x3 neighbourhood is inside `mask`."""
    padded = np.pad(mask, 1)
    height, width = mask.shape
    inner = np.ones_like(mask)
    for dy in range(3):
        for dx in range(3):
            inner &= padded[dy : dy + height, dx : dx + width]
    return inner


# Control: one sub-sample per axis (k = 1) left the interior 120 levels off
# grey; red.
def test_a_rotated_shrink_averages_under_supersampling_and_aliases_under_bilinear():
    """A 1-pixel checkerboard turned 30 degrees at quarter scale. Only the
    interior is held to flat grey: a pixel on the piece's rim straddles the
    source edge, so the edge rule averages only the part of its footprint
    the source covers, and a partial checkerboard patch is not 50% white."""
    size = 128
    source_rect = Rect(0, 0, size, size)
    transform = AffineTransform(
        sx=0.25, sy=0.25, angle=math.pi / 6.0, pivot=PointF(size / 2, size / 2)
    )
    destination = transform.bbox_of(source_rect)
    footprint = resample_mask(
        np.ones((size, size), dtype=bool), source_rect, transform, destination
    )
    interior = _interior(footprint)
    assert interior.sum() > 500

    def greys(filter):
        out = resample_pixels(
            _checkerboard(size), source_rect, transform, destination, filter
        )
        return out[..., 0][interior].astype(int)

    assert np.abs(greys(Resample.SUPERSAMPLE) - 128).max() <= 6
    # Documenting, not a requirement: unit support at a quarter scale aliases.
    assert np.abs(greys(Resample.BILINEAR) - 128).max() > 60


# One axis per call pins horizontal-first, which Pillow 13 drops when the height shrinks much
# more than the width; RGBa keeps to the single premultiply Pillow's own RGBA resize does.
def _pillow_resized(pixels: np.ndarray, size: tuple[int, int], name: str) -> np.ndarray:
    from PIL import Image

    filter = getattr(Image.Resampling, name)
    image = Image.fromarray(pixels, "RGBA").convert("RGBa")
    image = image.resize((size[0], image.height), filter).resize(size, filter)
    return np.asarray(image.convert("RGBA"))


_PILLOW_CASES = [
    (Resample.BILINEAR, "BILINEAR", (91, 13)),
    (Resample.BILINEAR, "BILINEAR", (11, 70)),
    (Resample.BICUBIC, "BICUBIC", (91, 13)),
    (Resample.BICUBIC, "BICUBIC", (11, 70)),
    (Resample.LANCZOS3, "LANCZOS", (91, 13)),
    (Resample.LANCZOS3, "LANCZOS", (11, 70)),
    # Supersampling only against a pure downscale: enlarging, it is bilinear
    # by design where Pillow's box is a point sample.
    (Resample.SUPERSAMPLE, "BOX", (12, 9)),
]


def _ours_resized(pixels: np.ndarray, size: tuple[int, int], filter) -> np.ndarray:
    height, width = pixels.shape[:2]
    return resample_pixels(
        pixels,
        Rect(0, 0, width, height),
        AffineTransform(sx=size[0] / width, sy=size[1] / height),
        Rect(0, 0, size[0], size[1]),
        filter,
    )


# Control: swapping the Lanczos kernel for the Catmull-Rom one put both
# Lanczos cases 31 and 21 off Pillow; red.
@pytest.mark.parametrize(
    ("filter", "pillow", "size"), _PILLOW_CASES, ids=lambda value: str(value)
)
def test_an_opaque_resize_agrees_with_pillow(filter, pillow, size):
    """Pillow as an outside oracle: same kernels, same tap placement, same
    renormalised edge. Random data, so every tap weight matters."""
    pixels = np.random.default_rng(1).integers(0, 256, (29, 37, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    ours = _ours_resized(pixels, size, filter).astype(int)
    theirs = _pillow_resized(pixels, size, pillow).astype(int)
    assert np.abs(ours - theirs).max() <= 2


# Control: interpolating straight RGBA put all seven cases 21 to 41
# premultiplied steps off; red.
@pytest.mark.parametrize(
    ("filter", "pillow", "size"), _PILLOW_CASES, ids=lambda value: str(value)
)
def test_a_translucent_resize_agrees_with_pillow(filter, pillow, size):
    """Pillow premultiplies too (its `RGBa` mode), but keeps the premultiplied
    image and the between-pass image in 8 bits, so its error is a few steps
    of *premultiplied* colour, which dividing by alpha magnifies: a straight
    difference of 9 at alpha 46 is under 2 premultiplied. So colour is
    compared in premultiplied steps, where 20 random fixtures never passed
    2.6, and alpha directly."""
    pixels = np.random.default_rng(2).integers(0, 256, (29, 37, 4), dtype=np.uint8)
    ours = _ours_resized(pixels, size, filter).astype(int)
    theirs = _pillow_resized(pixels, size, pillow).astype(int)
    alpha = theirs[..., 3]
    compared = alpha >= 32
    assert compared.sum() > 50
    assert np.abs(ours[..., 3] - alpha).max() <= 2
    colour = np.abs(ours[..., :3] - theirs[..., :3]).max(axis=-1) * alpha / 255.0
    assert colour[compared].max() <= 3


# ----------------------------------------------------------------------
# Transforming a floating piece
# ----------------------------------------------------------------------


def make_block(rect: Rect, *, mask: np.ndarray | None = None) -> PixelBlock:
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    return PixelBlock(
        pixels=ramp_indices(rect),
        kind=PixelKind.INDEX8,
        origin=Point(rect.x, rect.y),
        palette=Palette(entries=entries),
        mask=mask,
    )


def find_subarray(haystack: np.ndarray, needle: np.ndarray):
    """Where `needle` sits inside `haystack`, or None.

    A search rather than a straight comparison because `bounding_rect` rounds
    outward: a quarter turn's corners land a few ulps either side of an integer,
    so the result legitimately carries an extra empty row or column and its
    exact placement is not the property under test.
    """
    height, width = needle.shape
    for row in range(haystack.shape[0] - height + 1):
        for column in range(haystack.shape[1] - width + 1):
            patch = haystack[row : row + height, column : column + width]
            if np.array_equal(patch, needle):
                return (row, column)
    return None


def test_a_whole_pixel_move_hands_the_same_pixels_on_rather_than_resampling():
    """The reason the fast path exists, and it is not only about fidelity: the
    canvas keys its ARGB cache on the pixel array's identity, so a plain drag
    that allocated per move would miss it on every frame."""
    block = make_block(Rect(2, 3, 4, 4))
    moved = transformed_block(block, AffineTransform(dx=7.0, dy=-1.0))
    assert moved.pixels is block.pixels
    assert moved.mask is block.mask
    assert moved.origin == Point(9, 2)


def test_a_quarter_turn_of_a_block_matches_numpy_rot90():
    """An independent answer for the one rotation with an exact one."""
    rect = Rect(0, 0, 4, 6)
    block = make_block(rect)
    turned = transformed_block(
        block, AffineTransform(angle=QUARTER_TURN, pivot=PointF(2.0, 3.0))
    )
    expected = np.rot90(block.pixels, -1)
    assert find_subarray(turned.pixels, expected) is not None, (
        "a clockwise quarter turn is np.rot90 with k=-1, wherever the "
        "outward-rounded bbox put it"
    )
    assert int((turned.pixels != 0).sum()) == expected.size, (
        "and nothing beyond it was sourced"
    )


def test_a_transformed_block_keeps_its_kind_and_its_palette():
    """An indexed block with no palette does not survive `__post_init__`, so
    losing it here would raise rather than mis-render, but it would raise from
    inside a mouse-move, which is not where anyone would look."""
    block = make_block(Rect(0, 0, 4, 4))
    turned = transformed_block(
        block, AffineTransform(angle=0.3, pivot=PointF(2.0, 2.0))
    )
    assert turned.kind is block.kind
    assert turned.palette is block.palette


def test_a_scaled_rectangle_stays_free_of_a_mask():
    """`_tighten`'s all-True normalisation, on this side of the fence: a pure
    scale sources every destination cell, so there is no mask to carry."""
    scaled = transformed_block(
        make_block(Rect(0, 0, 4, 4)),
        AffineTransform(sx=2.0, sy=2.0, pivot=PointF(0.0, 0.0)),
    )
    assert scaled.mask is None
    assert scaled.pixels.shape == (8, 8)


def test_a_rotated_block_masks_every_cell_the_transform_did_not_source():
    """**The pin under `resample_pixels`'s zero fill.** The corners of a rotated
    block's bounding box came from no source pixel at all, and the only thing
    stopping that fill from being stamped into a layer as index 0 is the mask
    saying False there. If this ever goes green with the mask None, the fill
    reaches the document."""
    turned = transformed_block(
        make_block(Rect(0, 0, 6, 6)),
        AffineTransform(angle=0.4, pivot=PointF(3.0, 3.0)),
    )
    assert turned.mask is not None
    assert not turned.mask.all(), "a rotated bbox has unsourced corners"
    assert not turned.pixels[~turned.mask].any(), (
        "every unsourced cell is the zero fill, and the mask covers all of them"
    )


def test_a_masked_block_carries_the_holes_its_source_had():
    """A lassoed piece stays lassoed through a rotation. The mask travels
    through the same gather the pixels do, so the shape turns with the content
    rather than staying an upright rectangle around it."""
    rect = Rect(0, 0, 6, 6)
    block = make_block(rect, mask=ragged_mask(rect))
    turned = transformed_block(
        block, AffineTransform(angle=0.4, pivot=PointF(3.0, 3.0))
    )
    assert turned.mask is not None
    assert int(turned.mask.sum()) > 0
    assert np.array_equal(
        turned.mask,
        resample_mask(
            block.mask,
            rect,
            AffineTransform(angle=0.4, pivot=PointF(3.0, 3.0)),
            AffineTransform(angle=0.4, pivot=PointF(3.0, 3.0)).bbox_of(rect),
        ),
    )


def test_a_transformed_masked_block_introduces_no_value_its_source_lacked():
    """**The fidelity property, at the layer this feature adds.** Nearest
    neighbour can only ever hand back a value it read, so every selected cell
    of the result must be one the source held, and the zero fill, which is
    the one value that is *not* sourced, must fall outside the mask."""
    rect = Rect(0, 0, 6, 6)
    block = make_block(rect, mask=ragged_mask(rect))
    turned = transformed_block(
        block, AffineTransform(sx=1.7, sy=0.6, angle=0.4, pivot=PointF(3.0, 3.0))
    )
    assert turned.mask is not None
    landed = set(np.unique(turned.pixels[turned.mask]).tolist())
    assert landed <= set(np.unique(block.pixels[block.mask]).tolist())


def test_an_empty_block_transforms_to_itself():
    empty = make_block(Rect(4, 4, 0, 0))
    assert transformed_block(empty, AffineTransform(angle=0.4)) is empty


def lasso_block() -> PixelBlock:
    """A truecolour piece lifted with a lasso: a triangle of green-channel-200
    cells, and magenta in every cell the lasso left out, so any read of an
    unselected cell drags the green channel down."""
    rect = Rect(3, 2, 12, 10)
    rows, columns = np.mgrid[: rect.h, : rect.w]
    # A solid triangle, and a one-pixel diagonal tail clear of it: the tail is
    # where an interpolated-then-thresholded mask would lose cells.
    mask = (columns <= rows - 3) | (columns == rows + 1)
    pixels = np.empty((rect.h, rect.w, 4), dtype=np.uint8)
    pixels[...] = (255, 0, 255, 255)
    pixels[mask, 0] = (np.arange(rect.w) * 20)[columns[mask]]
    pixels[mask, 1] = 200
    pixels[mask, 2] = 40
    return PixelBlock(
        pixels=pixels, kind=PixelKind.RGBA8, origin=Point(rect.x, rect.y), mask=mask
    )


LASSO_TRANSFORMS = {
    "scale2x": AffineTransform(sx=2.0, sy=2.0, pivot=PointF(9.0, 7.0)),
    "scale1.5x": AffineTransform(sx=1.5, sy=1.5, pivot=PointF(9.0, 7.0)),
    "rotate30": AffineTransform(angle=math.pi / 6.0, pivot=PointF(9.0, 7.0)),
}


# Control: no `weights_mask` from `transformed_block` pulled greens to 81-124, all
# twelve red; no mask to `resample_rotsprite` let green 0 in, RotSprite's three red.
@pytest.mark.parametrize(
    "filter", [*INTERPOLATING, Resample.ROTSPRITE], ids=lambda member: member.value
)
@pytest.mark.parametrize("name", list(LASSO_TRANSFORMS))
def test_a_filtered_lasso_piece_reads_nothing_from_outside_its_lasso(filter, name):
    moved = transformed_block(lasso_block(), LASSO_TRANSFORMS[name], filter)
    assert moved.mask is not None
    greens = moved.pixels[moved.mask][:, 1].astype(int)
    assert greens.size > 30
    assert (np.abs(greens - 200) <= 1).all(), sorted(set(greens.tolist()))


# Control: deriving the mask by interpolating it with `filter` and thresholding
# at half changed the tail's cells under every mode; red.
@pytest.mark.parametrize("filter", INTERPOLATING, ids=lambda member: member.value)
@pytest.mark.parametrize("name", ["scale1.5x", "rotate30"])
def test_a_filtered_piece_has_exactly_the_nearest_footprint(filter, name):
    """An interpolating filter changes the colours inside a piece, never which
    cells it covers, so switching among them cannot grow or shrink what a move
    stamps. RotSprite reshapes the outline by design and is tested on its own.

    Not at 2x: every sample there sits a quarter pixel from a source centre,
    where a thresholded bilinear agrees with nearest cell for cell."""
    block = lasso_block()
    nearest = transformed_block(block, LASSO_TRANSFORMS[name])
    filtered = transformed_block(block, LASSO_TRANSFORMS[name], filter)
    assert filtered.origin == nearest.origin
    assert np.array_equal(filtered.mask, nearest.mask)


# ----------------------------------------------------------------------
# RotSprite: the selecting filter with a footprint of its own
# ----------------------------------------------------------------------

#: Never 0: a zero fill or an unselected cell leaking in shows as index 0.
TRANSPARENT = 5


def rotsprite_palette() -> Palette:
    """Index 5 transparent, and index 0 an opaque, loud magenta."""
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0] = (255, 0, 255, 255)
    entries[TRANSPARENT] = (0, 0, 0, 0)
    return Palette(entries=entries)


def sprite_indices(rect: Rect) -> np.ndarray:
    """A small sprite on transparent 5: a filled block and a 1px diagonal, in
    indices 1 to 3. No cell holds 0."""
    rows, columns = np.mgrid[: rect.h, : rect.w]
    pixels = np.full((rect.h, rect.w), TRANSPARENT, dtype=np.uint8)
    pixels[(rows >= 2) & (rows < 6) & (columns >= 2) & (columns < 6)] = 1
    pixels[rows == columns + 1] = 2
    pixels[(rows == 1) & (columns > 6)] = 3
    return pixels


def rotated30(rect: Rect) -> AffineTransform:
    return AffineTransform(
        angle=math.pi / 6.0,
        pivot=PointF(rect.x + rect.w / 2.0, rect.y + rect.h / 2.0),
    )


def indexed_lasso_block() -> PixelBlock:
    """`lasso_block`'s shape over indices: the lifted cells hold 1, 2, 3 and
    the transparent 5, and every cell the lasso left out holds 0."""
    rect = Rect(3, 2, 12, 10)
    rows, columns = np.mgrid[: rect.h, : rect.w]
    mask = (columns <= rows - 3) | (columns == rows + 1)
    pixels = np.zeros((rect.h, rect.w), dtype=np.uint8)
    pixels[mask] = (1 + (columns + rows) % 3)[mask]
    pixels[mask & (rows == rect.h - 1)] = TRANSPARENT
    return PixelBlock(
        pixels=pixels,
        kind=PixelKind.INDEX8,
        origin=Point(rect.x, rect.y),
        palette=rotsprite_palette(),
        mask=mask,
    )


def nearest_gather(pixels: np.ndarray, rect: Rect, transform, dst: Rect):
    """What Nearest gives, straight from the gather: `(values, sourced)`."""
    return (
        resample_pixels(pixels, rect, transform, dst),
        resample_mask(np.ones((rect.h, rect.w), dtype=bool), rect, transform, dst),
    )


# Control: restoring `filter is not NEAREST and ndim == 2` as the indexed
# refusal raised "rotsprite resampling cannot run on palette indices"; red.
def test_rotsprite_runs_on_palette_indices_and_only_copies_them():
    """The carve-out: a selecting filter reaches indices, and every value it
    lands is one the source held."""
    rect = Rect(0, 0, 12, 10)
    pixels = sprite_indices(rect)
    transform = rotated30(rect)
    dst = transform.bbox_of(rect)
    out = resample_pixels(
        pixels, rect, transform, dst, Resample.ROTSPRITE, transparent_indices=(5,)
    )
    assert out.dtype == np.uint8 and out.shape == (dst.h, dst.w)
    values, footprint = resample_rotsprite(pixels, rect, transform, dst, None, (5,))
    assert np.array_equal(out, values)
    assert set(np.unique(out[footprint]).tolist()) <= set(np.unique(pixels).tolist())
    assert not out[~footprint].any()
    assert not np.array_equal(out, nearest_gather(pixels, rect, transform, dst)[0]), (
        "RotSprite actually ran, rather than Nearest standing in for it"
    )


# Control: defaulting `transparent_indices` to `()` let the call through; red.
def test_rotsprite_on_indices_without_the_transparent_indices_refuses():
    rect = Rect(0, 0, 12, 10)
    transform = rotated30(rect)
    with pytest.raises(ValueError, match="transparent indices"):
        resample_pixels(
            sprite_indices(rect), rect, transform, transform.bbox_of(rect),
            Resample.ROTSPRITE,
        )


def test_a_selection_mask_refuses_rotsprite_with_its_own_sentence():
    with pytest.raises(ValueError, match="footprint of its pass"):
        resample_mask(
            np.ones((2, 2), dtype=bool),
            Rect(0, 0, 2, 2),
            AffineTransform(sx=2.0),
            Rect(0, 0, 4, 4),
            Resample.ROTSPRITE,
        )


# Control: taking the mask from `resample_mask` instead of the footprint gave
# the nearest mask back; red.
def test_a_rotsprite_piece_takes_its_own_footprint_not_the_nearest_one():
    """Gate decision: the outline comes from the RotSprite pass. An opaque
    rectangle turned 30 degrees loses cells at its corners, and never gains a
    cell the nearest test calls unsourced."""
    # Which corners lose a cell depends on where the samples land; 16x12 at 30
    # degrees loses two.
    rect = Rect(2, 3, 16, 12)
    block = PixelBlock(
        pixels=ramp_rgba(rect), kind=PixelKind.RGBA8, origin=Point(rect.x, rect.y)
    )
    nearest = transformed_block(block, rotated30(rect))
    turned = transformed_block(block, rotated30(rect), Resample.ROTSPRITE)
    assert turned.origin == nearest.origin
    assert turned.mask is not None and nearest.mask is not None
    assert (nearest.mask & ~turned.mask).any(), "the corners are smoothed off"
    assert not (turned.mask & ~nearest.mask).any()
    assert not turned.pixels[~turned.mask].any()


# Control: pairing the RotSprite pixels with the nearest mask stamped index 0
# into the layer; red.
def test_a_rotsprite_lasso_piece_never_lands_index_zero():
    """The index-0 trap: RotSprite's zero fill sits in cells the nearest
    footprint calls sourced, so only its own footprint keeps it out of a
    layer. Index 0 is an opaque colour here, the unselected cells hold it, and
    the transparent index is 5, so any leak shows."""
    block = indexed_lasso_block()
    assert 0 not in block.pixels[block.mask]
    transform = rotated30(block.rect)
    dst = transform.bbox_of(block.rect)
    _values, footprint = resample_rotsprite(
        block.pixels, block.rect, transform, dst, block.mask, (TRANSPARENT,)
    )
    nearest_mask = resample_mask(block.mask, block.rect, transform, dst)
    assert (nearest_mask & ~footprint).any(), (
        "the fixture has cells only the nearest footprint sources"
    )
    turned = transformed_block(block, transform, Resample.ROTSPRITE)
    assert turned.mask is not None
    assert 0 not in turned.pixels[turned.mask]
    layer = Layer(pixels=np.full((24, 24), 7, dtype=np.uint8))
    clipboard.stamp(layer, turned)
    assert 0 not in layer.pixels
    assert set(np.unique(layer.pixels).tolist()) <= {1, 2, 3, TRANSPARENT, 7}


# Control: building each band's coordinates over the whole destination rect
# failed to broadcast into the band; red. So did dropping the band's row offset.
@pytest.mark.parametrize("kind", ["indices", "rgba"])
def test_rotsprite_bands_are_exact(monkeypatch, kind):
    rect = Rect(1, 2, 12, 10)
    pixels = sprite_indices(rect) if kind == "indices" else ramp_rgba(rect)
    mask = ragged_mask(rect) | (sprite_indices(rect) != TRANSPARENT)
    transform = AffineTransform(
        sx=1.5, sy=1.5, angle=0.5, pivot=PointF(rect.x + 6.0, rect.y + 5.0)
    )
    dst = transform.bbox_of(rect)
    whole = resample_rotsprite(pixels, rect, transform, dst, mask, (5,))
    bands = []
    real_sample = rotsprite.sample

    def counted(intermediate, source_x, source_y):
        bands.append(source_x.shape)
        return real_sample(intermediate, source_x, source_y)

    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)
    monkeypatch.setattr(rotsprite, "sample", counted)
    banded = resample_rotsprite(pixels, rect, transform, dst, mask, (5,))
    assert bands == [(1, dst.w)] * dst.h, "one band per destination row"
    assert np.array_equal(banded[0], whole[0])
    assert np.array_equal(banded[1], whole[1])


def right_angle_block(kind: str) -> PixelBlock:
    """9x6, so its centre is a whole pixel across and a half pixel down: a
    quarter turn about it puts RotSprite's centre sample off-centre, where
    its smoothing differs from Nearest."""
    rect = Rect(4, 3, 9, 6)
    pixels = np.random.default_rng(7).integers(1, 4, (rect.h, rect.w)).astype(np.uint8)
    pixels[0, 0] = TRANSPARENT
    mask = np.ones((rect.h, rect.w), dtype=bool)
    mask[-1, -3:] = False
    if kind == "indices":
        return PixelBlock(
            pixels=pixels, kind=PixelKind.INDEX8, origin=Point(rect.x, rect.y),
            palette=rotsprite_palette(), mask=mask,
        )
    rgba = rotsprite_palette().entries[pixels]
    return PixelBlock(
        pixels=rgba, kind=PixelKind.RGBA8, origin=Point(rect.x, rect.y), mask=mask
    )


# Control: dropping the right-angle rule changed the mask in five cases and
# pixels inside both masks in the sixth (indexed, 270); all six red.
@pytest.mark.parametrize("kind", ["indices", "rgba"])
@pytest.mark.parametrize("steps", [6, -6, 18], ids=["cw90", "ccw90", "cw270"])
def test_a_right_angle_under_rotsprite_lands_exactly_as_nearest(kind, steps):
    """A Shift-snapped quarter turn is `6 * radians(15)`, not exactly `pi/2`,
    and must still land losslessly, pixels and mask."""
    block = right_angle_block(kind)
    rect = block.rect
    transform = AffineTransform(
        angle=steps * math.radians(15),
        pivot=PointF(rect.x + rect.w / 2.0, rect.y + rect.h / 2.0),
    )
    dst = transform.bbox_of(rect)
    # The fixture discriminates: sampled directly, RotSprite differs here.
    raw, raw_footprint = rotsprite.sample(
        prepare_rotsprite(block).intermediate,
        *transform_module._continuous_source(rect, transform, dst),
    )
    nearest = transformed_block(block, transform)
    assert nearest.mask is not None
    assert not (
        np.array_equal(raw_footprint, nearest.mask)
        and np.array_equal(raw[raw_footprint], nearest.pixels[nearest.mask])
    )
    turned = transformed_block(block, transform, Resample.ROTSPRITE)
    assert turned.origin == nearest.origin
    assert np.array_equal(turned.mask, nearest.mask)
    assert np.array_equal(turned.pixels, nearest.pixels)


# Control: skipping the coverage zeroing left coverage where the footprint is
# False, and with the mask taken from the footprint `PixelBlock` raised; red.
def test_a_feathered_rotsprite_piece_keeps_coverage_only_inside_its_footprint():
    rect = Rect(2, 3, 16, 12)
    coverage = np.full((rect.h, rect.w), 255, dtype=np.uint8)
    coverage[0, :] = coverage[-1, :] = coverage[:, 0] = coverage[:, -1] = 96
    block = PixelBlock(
        pixels=ramp_rgba(rect), kind=PixelKind.RGBA8, origin=Point(rect.x, rect.y),
        coverage=coverage,
    )
    transform = rotated30(rect)
    dst = transform.bbox_of(rect)
    _values, footprint = resample_rotsprite(block.pixels, rect, transform, dst)
    nearest_coverage = resample_coverage(coverage, rect, transform, dst)
    assert ((nearest_coverage > 0) & ~footprint).any(), (
        "the fixture has covered cells RotSprite does not source"
    )
    turned = transformed_block(block, transform, Resample.ROTSPRITE)
    assert turned.coverage is not None and turned.mask is not None
    assert not turned.coverage[~footprint].any()
    assert np.array_equal(turned.coverage[footprint], nearest_coverage[footprint])
    assert np.array_equal(turned.mask, turned.coverage > 0)


# Control: dropping the identity check stamped the other block's pixels
# without a word; red.
def test_a_prepared_build_from_another_block_is_refused():
    block = indexed_lasso_block()
    other = PixelBlock(
        pixels=(block.pixels % 3 + 1).astype(np.uint8), kind=block.kind,
        origin=block.origin, palette=block.palette, mask=block.mask,
    )
    with pytest.raises(ValueError, match="different block"):
        transformed_block(
            block, rotated30(block.rect), Resample.ROTSPRITE,
            prepared=prepare_rotsprite(other),
        )


@pytest.mark.parametrize("kind", ["indices", "rgba"])
def test_a_prepared_build_gives_the_same_piece_as_a_fresh_one(kind):
    block = right_angle_block(kind)
    prepared = prepare_rotsprite(block)
    for transform in (
        rotated30(block.rect),
        AffineTransform(sx=2.0, sy=1.5, pivot=PointF(6.0, 5.0)),
    ):
        fresh = transformed_block(block, transform, Resample.ROTSPRITE)
        again = transformed_block(block, transform, Resample.ROTSPRITE, prepared=prepared)
        assert again.origin == fresh.origin
        assert np.array_equal(again.pixels, fresh.pixels)
        assert np.array_equal(again.mask, fresh.mask)


# ----------------------------------------------------------------------
# The frame's geometry
# ----------------------------------------------------------------------


def test_the_quad_traces_the_selection_boundary_not_its_pixel_centres():
    """The frame sits on the same edge the marching ants trace, so it is the
    rect's outer corners that transform, not the centres of its corner pixels."""
    quad = AffineTransform().applied_to_rect(Rect(2, 3, 4, 5))
    assert quad.top_left == PointF(2.0, 3.0)
    assert quad.bottom_right == PointF(6.0, 8.0)


def test_a_quarter_turn_moves_each_corner_to_the_next_one():
    quad = AffineTransform(
        angle=QUARTER_TURN, pivot=PointF(2.0, 3.0)
    ).applied_to_rect(Rect(0, 0, 4, 6))
    assert quad.top_left.x == pytest.approx(5.0)
    assert quad.top_left.y == pytest.approx(1.0)
    assert quad.bottom_right.x == pytest.approx(-1.0)
    assert quad.bottom_right.y == pytest.approx(5.0)


def test_corner_names_follow_the_selection_rather_than_the_screen():
    """A handle has to keep meaning the same corner of the region while the
    frame turns; if the names were re-derived from screen position, grabbing a
    corner would jump to a different one as the frame passed a quarter turn."""
    quad = AffineTransform(angle=math.pi, pivot=PointF(2.0, 3.0)).applied_to_rect(
        Rect(0, 0, 4, 6)
    )
    assert quad.top_left.x == pytest.approx(4.0)
    assert quad.top_left.y == pytest.approx(6.0)


def test_edge_midpoints_come_back_in_top_right_bottom_left_order():
    top, right, bottom, left = AffineTransform().applied_to_rect(
        Rect(0, 0, 4, 6)
    ).edge_midpoints
    assert (top.x, top.y) == (2.0, 0.0)
    assert (right.x, right.y) == (4.0, 3.0)
    assert (bottom.x, bottom.y) == (2.0, 6.0)
    assert (left.x, left.y) == (0.0, 3.0)


def test_the_rotation_grip_sits_a_stalk_beyond_the_top_edge():
    quad = AffineTransform().applied_to_rect(Rect(0, 0, 8, 6))
    grip = rotation_handle(quad, 4.0)
    assert grip.x == pytest.approx(4.0)
    assert grip.y == pytest.approx(-4.0)


def test_the_grip_follows_the_frame_round_rather_than_staying_above_it():
    """Pinned to screen-up it would end up *inside* the frame the moment the
    frame was rotated past a right angle."""
    quad = AffineTransform(
        angle=math.pi, pivot=PointF(4.0, 3.0)
    ).applied_to_rect(Rect(0, 0, 8, 6))
    grip = rotation_handle(quad, 4.0)
    assert grip.y == pytest.approx(10.0), "below the upside-down frame"


def test_the_grip_follows_a_flip_as_well_as_a_turn():
    """A negative scale mirrors the region, and the grip belongs to the region."""
    quad = AffineTransform(
        sy=-1.0, pivot=PointF(4.0, 3.0)
    ).applied_to_rect(Rect(0, 0, 8, 6))
    grip = rotation_handle(quad, 4.0)
    assert grip.y == pytest.approx(10.0)


def test_a_degenerate_quad_does_not_divide_by_zero():
    """Unreachable from a drag (the tool floors every extent at one pixel),
    but a quad arriving from anywhere else must not raise."""
    flat = Quad(
        PointF(0.0, 0.0), PointF(8.0, 0.0), PointF(8.0, 0.0), PointF(0.0, 0.0)
    )
    assert rotation_handle(flat, 4.0).y == pytest.approx(-4.0)


def test_the_bounding_rect_rounds_outward():
    quad = Quad(
        PointF(1.2, 2.7), PointF(5.9, 2.7), PointF(5.9, 8.1), PointF(1.2, 8.1)
    )
    assert quad.bounding_rect() == Rect(1, 2, 5, 7)


def test_an_empty_rect_transforms_to_an_empty_bbox():
    assert AffineTransform(dx=5.0).bbox_of(Rect(0, 0, 0, 0)) == Rect(0, 0, 0, 0)


# ----------------------------------------------------------------------
# The seams that are declared but not built
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "filter", [*INTERPOLATING, Resample.ROTSPRITE], ids=lambda member: member.value
)
def test_selection_coverage_refuses_rather_than_silently_using_nearest(filter):
    """Filtered coverage (a soft rim on a moved piece) is not built; asking
    for it must say so, not quietly hand back the nearest answer."""
    with pytest.raises(NotImplementedError, match="coverage"):
        resample_coverage(
            np.full((2, 2), 255, dtype=np.uint8),
            Rect(0, 0, 2, 2),
            AffineTransform(sx=2.0),
            Rect(0, 0, 4, 4),
            filter,
        )


def test_a_mask_that_does_not_match_its_rect_is_refused():
    with pytest.raises(ValueError, match="source rect"):
        resample_mask(
            np.ones((2, 3), dtype=bool),
            Rect(0, 0, 2, 2),
            AffineTransform(),
            Rect(0, 0, 2, 2),
        )


def test_the_matrix_round_trips_through_its_own_inverse():
    transform = AffineTransform(
        dx=3.5, dy=-2.25, sx=1.75, sy=0.5, angle=0.9, pivot=PointF(4.0, 5.0)
    )
    matrix = transform.matrix()
    there = matrix.applied_to(7.0, 11.0)
    back = matrix.inverse().applied_to(there.x, there.y)
    assert back.x == pytest.approx(7.0)
    assert back.y == pytest.approx(11.0)


def test_the_identity_skips_the_trigonometry_entirely():
    assert AffineTransform().matrix() == Matrix2x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    assert AffineTransform().is_identity
    assert not AffineTransform(angle=0.1).is_identity


# ----------------------------------------------------------------------
# The banded nearest gather
# ----------------------------------------------------------------------


def _unbanded_nearest(values, src, transform, dst):
    """The whole-rect gather the banded one replaced, kept as its reference."""
    row, column, inside = transform_module._source_indices(src, transform, dst)
    out = np.zeros((dst.h, dst.w) + values.shape[2:], dtype=values.dtype)
    out[inside] = values[row[inside], column[inside]]
    return out


_BANDED_SOURCE = Rect(3, 2, 29, 31)
_BANDED_TRANSFORMS = {
    "enlarge": AffineTransform(sx=2.6, sy=2.3, dx=1.0, pivot=PointF(3.0, 2.0)),
    "shrink": AffineTransform(sx=0.45, sy=0.37, dx=2.0, dy=1.0, pivot=PointF(3.0, 2.0)),
    # The only one that still builds coordinate grids: the others are
    # axis-aligned, and gather one axis at a time.
    "turned": AffineTransform(sx=1.4, sy=1.2, angle=0.4, pivot=PointF(3.0, 2.0)),
}


def _banded_values(kind: str) -> np.ndarray:
    rng = np.random.default_rng(11)
    shape = (_BANDED_SOURCE.h, _BANDED_SOURCE.w)
    if kind == "rgba":
        return rng.integers(0, 256, shape + (4,), dtype=np.uint8)
    if kind == "rgb":
        return rng.integers(0, 256, shape + (3,), dtype=np.uint8)
    if kind == "mask":
        return rng.random(shape) < 0.5
    return rng.integers(0, 256, shape, dtype=np.uint8)


def _banded_call(kind: str):
    if kind == "mask":
        return resample_mask
    if kind == "coverage":
        return resample_coverage
    return resample_pixels


# Controls: starting each band's row coordinates at `dst_rect.y` instead of
# `dst_rect.y + top` turned the turned cases red, and slicing a band's row
# indices from 0 instead of from `top` turned the axis-aligned ones red.
@pytest.mark.parametrize("kind", ["rgba", "indices", "mask", "coverage"])
@pytest.mark.parametrize("scale", sorted(_BANDED_TRANSFORMS))
def test_the_banded_nearest_gather_equals_the_whole_rect_one(monkeypatch, kind, scale):
    """Over at least three bands of three rows with a ragged last one, on a
    destination that starts below row 0 and reaches past the sourced cells."""
    transform = _BANDED_TRANSFORMS[scale]
    box = transform.bbox_of(_BANDED_SOURCE)
    dst = Rect(box.x - 2, box.y - 1, box.w + 3, box.h + 2)
    assert dst.y != 0 and dst.h % 3 != 0 and dst.h >= 9
    values = _banded_values(kind)
    expected = _unbanded_nearest(values, _BANDED_SOURCE, transform, dst)
    # Bands are counted from the reports: one per band, made by the calling
    # thread in band order, however the pool finishes them. The budget is
    # shared between the workers, so three rows each takes three rows apiece.
    recorder = RecordingProgress()
    monkeypatch.setattr(
        transform_module,
        "_BAND_BYTES",
        3 * dst.w * transform_module._GATHER_PIXEL_BYTES * bands_module.workers(),
    )

    out = _banded_call(kind)(values, _BANDED_SOURCE, transform, dst, progress=recorder)

    done = [0] + [call[0] for call in recorder.calls]
    bands = [after - before for before, after in zip(done, done[1:])]
    assert len(bands) >= 3 and bands[-1] < bands[0] == 3, bands
    assert out.dtype == expected.dtype
    np.testing.assert_array_equal(out, expected)


#: What `_banded_values` builds and `_banded_call` resamples, by name.
_NEAREST_KINDS = ["rgba", "indices", "mask", "coverage"]
_PIVOT = PointF(3.0, 2.0)
_CENTRE = PointF(17.5, 17.5)
#: Axis-aligned, so each gathers one axis at a time: flips, moves by a
#: fraction, and the two scales whose reciprocals float64 cannot hold, each
#: also nudged half a pixel so destination centres land on source cell edges.
_ALIGNED_TRANSFORMS = {
    "enlarge": _BANDED_TRANSFORMS["enlarge"],
    "shrink": _BANDED_TRANSFORMS["shrink"],
    "flip-x": AffineTransform(sx=-1.7, sy=1.2, pivot=_CENTRE),
    "flip-y": AffineTransform(sx=0.6, sy=-2.4, dy=0.25, pivot=_CENTRE),
    "flip-both": AffineTransform(sx=-1.0, sy=-1.0, dx=0.5, pivot=_CENTRE),
    "move": AffineTransform(dx=0.5, dy=-3.25),
    "third": AffineTransform(sx=1 / 3, sy=1 / 3, pivot=_PIVOT),
    "third-nudged": AffineTransform(sx=1 / 3, sy=1 / 3, dx=0.5, dy=0.5, pivot=_PIVOT),
    "12/37": AffineTransform(sx=12 / 37, sy=12 / 37, pivot=_PIVOT),
    "37/12-nudged": AffineTransform(sx=37 / 12, sy=37 / 12, dx=0.5, dy=0.5, pivot=_PIVOT),
    "wide-shrink": AffineTransform(sx=1 / 3, sy=37 / 12, pivot=_PIVOT),
    "tall-shrink": AffineTransform(sx=37 / 12, sy=1 / 3, pivot=_PIVOT),
}


def test_the_aligned_cases_take_both_gather_orders_and_no_cross_term():
    """Guard: the gather takes whichever axis shrinks harder first, so the
    cases below must include both, or one order goes untested."""
    inverses = [transform.inverse() for transform in _ALIGNED_TRANSFORMS.values()]
    assert all(inverse.b == 0.0 and inverse.d == 0.0 for inverse in inverses)
    orders = {abs(inverse.a) > abs(inverse.e) for inverse in inverses}
    assert orders == {True, False}


# Controls: `round` for `floor` on the column indices turned 36 of the 48
# cases red, and on the row indices 44: every case but the ones whose
# centres land on whole source coordinates on that axis, where the two agree.
# Dropping the `- first` that rebases a band's rows onto the source rows it
# read turned the two columns-first transforms red. Sending these transforms
# down the turned branch turned all 48 red at the spy.
@pytest.mark.parametrize("kind", _NEAREST_KINDS)
@pytest.mark.parametrize("name", sorted(_ALIGNED_TRANSFORMS))
def test_the_axis_aligned_gather_equals_the_whole_rect_one(monkeypatch, kind, name):
    """Against the gather over coordinate grids, which the axis-aligned
    branch never builds: the turned branch trims every band of grids it
    builds with `_columns_reached`, so a spy that never fires proves this
    took the other road. In three-row bands, on a destination that starts
    off the origin and reaches past the sourced cells."""
    transform = _ALIGNED_TRANSFORMS[name]
    box = transform.bbox_of(_BANDED_SOURCE)
    dst = Rect(box.x - 2, box.y - 1, box.w + 3, box.h + 2)
    assert (dst.x, dst.y) != (0, 0)
    values = _banded_values(kind)
    expected = _unbanded_nearest(values, _BANDED_SOURCE, transform, dst)
    grids = []
    real = transform_module._columns_reached
    monkeypatch.setattr(
        transform_module, "_columns_reached", lambda *a: grids.append(1) or real(*a)
    )
    monkeypatch.setattr(
        transform_module,
        "_BAND_BYTES",
        3 * dst.w * transform_module._GATHER_PIXEL_BYTES * bands_module.workers(),
    )

    out = _banded_call(kind)(values, _BANDED_SOURCE, transform, dst)

    assert not grids
    assert out.dtype == expected.dtype
    np.testing.assert_array_equal(out, expected)


def test_a_source_that_is_not_contiguous_gathers_the_same(monkeypatch):
    """A reversed, strided view is what a caller holding a flipped layer
    passes, and `np.take` would otherwise copy the whole of it per band."""
    transform = _ALIGNED_TRANSFORMS["enlarge"]
    dst = transform.bbox_of(_BANDED_SOURCE)
    wide = np.random.default_rng(5).integers(
        0, 256, (_BANDED_SOURCE.h, 2 * _BANDED_SOURCE.w, 4), dtype=np.uint8
    )
    view = wide[::-1, ::2]
    assert not view.flags.c_contiguous
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)

    out = resample_pixels(view, _BANDED_SOURCE, transform, dst)

    np.testing.assert_array_equal(out, _unbanded_nearest(view, _BANDED_SOURCE, transform, dst))


@pytest.mark.parametrize("name", ["enlarge", "turned"])
def test_a_mask_held_as_bytes_still_resamples_to_booleans(name):
    """The gather assigns into a boolean result, so a 0/1 byte mask casts on
    the way in, on both branches."""
    transform = _BANDED_TRANSFORMS[name]
    dst = transform.bbox_of(_BANDED_SOURCE)
    mask = _banded_values("mask")

    out = resample_mask(mask.astype(np.uint8) * 7, _BANDED_SOURCE, transform, dst)

    assert out.dtype == bool
    np.testing.assert_array_equal(out, resample_mask(mask, _BANDED_SOURCE, transform, dst))


#: Every 7.5 degrees round the circle but 0, which is axis-aligned, and the
#: Shift-snapped quarter turn, which is `6 * radians(15)` rather than `pi / 2`.
_TURNS = [math.radians(7.5 * step) for step in range(1, 48)] + [6 * math.radians(15)]
#: `(sx, sy, dx, dy)` under each turn: the two scales whose reciprocals
#: float64 cannot hold, where centres tie on cell edges at the right angles,
#: both flips, and moves by a fraction.
_TURNED_SCALES = {
    "third": (1 / 3, 1 / 3, 0.0, 0.0),
    "37/12-nudged": (37 / 12, 37 / 12, 0.5, 0.5),
    "flip-x": (-1.7, 1.2, 0.25, 0.0),
    "flip-y": (0.6, -2.4, 0.0, 0.25),
    "flip-both": (-1.0, -1.0, 0.5, -0.75),
}


def _turned_cases():
    """`(name, transform, dst)` over every scale and turn, each destination
    off the origin and wider than the bbox on every side."""
    for name, (sx, sy, dx, dy) in _TURNED_SCALES.items():
        for angle in _TURNS:
            transform = AffineTransform(sx=sx, sy=sy, dx=dx, dy=dy, angle=angle, pivot=_CENTRE)
            box = transform.bbox_of(_BANDED_SOURCE)
            dst = Rect(box.x - 2, box.y - 1, box.w + 3, box.h + 2)
            yield f"{name} at {math.degrees(angle)!r} degrees", transform, dst


def test_every_turned_case_takes_the_turned_branch():
    """Guard: a case with no cross term would gather one axis at a time and
    leave the turned branch untested."""
    for name, transform, dst in _turned_cases():
        inverse = transform.inverse()
        assert inverse.b != 0.0 or inverse.d != 0.0, name
        assert (dst.x, dst.y) != (0, 0), name


# Control: `round` for `floor` on the turned branch's column coordinates
# turned every kind red at every band size.
@pytest.mark.parametrize("bands", ["one-row", "three-row", "default"])
@pytest.mark.parametrize("kind", _NEAREST_KINDS + ["rgb"])
def test_the_turned_gather_equals_the_whole_rect_one(monkeypatch, pool_of, kind, bands):
    """Against the gather over whole-rect coordinate grids, over every scale
    and turn in `_turned_cases`, in one-row bands, three-row ones and the
    default, on a pool of two. "rgb" is a three-byte cell, which no unsigned
    type holds, so it is gathered as raw bytes."""
    pool_of(2)
    values = _banded_values(kind)
    if bands == "one-row":
        monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)
    for name, transform, dst in _turned_cases():
        if bands == "three-row":
            monkeypatch.setattr(transform_module, "_GATHER_BAND_PIXELS", 3 * dst.w)
        expected = _unbanded_nearest(values, _BANDED_SOURCE, transform, dst)

        out = _banded_call(kind)(values, _BANDED_SOURCE, transform, dst)

        assert out.dtype == expected.dtype
        np.testing.assert_array_equal(out, expected, err_msg=name)


# Control: dropping the pad and shrinking the unpadded extent by a column a
# side turned all three band heights red, and every turned gather case too.
@pytest.mark.parametrize("rows", [1, 3, 64])
def test_the_column_trim_never_leaves_out_a_sourced_cell(rows):
    """Every band's sourced cells, as the whole-rect gather finds them, lie
    within the columns `_columns_reached` gives that band, over every scale
    and turn in `_turned_cases`. And the trim does trim: across the sweep it
    leaves out columns the bands never needed."""
    trimmed = 0
    for name, transform, dst in _turned_cases():
        quad = transform.applied_to_rect(_BANDED_SOURCE)
        _row, _column, inside = transform_module._source_indices(
            _BANDED_SOURCE, transform, dst
        )
        for top in range(0, dst.h, rows):
            bottom = min(dst.h, top + rows)
            start, stop = transform_module._columns_reached(quad, dst, top, bottom)
            sourced = inside[top:bottom]
            assert not sourced[:, : max(start, 0)].any(), (name, top)
            assert not sourced[:, max(stop, start, 0) :].any(), (name, top)
            trimmed += dst.w - max(0, stop - start)
    assert trimmed > 0


def _distinct(values: np.ndarray) -> np.ndarray:
    """`values` with every cell changed, so two arrays of one kind differ."""
    return ~values if values.dtype == bool else 255 - values


# Control: writing the second pair through the first pair's `out` turned
# every case red.
@pytest.mark.parametrize("name", ["enlarge", "turned"])
@pytest.mark.parametrize("kinds", [("indices", "coverage"), ("rgba", "mask")])
def test_one_gather_of_two_arrays_equals_two_gathers_of_one(monkeypatch, kinds, name):
    """On both branches, in three-row bands: each array comes out as its own
    one-array gather gives it, and the sourced cells reported beside them
    are the whole-rect gather's."""
    transform = _BANDED_TRANSFORMS[name]
    box = transform.bbox_of(_BANDED_SOURCE)
    dst = Rect(box.x - 2, box.y - 1, box.w + 3, box.h + 2)
    first = _banded_values(kinds[0])
    second = _distinct(_banded_values(kinds[1]))
    expected = [
        _banded_call(kinds[0])(first, _BANDED_SOURCE, transform, dst),
        _banded_call(kinds[1])(second, _BANDED_SOURCE, transform, dst),
    ]
    outs = [np.zeros_like(one) for one in expected]
    inside = np.zeros((dst.h, dst.w), dtype=bool)
    monkeypatch.setattr(
        transform_module,
        "_BAND_BYTES",
        3 * dst.w * transform_module._GATHER_PIXEL_BYTES * bands_module.workers(),
    )
    monkeypatch.setattr(transform_module, "_GATHER_BAND_PIXELS", 3 * dst.w)

    transform_module._banded_gather(
        [(first, outs[0]), (second, outs[1])],
        _BANDED_SOURCE,
        transform,
        dst,
        RecordingProgress(),
        0,
        dst.h,
        inside_out=inside,
    )

    for out, want in zip(outs, expected, strict=True):
        assert out.dtype == want.dtype
        np.testing.assert_array_equal(out, want)
    np.testing.assert_array_equal(
        inside, transform_module._source_indices(_BANDED_SOURCE, transform, dst)[2]
    )


# Control: dropping the one-time `ascontiguousarray` copy turned both red,
# the cell view refusing each source rather than copying it per band.
@pytest.mark.parametrize("view", ["strided-channels", "reversed-columns"])
def test_a_source_that_is_not_contiguous_gathers_the_same_when_turned(monkeypatch, view):
    """The turned gather reads an RGBA cell as one 32-bit value, which needs
    the cell's four channels side by side and the cells in order: a strided
    channel axis has neither, a reversed column order lacks the second."""
    transform = _BANDED_TRANSFORMS["turned"]
    dst = transform.bbox_of(_BANDED_SOURCE)
    rng = np.random.default_rng(7)
    if view == "strided-channels":
        wide = rng.integers(0, 256, (_BANDED_SOURCE.h, _BANDED_SOURCE.w, 8), dtype=np.uint8)
        source = wide[..., ::2]
    else:
        whole = rng.integers(0, 256, (_BANDED_SOURCE.h, _BANDED_SOURCE.w, 4), dtype=np.uint8)
        source = whole[:, ::-1]
    assert not source.flags.c_contiguous
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)

    out = resample_pixels(source, _BANDED_SOURCE, transform, dst)

    np.testing.assert_array_equal(out, _unbanded_nearest(source, _BANDED_SOURCE, transform, dst))


# Control: capping the axis-aligned branch's bands as well turned it red.
def test_only_the_turned_gather_caps_its_bands_below_the_byte_rule(monkeypatch):
    """With a byte budget that allows one band, the turned gather still
    bands at `_GATHER_BAND_PIXELS`, and the axis-aligned one, which every
    resize takes, keeps the byte rule's single band."""
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1 << 40)
    values = _banded_values("rgba")

    def reported(name: str) -> tuple[Rect, list[int]]:
        transform = _BANDED_TRANSFORMS[name]
        dst = transform.bbox_of(_BANDED_SOURCE)
        monkeypatch.setattr(transform_module, "_GATHER_BAND_PIXELS", 3 * dst.w)
        recorder = RecordingProgress()
        resample_pixels(values, _BANDED_SOURCE, transform, dst, progress=recorder)
        done = [0] + [call[0] for call in recorder.calls]
        return dst, [after - before for before, after in zip(done, done[1:])]

    dst, turned = reported("turned")
    assert len(turned) >= 3 and set(turned[:-1]) == {3} and turned[-1] <= 3, turned
    assert sum(turned) == dst.h
    dst, aligned = reported("enlarge")
    assert dst.h > 3 and aligned == [dst.h]


_PIECE = Rect(3, 2, 17, 13)
_PIECE_TRANSFORMS = {
    # Sources every cell of its bbox, so an unmasked piece normalises to None.
    "double": AffineTransform(sx=2.0, sy=2.0, pivot=PointF(3.0, 2.0)),
    "scale": AffineTransform(sx=1.5, sy=1.3, dx=0.25, pivot=PointF(4.0, 3.0)),
    "rotate": AffineTransform(sx=1.2, sy=1.2, angle=0.4, pivot=PointF(11.5, 8.5)),
}


def _piece(kind: str, shape: str) -> PixelBlock:
    """A floating piece with no 0 anywhere in it, indexed ones over the
    transparent 5, so the zero fill cannot pass for a sourced cell. `shape`
    is "none", "lasso" (a blob and a one-pixel tail) or "coverage" (the same
    lasso, feathered)."""
    rng = np.random.default_rng(23)
    size = (_PIECE.h, _PIECE.w)
    rows, columns = np.mgrid[: _PIECE.h, : _PIECE.w]
    lasso = ((rows - 6) ** 2 + (columns - 8) ** 2 < 30) | (columns == rows + 4)
    extra = {}
    if kind == "indices":
        pixels = rng.integers(1, TRANSPARENT + 1, size, dtype=np.uint8)
        extra["palette"] = rotsprite_palette()
    else:
        pixels = rng.integers(1, 256, size + (4,), dtype=np.uint8)
    if shape != "none":
        extra["mask"] = lasso
    if shape == "coverage":
        feather = rng.integers(1, 256, size, dtype=np.uint8)
        extra["coverage"] = np.where(lasso, feather, 0).astype(np.uint8)
    return PixelBlock(
        pixels=pixels,
        kind=PixelKind.INDEX8 if kind == "indices" else PixelKind.RGBA8,
        origin=Point(_PIECE.x, _PIECE.y),
        **extra,
    )


def _piece_cases():
    """Every kind, shape, filter and transform a block can take: coverage is
    truecolour only, and indices refuse an interpolating filter."""
    for kind in ("rgba", "indices"):
        for shape in ("none", "lasso", "coverage"):
            for filter in (Resample.NEAREST, Resample.BILINEAR, Resample.LANCZOS3):
                if kind == "indices" and (shape == "coverage" or filter is not Resample.NEAREST):
                    continue
                for name in _PIECE_TRANSFORMS:
                    yield pytest.param(
                        kind, shape, filter, name, id=f"{kind}-{shape}-{filter.value}-{name}"
                    )


def _block_the_old_way(block: PixelBlock, transform, filter):
    """`(origin, pixels, mask, coverage)` from the three public resamplers,
    one gather each, the mask of an unmasked block from an all-True one."""
    src = block.rect
    dst = transform.bbox_of(src)
    pixels = resample_pixels(block.pixels, src, transform, dst, filter, block.mask)
    coverage = None
    if block.coverage is not None:
        coverage = resample_coverage(block.coverage, src, transform, dst)
        mask = coverage > 0
    else:
        whole = np.ones((src.h, src.w), dtype=bool) if block.mask is None else block.mask
        mask = resample_mask(whole, src, transform, dst)
    return dst.top_left, pixels, None if mask.all() else mask, coverage


# Control: handing an unmasked block an all-True mask in place of `inside`
# turned all 16 unmasked cases red but "double", which sources every cell;
# starting `inside` all-True turned the 4 rotated ones in one-row bands red.
@pytest.mark.parametrize("bands", ["default", "one-row"])
@pytest.mark.parametrize(("kind", "shape", "filter", "name"), list(_piece_cases()))
def test_a_transformed_block_equals_the_three_resamplers_it_replaced(
    monkeypatch, kind, shape, filter, name, bands
):
    """Pixels, mask and coverage, cell for cell, and the same normalisation:
    an all-True mask is None, a coverage block's mask is `coverage > 0`. A
    rotated indexed piece is False on every cell nothing was sourced from,
    and holds no index 0 under its mask."""
    block = _piece(kind, shape)
    transform = _PIECE_TRANSFORMS[name]
    origin, pixels, mask, coverage = _block_the_old_way(block, transform, filter)
    if name == "double":
        assert (mask is None) == (shape == "none")
    if bands == "one-row":
        monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)

    moved = transformed_block(block, transform, filter)

    assert moved.origin == origin
    assert moved.pixels.dtype == pixels.dtype
    np.testing.assert_array_equal(moved.pixels, pixels)
    for got, want in ((moved.mask, mask), (moved.coverage, coverage)):
        assert (got is None) == (want is None)
        if want is not None:
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)
    if kind == "indices" and name == "rotate":
        dst = transform.bbox_of(block.rect)
        inside = transform_module._source_indices(block.rect, transform, dst)[2]
        assert moved.mask is not None and not inside.all()
        assert not moved.mask[~inside].any()
        assert (moved.pixels[moved.mask] != 0).all()


# Control: restoring the second gather (the pixels through `resample_pixels`,
# then the mask or coverage on its own) turned every case red.
@pytest.mark.parametrize("shape", ["none", "lasso", "coverage"])
@pytest.mark.parametrize("name", sorted(_PIECE_TRANSFORMS))
def test_a_nearest_block_looks_each_band_up_once(monkeypatch, shape, name):
    """One gather call for the whole block, and on a rotation one column
    trim, so one lookup, per band of three rows."""
    block = _piece("rgba", shape)
    transform = _PIECE_TRANSFORMS[name]
    dst = transform.bbox_of(block.rect)
    gathers, lookups = [], []
    gather, reached = transform_module._banded_gather, transform_module._columns_reached
    monkeypatch.setattr(
        transform_module,
        "_banded_gather",
        lambda *a, **k: gathers.append(1) or gather(*a, **k),
    )
    monkeypatch.setattr(
        transform_module, "_columns_reached", lambda *a: lookups.append(1) or reached(*a)
    )
    monkeypatch.setattr(transform_module, "_GATHER_BAND_PIXELS", 3 * dst.w)

    transformed_block(block, transform)

    assert len(gathers) == 1
    if name == "rotate":
        assert len(lookups) == -(-dst.h // 3) >= 3
    else:
        assert not lookups


# ----------------------------------------------------------------------
# The band pool: every resize path gives the same bytes on it as off it
# ----------------------------------------------------------------------


@pytest.fixture
def pool_of(monkeypatch):
    """Set the resize band pool's worker count for this test, whatever the
    CPU affinity, so a 1-core runner cannot quietly run every case inline."""
    return lambda count: monkeypatch.setattr(bands_module, "workers", lambda: count)


@pytest.fixture
def pools_built(monkeypatch):
    """How many thread pools the resize bands have built so far: the spy
    that proves a pooled leg really left the calling thread."""
    built = []
    real = bands_module.ThreadPoolExecutor

    def counted(*args, **kwargs):
        built.append(kwargs.get("max_workers"))
        return real(*args, **kwargs)

    monkeypatch.setattr(bands_module, "ThreadPoolExecutor", counted)
    return built


def test_the_band_budget_is_shared_between_the_workers(monkeypatch, pool_of):
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 4000)
    pool_of(1)
    assert transform_module.band_rows(1000, 10) == 400
    pool_of(4)
    assert transform_module.band_rows(1000, 10) == 100
    assert transform_module.band_rows(30, 10) == 30
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)
    assert transform_module.band_rows(1000, 10) == 1


def test_a_fixed_cost_per_band_limits_the_bands_in_flight(monkeypatch, pool_of):
    """Each band past the first pays its fixed bytes out of the budget, no
    more run at once than fit in what one band alone would hold, and fewer
    when shorter bands would spend more reading those bytes than they gain."""
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 4000)
    pool_of(4)
    assert transform_module.bands_in_flight(10) == 4
    assert transform_module.bands_in_flight(100, 10) == 4
    assert transform_module.band_rows(1000, 100, 10) == 9
    # Four would fit, at two rows each: two at fifteen rows turn out more.
    assert transform_module.bands_in_flight(100, 1000) == 2
    assert transform_module.band_rows(1000, 100, 1000) == 15
    assert transform_module.bands_in_flight(1000, 1000) == 2
    assert transform_module.band_rows(1000, 1000, 1000) == 1
    assert transform_module.bands_in_flight(1000, 3000) == 1
    assert transform_module.band_rows(1000, 1000, 3000) == 4
    pool_of(1)
    assert transform_module.bands_in_flight(100, 1000) == 1


# Control: passing no reach to `_run_banded` ran four bands at once, each
# holding the kernel's whole reach, and peaked at 1.8 to 2 times one worker.
@pytest.mark.parametrize("filter", [Resample.LANCZOS3, Resample.BICUBIC], ids=lambda m: m.value)
def test_a_strong_shrink_on_the_pool_holds_no_more_than_one_worker_does(
    monkeypatch, pool_of, filter
):
    """1200 rows to 16: one destination row reads hundreds of source rows,
    far more than each further row adds, so that reach is most of a band.
    Sixteen rows, so a middle band's reach is not cut short by the image's
    edge on one worker and whole on four."""
    import tracemalloc

    rect = Rect(0, 0, 1200, 1200)
    pixels = np.random.default_rng(5).integers(0, 256, (rect.h, rect.w, 4), dtype=np.uint8)
    shrink = AffineTransform(sx=16 / 1200, sy=16 / 1200)
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 8 * 1024 * 1024)

    def peak(count: int) -> tuple[int, np.ndarray]:
        pool_of(count)
        tracemalloc.start()
        try:
            out = resample_pixels(pixels, rect, shrink, Rect(0, 0, 16, 16), filter)
            return tracemalloc.get_traced_memory()[1], out
        finally:
            tracemalloc.stop()

    alone, serial = peak(1)
    pooled_peak, pooled = peak(4)
    np.testing.assert_array_equal(pooled, serial)
    assert pooled_peak <= 1.15 * alone


#: Resize Image's own geometry: the source at the origin, scaled about it.
_RESIZE_SOURCE = Rect(0, 0, _BANDED_SOURCE.w, _BANDED_SOURCE.h)
#: `(sx, sy)` and the destination rect. Each ends on the resized image's
#: last row, so that row is sourced, and "above" also starts three rows
#: early, which gives the interpolating path bands with no sourced row.
_RESIZES = {
    "enlarge": ((75 / 29, 71 / 31), Rect(0, 0, 75, 71)),
    "shrink": ((13 / 29, 11 / 31), Rect(0, 0, 13, 11)),
    "above": ((40 / 29, 23 / 31), Rect(-2, -3, 42, 26)),
}
_RESIZE_PATHS =_NEAREST_KINDS + [member.value for member in INTERPOLATING]


def _resized(path: str, name: str, **progress) -> np.ndarray:
    """One resize path over `_RESIZE_SOURCE`: a nearest kind by name, or an
    interpolating filter by value, on RGBA."""
    (sx, sy), dst = _RESIZES[name]
    transform = AffineTransform(sx=sx, sy=sy)
    if path in _NEAREST_KINDS:
        values = _banded_values(path)
        return _banded_call(path)(values, _RESIZE_SOURCE, transform, dst, **progress)
    return resample_pixels(
        _banded_values("rgba"), _RESIZE_SOURCE, transform, dst, Resample(path), **progress
    )


# Control: ending the band list one row early (`range(0, height - 1, rows)`)
# dropped the last row from every one-row-band run and turned every case red.
@pytest.mark.parametrize("name", sorted(_RESIZES))
@pytest.mark.parametrize("path", _RESIZE_PATHS)
def test_a_resize_on_the_pool_equals_one_worker_and_one_band(
    monkeypatch, pool_of, pools_built, path, name
):
    """Three ways to the same bytes: one band, one-row bands on one worker,
    and one-row bands on the pool."""
    pool_of(2)
    whole = _resized(path, name)
    assert whole[-1].any(), "the last row must be sourced, or a dropped row hides"
    assert pools_built == [], "the default budget is one band here"

    # One-row bands by the rows, not by a budget of 1: a budget that small
    # allows an interpolating path one band in flight, and this wants two.
    monkeypatch.setattr(transform_module, "band_rows", lambda *sizes: 1)
    recorder = RecordingProgress()
    pooled = _resized(path, name, progress=recorder)
    assert pools_built == [2]
    pool_of(1)
    serial = _resized(path, name)
    assert pools_built == [2]

    assert pooled.dtype == serial.dtype == whole.dtype
    np.testing.assert_array_equal(serial, whole)
    np.testing.assert_array_equal(pooled, whole)
    assert [done for done, _total, _note in recorder.calls] == list(range(1, whole.shape[0] + 1))


# Control: a fallback built once outside the band, closing over a loop's
# `top` and `bottom`, read the last band's rows for every band; red.
@pytest.mark.parametrize("filter", INTERPOLATING, ids=lambda member: member.value)
def test_a_starved_pixel_takes_its_own_bands_nearest_sample_on_the_pool(
    monkeypatch, pool_of, pools_built, filter
):
    """Only the first three columns are in the mask, so every destination
    row has pixels whose taps all miss it. Those take their nearest source
    pixel, which is in a different source row for every band."""
    rect = Rect(0, 0, 12, 14)
    pixels = np.random.default_rng(31).integers(0, 256, (rect.h, rect.w, 4), dtype=np.uint8)
    mask = np.zeros((rect.h, rect.w), dtype=bool)
    mask[:, :3] = True
    doubled = AffineTransform(sx=2.0, sy=2.0)
    dst = Rect(0, 0, 24, 28)

    def run():
        return resample_pixels(pixels, rect, doubled, dst, filter, weights_mask=mask)

    pool_of(2)
    whole = run()
    monkeypatch.setattr(transform_module, "band_rows", lambda *sizes: 1)
    pooled = run()
    assert pools_built == [2]
    pool_of(1)
    serial = run()

    nearest = pixels[np.arange(dst.h) // 2][:, np.arange(dst.w) // 2]
    np.testing.assert_array_equal(pooled[:, 14:], nearest[:, 14:])
    np.testing.assert_array_equal(serial, whole)
    np.testing.assert_array_equal(pooled, whole)


#: Turned transforms for the interpolating path: an enlargement, and a shrink
#: on which Supersampling takes several sub-samples a pixel.
_TURNED_INTERPOLATIONS = {
    "enlarge": _BANDED_TRANSFORMS["turned"],
    "shrink": AffineTransform(sx=0.45, sy=0.37, dx=0.25, angle=1.1, pivot=_CENTRE),
}


def _beyond_the_bbox(transform: AffineTransform) -> Rect:
    """`transform`'s bbox of `_BANDED_SOURCE`, off the origin and wider on
    every side, so a band has unsourced columns to trim."""
    box = transform.bbox_of(_BANDED_SOURCE)
    return Rect(box.x - 2, box.y - 1, box.w + 3, box.h + 2)


# Control: dropping the pad and shrinking the unpadded extent by a column a
# side turned all 16 cases red. Dropping the pad alone left every one green,
# as it leaves the nearest gather's trim tests: no sourced cell sits in it here.
@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("name", sorted(_TURNED_INTERPOLATIONS))
@pytest.mark.parametrize("filter", INTERPOLATING, ids=lambda member: member.value)
def test_a_turned_interpolation_in_trimmed_bands_equals_one_untrimmed_band(
    monkeypatch, pool_of, pools_built, filter, name, masked
):
    """One-row bands on a pool of two, each trimmed to the columns the turned
    source reaches, against one band computed across the full width."""
    transform = _TURNED_INTERPOLATIONS[name]
    dst = _beyond_the_bbox(transform)
    pixels = _banded_values("rgba")
    mask = _banded_values("mask") if masked else None
    reached = transform_module._columns_reached
    pool_of(2)
    with monkeypatch.context() as untrimmed:
        untrimmed.setattr(transform_module, "_columns_reached", lambda q, rect, t, b: (0, rect.w))
        untrimmed.setattr(transform_module, "_BAND_BYTES", 1 << 40)
        whole = resample_pixels(pixels, _BANDED_SOURCE, transform, dst, filter, mask)
    assert pools_built == [], "one band, so nothing left the calling thread"
    assert whole[..., 3].any()

    spans = []

    def spied(*args):
        # Returned from a local, never `spans[-1]`: the other worker may append between.
        span = reached(*args)
        spans.append(span)
        return span

    monkeypatch.setattr(transform_module, "_columns_reached", spied)
    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)
    banded = resample_pixels(pixels, _BANDED_SOURCE, transform, dst, filter, mask)

    assert pools_built == [2]
    assert len(spans) == dst.h
    assert sum(max(0, stop - start) for start, stop in spans) < dst.h * dst.w
    np.testing.assert_array_equal(banded, whole)


# Control: running the turned path's bands with no report left it red.
def test_a_turned_lanczos_resample_reports_once_per_band_in_order(monkeypatch):
    """Monotonic, one report per band of three rows, ending at the total by
    default, or at the offset plus the rows when a caller gives both."""
    transform = _TURNED_INTERPOLATIONS["enlarge"]
    dst = _beyond_the_bbox(transform)
    assert dst.h % 3 != 0, "a ragged last band"
    monkeypatch.setattr(transform_module, "band_rows", lambda *sizes: 3)
    pixels = _banded_values("rgba")
    bottoms = [min(dst.h, top + 3) for top in range(0, dst.h, 3)]

    alone = RecordingProgress()
    resample_pixels(pixels, _BANDED_SOURCE, transform, dst, Resample.LANCZOS3, progress=alone)
    part = RecordingProgress()
    resample_pixels(
        pixels,
        _BANDED_SOURCE,
        transform,
        dst,
        Resample.LANCZOS3,
        progress=part,
        progress_offset=5,
        progress_total=dst.h + 9,
    )

    assert alone.calls == [(bottom, dst.h, "") for bottom in bottoms]
    assert part.calls == [(5 + bottom, dst.h + 9, "") for bottom in bottoms]


# Controls: handing the interpolating filter's mask gather the progress too
# turned Lanczos red, and not handing Nearest's gather it turned Nearest red.
@pytest.mark.parametrize(
    "filter", [Resample.NEAREST, Resample.LANCZOS3, Resample.ROTSPRITE], ids=lambda m: m.value
)
def test_a_turned_block_reports_its_pixel_pass_alone(monkeypatch, filter):
    """In the destination's rows, once per band of three, never going back:
    the mask gathered beside an interpolated piece does not report. RotSprite
    does not report at all."""
    block = _piece("rgba", "lasso")
    transform = _PIECE_TRANSFORMS["rotate"]
    dst = transform.bbox_of(block.rect)
    monkeypatch.setattr(transform_module, "band_rows", lambda *sizes: 3)
    monkeypatch.setattr(transform_module, "_GATHER_BAND_PIXELS", 3 * dst.w)
    recorder = RecordingProgress()

    transformed_block(block, transform, filter, progress=recorder)

    if filter is Resample.ROTSPRITE:
        assert recorder.calls == []
    else:
        bottoms = [min(dst.h, top + 3) for top in range(0, dst.h, 3)]
        assert recorder.calls == [(bottom, dst.h, "") for bottom in bottoms]


# ----------------------------------------------------------------------
# The rotated Lanczos weights: one shared `frac`, three trig calls
# ----------------------------------------------------------------------


def _float32_ulps(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    return np.abs(got.view(np.int32).astype(np.int64) - want.view(np.int32).astype(np.int64))


_PI_50 = decimal.Decimal("3.1415926535897932384626433832795028841971693993751")


def _sin_pi(x: decimal.Decimal) -> decimal.Decimal:
    """`sin(pi x)` to 50 digits: reduced exactly to `|x| <= 1/2` first, so
    no cancellation next to a nonzero integer, then a Taylor series."""
    whole = x.to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
    angle = (x - whole) * _PI_50
    term, total, n = angle, angle, 1
    while abs(term) > decimal.Decimal("1e-60"):
        term = -term * angle * angle / ((n + 1) * (n + 2))
        total += term
        n += 2
    return -total if whole % 2 else total


def _lanczos3_truth(frac: float, k: int) -> float:
    """`_lanczos3(frac - k)` evaluated in 50-digit decimal from the exact
    value of `frac`, as a portable oracle for where float64 `np.sinc` loses
    precision itself (`np.longdouble` is plain float64 on some platforms)."""
    with decimal.localcontext(decimal.Context(prec=50)):
        t = decimal.Decimal(frac) - k
        if t == 0:
            return 1.0
        if not -3 <= t < 3:
            return 0.0
        third = t / 3
        return float(_sin_pi(t) * _sin_pi(third) / (_PI_50 * t * _PI_50 * third))


# Controls: taking `sin(pi frac)` itself rather than mirroring it put five
# offsets 8 and 5 ulps off the truth at 1 - 1e-10 and 1 - 2e-10, offset 1 5
# and 4; dropping the zero guard gave NaN at 0 and at 1.0. Both red.
def test_the_fused_lanczos_taps_match_one_kernel_call_per_offset():
    """Each offset's float32 weight within an ulp of the reference where that
    is at least 1e-12, and within 1e-12 below it, never NaN. Over 2^20 random
    fractions the reference is `_lanczos3(frac - k)`. At the edges of 0..1 it
    is a 50-digit evaluation instead: there `np.sinc`'s argument sits next to
    a nonzero integer, and it is the side up to 8 ulps off."""
    rng = np.random.default_rng(143)
    edges = np.array(
        [
            0.0,
            1e-12,
            0.5,
            np.nextafter(1.0, 0.0),
            1 - 1e-9,
            1 - 2e-10,
            1 - 1e-10,
            1 - 1e-12,
            1.0,
        ]
    )
    for frac, oracle in ((rng.random(2**20), "kernel"), (edges, "decimal")):
        got = transform_module._lanczos3_taps(frac)
        assert len(got) == 6
        for k, weights in zip(range(-2, 4), got, strict=True):
            if oracle == "kernel":
                want = transform_module._lanczos3(frac - k).astype(np.float32)
            else:
                want = np.array([_lanczos3_truth(f, k) for f in frac], dtype=np.float32)
            assert weights.dtype == np.float32
            assert not np.isnan(weights).any(), k
            large = np.abs(want) >= 1e-12
            ulps = _float32_ulps(weights[large], want[large])
            assert ulps.max(initial=0) <= 1, (oracle, k, frac[large][ulps > 1])
            np.testing.assert_allclose(weights[~large], want[~large], rtol=0, atol=1e-12)


def _lanczos_piece(masked: bool) -> tuple[np.ndarray, Rect, np.ndarray | None]:
    rng = np.random.default_rng(1430)
    src = Rect(30, 20, 200, 200)
    pixels = rng.integers(0, 256, (src.h, src.w, 4), dtype=np.uint8)
    mask = None
    if masked:
        rows, columns = np.mgrid[: src.h, : src.w]
        mask = (rows - 100) ** 2 + (columns - 90) ** 2 < 80**2
    return pixels, src, mask


_LANCZOS_TURNS = {
    "1.3x at 20 degrees": AffineTransform(
        sx=1.3, sy=1.3, angle=math.radians(20.0), pivot=PointF(130.0, 120.0)
    ),
    "1.3x at 45 degrees": AffineTransform(
        sx=1.3, sy=1.3, angle=math.radians(45.0), pivot=PointF(130.0, 120.0)
    ),
    # Unscaled, so samples land on pixel centres: 1.3x never puts one there.
    "90 degrees": AffineTransform(angle=QUARTER_TURN, pivot=PointF(130.0, 120.0)),
}


# Controls: scaling `_lanczos3_taps`'s weights by 1 + 1e-3 turned the 20 and
# 45 degree cases red (at 90 the weights are 0 and 1, and renormalising
# cancels a uniform scale); moving the 90 degree pivot off the pixel grid,
# to (130.25, 120.5), turned its centre assertion red.
@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "lasso"])
@pytest.mark.parametrize("name", sorted(_LANCZOS_TURNS))
def test_a_turned_lanczos_piece_is_byte_identical_to_one_kernel_call_per_offset(
    monkeypatch, name, masked
):
    """The fused weights against the generic builder, the same rotated
    resample bytewise. The 90 degree turn takes the rotated path, since
    `cos(pi / 2)` is not zero, and proves the comparison reaches the pixel
    centres where the two builders' weights differ (exact zeros against
    `sin(k pi)` rounding)."""
    pixels, src, mask = _lanczos_piece(masked)
    transform = _LANCZOS_TURNS[name]
    assert not transform_module.resamples_by_axis(transform.inverse())
    dst = transform.bbox_of(src)
    nearest_centre = []
    fused = transform_module._lanczos3_taps

    def spied(frac, offsets=transform_module._LANCZOS3_OFFSETS):
        nearest_centre.append(float(np.minimum(frac, 1.0 - frac).min()))
        return fused(frac, offsets)

    monkeypatch.setattr(transform_module, "_lanczos3_taps", spied)
    got = resample_pixels(pixels, src, transform, dst, Resample.LANCZOS3, mask)
    seen = len(nearest_centre)
    assert seen > 0

    gather = transform_module._gather_taps
    generic = transform_module._kernel_taps(transform_module._lanczos3)
    monkeypatch.setattr(
        transform_module,
        "_gather_taps",
        lambda acc, surviving, source, x, y, _weights_for, reach, rect: gather(
            acc, surviving, source, x, y, generic, reach, rect
        ),
    )
    want = resample_pixels(pixels, src, transform, dst, Resample.LANCZOS3, mask)

    assert len(nearest_centre) == seen, "the generic run never reached the fused builder"
    assert want[..., 3].any()
    np.testing.assert_array_equal(got, want)
    if name == "90 degrees":
        assert min(nearest_centre) < 1e-9
