"""Gaussian Blur: `gaussian_weights`, the premultiply/unpremultiply trap, and
`BlurOperation`'s indexed-refusal and tiled-routing behaviour.

Qt-free, like `daubed.ops` itself: every test here builds a plain `Document`
and drives `apply`/`availability` directly, never a window.
"""

from __future__ import annotations

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.ops import blur as blur_module
from daubed.ops import kernel as kernel_module
from daubed.ops.blur import BlurOperation, gaussian_weights, premultiplied_blur_kernel
from daubed.ops.kernel import EdgeBehaviour, separable, tiled, unplaced
from tests.ops_fixtures import (
    assert_blended_through,
    half_feathered_selection,
    indexed_doc,
    opaque_rgba_doc,
    rgba_doc,
)
from tests.separable_reference import allocating_separable

# ----------------------------------------------------------------------
# gaussian_weights: shape, symmetry, normalisation
# ----------------------------------------------------------------------


def test_gaussian_weights_are_odd_length_symmetric_and_normalised():
    weights = gaussian_weights(3)
    assert weights.shape == (7,)
    np.testing.assert_allclose(weights.sum(), 1.0)
    np.testing.assert_allclose(weights, weights[::-1])
    assert weights[3] == weights.max()  # centre is the peak


def test_gaussian_weights_length_matches_two_radius_plus_one():
    for radius in (1, 2, 5, 10):
        assert gaussian_weights(radius).shape == (2 * radius + 1,)


# ----------------------------------------------------------------------
# Control: the separable two-pass blur equals a direct 2-D convolution of
# the same Gaussian.
#
# Verified by temporarily replacing `separable(weights)` in this test with a
# one-pass-only convolution (horizontal axis alone, mimicking "skip the
# second pass") and watching the assertion below fail: on this test's
# non-uniform random window, a vertical-blind blur disagrees with the
# reference in every row but the first.
# ----------------------------------------------------------------------


def _direct_convolve_2d(window: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """For each output pixel, sum `weights[dy] * weights[dx] *
    window[y+dy, x+dx]` over the full 2-D neighbourhood, in float, clamping
    at the array's own edges (matching `separable`'s pinned edge handling).
    No shortcuts, and structurally nothing like `separable`'s two-pass
    shape, which is what makes this an independent cross-check."""
    half = weights.size // 2
    height, width, channels = window.shape
    out = np.zeros((height, width, channels), dtype=np.float64)
    source = window.astype(np.float64)
    for y in range(height):
        for x in range(width):
            acc = np.zeros(channels, dtype=np.float64)
            for dy in range(-half, half + 1):
                sy = min(max(y + dy, 0), height - 1)
                wy = weights[dy + half]
                for dx in range(-half, half + 1):
                    sx = min(max(x + dx, 0), width - 1)
                    acc += wy * weights[dx + half] * source[sy, sx]
            out[y, x] = acc
    rounded = np.floor(out + 0.5)
    return np.clip(rounded, 0, 255).astype(window.dtype)


def test_separable_matches_a_direct_2d_convolution_of_the_same_gaussian():
    rng = np.random.default_rng(23)
    window = rng.integers(0, 256, size=(9, 9, 4), dtype=np.uint8)
    weights = gaussian_weights(2)  # radius 2, length 5

    fast = separable(weights)(window)
    reference = _direct_convolve_2d(window, weights)

    np.testing.assert_array_equal(fast, reference)


# ----------------------------------------------------------------------
# Control: a sprite whose transparent pixels carry non-black RGB blurs
# without tinting its visible edge.
#
# Verified by reverting `premultiplied_blur_kernel` to
# `def _kernel(window): return convolve(window)` (feeding the raw window
# straight into `separable`, skipping premultiply/unpremultiply) and
# watching this test fail: the transparent green side's colour bleeds into
# the opaque red side once the kernel's radius reaches across the boundary.
# ----------------------------------------------------------------------


def _half_transparent_green_half_opaque_red_doc(*, w=9, h=3, boundary=4) -> Document:
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :boundary] = (0, 255, 0, 0)  # fully transparent, but real green RGB
    pixels[:, boundary:] = (255, 0, 0, 255)  # fully opaque red
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def test_blur_does_not_tint_a_visible_edge_from_transparent_non_black_rgb():
    doc = _half_transparent_green_half_opaque_red_doc()
    changed = BlurOperation().apply(doc, {"radius": 2})
    assert changed is True
    pixels = doc.layers[0].pixels

    # Column 4 is the first opaque (red) column. Its radius-2 window reaches
    # into columns 2 and 3, which are fully transparent and carry green, not
    # black. Every pixel that actually contributes colour to a straight,
    # alpha-weighted average (columns 4, 5, 6, all identical opaque red) is
    # the same colour, so a correct premultiplied blur reproduces it exactly;
    # a straight blur would pull red down and green up from the invisible
    # neighbours.
    edge_pixel = pixels[1, 4]
    np.testing.assert_array_equal(edge_pixel[:3], (255, 0, 0))


# ----------------------------------------------------------------------
# Control: Gaussian Blur is greyed with a reason on an indexed document.
#
# Verified by temporarily changing `BlurOperation.availability` to
# `return Availability(True)` unconditionally and watching this test fail.
# ----------------------------------------------------------------------


def test_blur_is_refused_on_an_indexed_document():
    availability = BlurOperation().availability(indexed_doc())
    assert availability.enabled is False
    assert availability.reason  # names why, per A1's settled greying
    assert "palette" in availability.reason.lower()


def test_blur_is_available_on_a_truecolour_document_with_no_selection():
    assert BlurOperation().availability(rgba_doc()).enabled is True


def test_blur_is_available_on_a_truecolour_document_with_a_selection():
    """A selection narrows a blur exactly like a brush stroke, the same
    reasoning `MorphologyOperation`/`OutlineOperation` already settled for a
    pixel edit that invents no colour outside the read window."""
    doc = rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert BlurOperation().availability(doc).enabled is True


# ----------------------------------------------------------------------
# apply(): routes through tiled(...), records history, no-op detection
# ----------------------------------------------------------------------


def test_apply_routes_through_tiled_wrapped_by_apply_kernel(monkeypatch):
    from daubed.ops import blur as blur_module

    calls = []
    real_tiled = blur_module.tiled

    def _spy_tiled(kernel, *, radius, edge, tile=256):
        calls.append((radius, edge, tile))
        return real_tiled(kernel, radius=radius, edge=edge, tile=tile)

    monkeypatch.setattr(blur_module, "tiled", _spy_tiled)

    doc = rgba_doc()
    BlurOperation().apply(doc, {"radius": 2})

    assert calls == [(2, EdgeBehaviour.CLAMP, 256)]


def test_tiled_premultiplied_blur_is_bit_identical_to_untiled():
    """Every document elsewhere in this file is small enough that `tiled`
    (`tile=256`) only ever runs one tile, which proves `tiled` was *called*
    but not that premultiply/unpremultiply is correct *through* a real tile
    boundary and halo: unlike a plain `separable` kernel, this one does its
    own per-pixel premultiply/unpremultiply work inside the kernel, so it is
    not automatically the same kernel `test_kernel.py`'s own tiled-vs-untiled
    control already verified. A small `tile` here forces a real split, and
    real zero-alpha, non-black-RGB cells keep the premultiply step live at
    the tile seam rather than degenerating to a no-op."""
    rng = np.random.default_rng(29)
    array = rng.integers(0, 256, size=(14, 20, 4), dtype=np.uint8)
    array[::3, ::2, 3] = 0  # scattered fully-transparent cells, real RGB kept
    kernel = premultiplied_blur_kernel(gaussian_weights(2))

    direct = kernel(array)
    via_tiles = tiled(unplaced(kernel), radius=2, edge=EdgeBehaviour.CLAMP, tile=8)(
        array, Rect(0, 0, array.shape[1], array.shape[0])
    )

    np.testing.assert_array_equal(via_tiles, direct)


def test_strip_path_matches_the_reference_across_strip_boundaries(monkeypatch):
    """`separable`'s row strips against the allocating oracle; the window is
    taller than a strip and has transparent rows.

    Revert: pair pass 2's tap `k` with `weights[size - 1 - k]`.
    """
    rng = np.random.default_rng(13)
    array = rng.integers(0, 256, size=(90, 61, 4), dtype=np.uint8)
    array[:12, :, 3] = 0
    array[50:53, :, 3] = 0
    monkeypatch.setattr(kernel_module, "_STRIP_BYTES", 16 * 61 * 4 * 8)
    weights = rng.uniform(0.0, 1.0, size=9)
    weights /= weights.sum()

    strips = premultiplied_blur_kernel(weights)(array)
    monkeypatch.setattr(blur_module, "separable", allocating_separable)
    reference = premultiplied_blur_kernel(weights)(array)

    assert strips.tobytes() == reference.tobytes()


def test_apply_records_exactly_one_snapshot_with_touch_before_record():
    doc = rgba_doc()
    layer = doc.layers[0]
    revision_before = layer.revision
    changed = BlurOperation().apply(doc, {"radius": 1})
    assert changed is True
    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Gaussian Blur"


def test_missing_radius_defaults_to_the_schema_default():
    """A caller that omits "radius" gets the option's own default rather
    than a `KeyError`, the same contract every other operation's `apply`
    honours (`test_ops.py`'s brightness/contrast equivalent)."""
    doc = rgba_doc()
    changed = BlurOperation().apply(doc, {})
    assert changed is True  # rgba_doc's random pixels are not uniform


def test_blurring_a_uniform_image_changes_nothing_and_records_nothing():
    """A real, non-identity kernel (premultiply, convolve, unpremultiply)
    that still round-trips exactly on a uniform image: this is the
    round-trip precision the premultiply/unpremultiply pair has to hold, not
    merely a cheap no-op shortcut."""
    pixels = np.full((4, 6, 4), (10, 20, 30, 255), dtype=np.uint8)
    doc = Document(
        size=Size(6, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )
    changed = BlurOperation().apply(doc, {"radius": 3})
    assert changed is False
    assert doc.history.undo_items() == ()


# ----------------------------------------------------------------------
# A blur inside a selection reads unselected neighbours (the kernel's own
# mechanism via apply_kernel; a cheap integration-level sanity check with
# the real operation, not a re-derivation of test_kernel.py's control).
# ----------------------------------------------------------------------


def test_blur_inside_a_selection_matches_an_unselected_blur_of_the_same_region():
    doc_full = rgba_doc(w=10, h=8)
    baseline_pixels = doc_full.layers[0].pixels.copy()
    BlurOperation().apply(doc_full, {"radius": 1})
    unselected_result = doc_full.layers[0].pixels.copy()

    doc_sel = rgba_doc(w=10, h=8)
    np.testing.assert_array_equal(doc_sel.layers[0].pixels, baseline_pixels)
    interior = Rect(3, 3, 3, 2)  # strictly inside the 10x8 canvas
    doc_sel.selection = Selection.from_rect(interior)
    BlurOperation().apply(doc_sel, {"radius": 1})
    selected_result = doc_sel.layers[0].pixels

    np.testing.assert_array_equal(
        selected_result[interior.slices()], unselected_result[interior.slices()]
    )
    outside = np.ones((8, 10), dtype=bool)
    outside[interior.slices()] = False
    np.testing.assert_array_equal(selected_result[outside], baseline_pixels[outside])


def test_blur_under_a_feathered_selection_blends_by_coverage():
    """A pixel at 50% coverage lands halfway between its original and its
    fully-blurred value. Revert: restore `np.where` over `window()` in
    `ops/kernel.py`, which writes the 50% band at full strength."""
    doc_full = opaque_rgba_doc(w=16, h=12)
    before = doc_full.layers[0].pixels.copy()
    BlurOperation().apply(doc_full, {"radius": 2})
    full = doc_full.layers[0].pixels.copy()

    doc_sel = opaque_rgba_doc(w=16, h=12)
    selection = half_feathered_selection(Rect(3, 2, 10, 8))
    doc_sel.selection = selection
    assert BlurOperation().apply(doc_sel, {"radius": 2}) is True

    assert_blended_through(doc_sel.layers[0].pixels, before, full, selection)
