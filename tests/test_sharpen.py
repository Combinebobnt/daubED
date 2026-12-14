"""Sharpen: the alpha-weighted unsharp mask, its alpha option, and the
indexed refusal.

Qt-free, like `daubed.ops` itself: every test builds a plain `Document` and
drives `apply`/`availability` directly, never a window.

Verified by reverting the implementation and watching each control turn red,
not by reading it. The mutation each control catches is named beside it.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.ops import kernel as kernel_module
from daubed.ops import sharpen as sharpen_module
from daubed.ops.blur import gaussian_weights
from daubed.ops.kernel import EdgeBehaviour, tiled, unplaced
from daubed.ops.sharpen import (
    INDEXED_UNAVAILABLE_REASON,
    SharpenOperation,
    alpha_weighted_unsharp_kernel,
)
from tests.ops_fixtures import indexed_doc, rgba_doc
from tests.separable_reference import allocating_separable


def _doc_from(pixels: np.ndarray) -> Document:
    height, width = pixels.shape[:2]
    return Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels.copy(), name="L0")],
    )


def _direct_convolve_2d(window: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """A full 2-D neighbourhood sum in float, clamping at the array's own
    edges. Structurally nothing like `separable`'s two-pass shape, which is
    what makes it an independent cross-check rather than a restatement."""
    half = weights.size // 2
    height, width, channels = window.shape
    out = np.zeros((height, width, channels), dtype=np.float64)
    source = window.astype(np.float64)
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            weight = weights[dy + half] * weights[dx + half]
            rows = np.clip(np.arange(height) + dy, 0, height - 1)
            cols = np.clip(np.arange(width) + dx, 0, width - 1)
            out += weight * source[np.ix_(rows, cols)]
    return out


# ----------------------------------------------------------------------
# C2: the arithmetic oracle, on a fully opaque fixture where alpha
# weighting is the identity.
# ----------------------------------------------------------------------


def test_on_an_opaque_image_the_result_is_the_textbook_unsharp_mask():
    """Revert: drop the amount factor, or flip the sign of the difference."""
    rng = np.random.default_rng(5)
    pixels = np.zeros((24, 24, 4), dtype=np.uint8)
    pixels[:, :, :3] = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    pixels[:, :, 3] = 255

    radius, amount = 2, 1.5
    weights = gaussian_weights(radius)
    kernel = alpha_weighted_unsharp_kernel(weights, amount, False)
    got = kernel(pixels)

    original = pixels[:, :, :3].astype(np.float64)
    blurred = _direct_convolve_2d(pixels, weights)[:, :, :3]
    expected = np.floor(np.clip(original + amount * (original - blurred), 0, 255) + 0.5)

    np.testing.assert_array_equal(got[:, :, :3], expected.astype(np.uint8))
    np.testing.assert_array_equal(got[:, :, 3], pixels[:, :, 3])


# ----------------------------------------------------------------------
# C4: the control this algorithm exists for.
# ----------------------------------------------------------------------


def test_constant_colour_under_an_alpha_ramp_comes_back_exactly_unchanged():
    """**The difference between this plan and a one-line unsharp formula.**

    Revert: divide by the *original* alpha rather than by `convolve(alpha)`,
    that is, use the naive premultiplied unsharp. The result is then
    modulated by `alpha_sharp / alpha` and a colour ring appears along the
    ramp, manufactured out of a region that has exactly one colour in it.
    """
    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    pixels[:, :, 0] = 200
    pixels[:, :, 1] = 80
    pixels[:, :, 2] = 40
    pixels[:, :, 3] = np.linspace(0, 255, 16).astype(np.uint8)[None, :]
    doc = _doc_from(pixels)

    SharpenOperation().apply(doc, {"radius": 3, "amount": 300})
    after = doc.layers[0].pixels

    visible = pixels[:, :, 3] > 0
    np.testing.assert_array_equal(after[:, :, :3][visible], pixels[:, :, :3][visible])
    np.testing.assert_array_equal(after[:, :, 3], pixels[:, :, 3])


# ----------------------------------------------------------------------
# C3 and C7: transparency never contributes colour, and never loses its own
# ----------------------------------------------------------------------


def test_no_colour_bleeds_across_a_transparent_edge():
    """Transparent green beside opaque red: the red edge pixel's green stays
    0. Revert: convolve straight RGB instead of the alpha-weighted stack."""
    pixels = np.zeros((8, 8, 4), dtype=np.uint8)
    pixels[:, :4, 1] = 255  # green, fully transparent
    pixels[:, :4, 3] = 0
    pixels[:, 4:, 0] = 255  # red, fully opaque
    pixels[:, 4:, 3] = 255
    doc = _doc_from(pixels)

    SharpenOperation().apply(doc, {"radius": 2, "amount": 200})
    after = doc.layers[0].pixels

    assert after[:, 4, 1].max() == 0, "green from an invisible neighbour reached the edge"


def test_a_fully_transparent_pixel_keeps_its_hidden_rgb():
    """Revert: drop the `alpha > 0` guard on the write."""
    pixels = np.zeros((8, 8, 4), dtype=np.uint8)
    pixels[:, :, :3] = 123
    pixels[:, :, 3] = 255
    pixels[0, 0] = (17, 34, 51, 0)
    doc = _doc_from(pixels)

    SharpenOperation().apply(doc, {"radius": 2, "amount": 300})

    assert tuple(int(c) for c in doc.layers[0].pixels[0, 0]) == (17, 34, 51, 0)


def test_two_documents_differing_only_under_alpha_zero_sharpen_the_same_visibly():
    """The alpha weighting's other face: an invisible pixel carries no weight
    at all, so what colour it holds cannot change a visible neighbour."""
    base = np.zeros((8, 8, 4), dtype=np.uint8)
    base[:, :, :3] = 90
    base[:, 4:, :3] = 210
    base[:, :, 3] = 255
    base[0, :, 3] = 0

    first = base.copy()
    first[0, :, :3] = 255
    second = base.copy()
    second[0, :, :3] = 0

    doc_a, doc_b = _doc_from(first), _doc_from(second)
    SharpenOperation().apply(doc_a, {"radius": 2, "amount": 200})
    SharpenOperation().apply(doc_b, {"radius": 2, "amount": 200})

    np.testing.assert_array_equal(doc_a.layers[0].pixels[1:], doc_b.layers[0].pixels[1:])


# ----------------------------------------------------------------------
# C5: the alpha option
# ----------------------------------------------------------------------


def _alpha_ramp_doc() -> Document:
    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    pixels[:, :, :3] = 180
    pixels[:, :, 3] = np.linspace(0, 255, 16).astype(np.uint8)[None, :]
    return _doc_from(pixels)


def test_sharpen_alpha_off_leaves_the_alpha_channel_byte_identical():
    """Revert: ignore the flag and always write the sharpened alpha."""
    doc = _alpha_ramp_doc()
    before = doc.layers[0].pixels[:, :, 3].copy()

    SharpenOperation().apply(doc, {"radius": 3, "amount": 300, "sharpen_alpha": False})

    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, 3], before)


def test_sharpen_alpha_on_steepens_the_alpha_edge():
    """Revert: ignore the flag, and the two runs come out identical."""
    off = _alpha_ramp_doc()
    on = _alpha_ramp_doc()
    SharpenOperation().apply(off, {"radius": 3, "amount": 300, "sharpen_alpha": False})
    changed = SharpenOperation().apply(
        on, {"radius": 3, "amount": 300, "sharpen_alpha": True}
    )

    assert changed is True
    assert not np.array_equal(
        on.layers[0].pixels[:, :, 3], off.layers[0].pixels[:, :, 3]
    )
    # Steepened, not merely different: the ramp's own gradient grows.
    original = _alpha_ramp_doc().layers[0].pixels[:, :, 3].astype(np.int64)
    sharpened = on.layers[0].pixels[:, :, 3].astype(np.int64)
    assert np.abs(np.diff(sharpened[0])).max() > np.abs(np.diff(original[0])).max()


# ----------------------------------------------------------------------
# C6: the clip
# ----------------------------------------------------------------------


def test_an_overshooting_value_clips_to_255_rather_than_wrapping():
    """Revert: drop the `np.clip`, and 300 wraps to 44."""
    pixels = np.zeros((8, 8, 4), dtype=np.uint8)
    pixels[:, :, :3] = 40
    pixels[:, 4:, :3] = 250
    pixels[:, :, 3] = 255
    doc = _doc_from(pixels)

    SharpenOperation().apply(doc, {"radius": 3, "amount": 500})
    after = doc.layers[0].pixels[:, :, :3]

    assert after.max() == 255
    assert after[:, 4].max() >= 250, "the bright side of the edge overshot upward"
    assert after.min() == 0, "and the dark side undershot to the floor, not past it"


# ----------------------------------------------------------------------
# Structural set, ported from test_blur.py
# ----------------------------------------------------------------------


def test_sharpen_refuses_an_indexed_document_with_a_reason():
    """Revert: return `Availability(True)` unconditionally."""
    availability = SharpenOperation().availability(indexed_doc(w=16, h=16))

    assert availability.enabled is False
    assert availability.reason == INDEXED_UNAVAILABLE_REASON
    assert "palette" in availability.reason


def test_the_indexed_refusal_names_the_real_convert_to_truecolour_command():
    """The greyed item's tip sends the user to a command, so it has to name
    one that exists under that label. Revert: reword the reason without the
    command's name."""
    from daubed.ui.command_registry import by_id

    label = by_id()["palette-to-rgba"].label
    assert label == "Convert to Truecolour"
    assert f"Image > {label}" in INDEXED_UNAVAILABLE_REASON


@pytest.mark.parametrize("selected", [False, True])
def test_sharpen_is_available_on_truecolour_with_and_without_a_selection(selected):
    doc = rgba_doc(w=16, h=16)
    if selected:
        doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))

    assert SharpenOperation().availability(doc).enabled is True


def test_apply_routes_through_tiled_with_the_radius_clamp_and_tile(monkeypatch):
    """`EdgeBehaviour.CLAMP` is not a free choice: `separable` clamps
    internally, so any other edge makes a tiled run diverge from an untiled
    one. Revert: pass a different edge or tile."""
    import daubed.ops.sharpen as sharpen_module

    seen = {}
    real_tiled = sharpen_module.tiled

    def spy(kernel, *, radius, edge, tile):
        seen.update(radius=radius, edge=edge, tile=tile)
        return real_tiled(kernel, radius=radius, edge=edge, tile=tile)

    monkeypatch.setattr(sharpen_module, "tiled", spy)
    SharpenOperation().apply(rgba_doc(w=16, h=16), {"radius": 5})

    assert seen == {"radius": 5, "edge": EdgeBehaviour.CLAMP, "tile": 256}


def test_tiled_output_is_bit_identical_to_untiled():
    """Revert: a tile-local clamp instead of reading a real halo."""
    rng = np.random.default_rng(9)
    window = np.zeros((40, 40, 4), dtype=np.uint8)
    window[:, :, :3] = rng.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
    window[:, :, 3] = rng.integers(0, 256, size=(40, 40), dtype=np.uint8)

    kernel = alpha_weighted_unsharp_kernel(gaussian_weights(2), 1.0, False)
    direct = kernel(window)
    via_tiles = tiled(
        unplaced(kernel), radius=2, edge=EdgeBehaviour.CLAMP, tile=8
    )(window, Rect(0, 0, 40, 40))

    np.testing.assert_array_equal(via_tiles, direct)


def test_strip_path_matches_the_reference_across_strip_boundaries(monkeypatch):
    """`separable`'s row strips against the allocating oracle; the window is
    taller than a strip and has transparent rows.

    Revert: pair pass 2's tap `k` with `weights[size - 1 - k]`.
    """
    rng = np.random.default_rng(11)
    window = rng.integers(0, 256, size=(90, 61, 4), dtype=np.uint8)
    window[:12, :, 3] = 0
    window[50:53, :, 3] = 0
    monkeypatch.setattr(kernel_module, "_STRIP_BYTES", 16 * 61 * 4 * 8)
    weights = rng.uniform(0.0, 1.0, size=9)
    weights /= weights.sum()

    strips = alpha_weighted_unsharp_kernel(weights, 1.5, False)(window)
    monkeypatch.setattr(sharpen_module, "separable", allocating_separable)
    reference = alpha_weighted_unsharp_kernel(weights, 1.5, False)(window)

    assert strips.tobytes() == reference.tobytes()


def test_apply_records_exactly_one_snapshot_described_sharpen():
    doc = rgba_doc(w=16, h=16)
    layer = doc.layers[0]
    revision_before = layer.revision

    assert SharpenOperation().apply(doc, {"radius": 2}) is True

    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Sharpen"


def test_apply_with_no_values_uses_the_schema_defaults():
    doc = rgba_doc(w=16, h=16)
    assert SharpenOperation().apply(doc, {}) is True


def test_a_uniform_image_changes_nothing_and_records_no_history():
    pixels = np.zeros((8, 8, 4), dtype=np.uint8)
    pixels[:, :, :3] = 100
    pixels[:, :, 3] = 255
    doc = _doc_from(pixels)

    assert SharpenOperation().apply(doc, {"radius": 2, "amount": 300}) is False
    assert doc.history.undo_items() == ()


def test_amount_zero_changes_nothing_on_a_non_uniform_image_either():
    """A free control that Amount's floor of 0 buys: `apply_kernel` already
    declines to record a no-op, so a 0 % run is an identity rather than a
    slider position worth forbidding."""
    doc = rgba_doc(w=16, h=16)
    before = doc.layers[0].pixels.copy()

    assert SharpenOperation().apply(doc, {"radius": 4, "amount": 0}) is False

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


def test_a_selected_sharpen_matches_the_same_region_of_an_unselected_one():
    """The read window is grown past the write region, so a pixel just inside
    the selection edge reads the same neighbours an unselected run would.
    Revert: pass `radius=0` to `apply_kernel`."""
    rng = np.random.default_rng(4)
    pixels = np.zeros((32, 32, 4), dtype=np.uint8)
    pixels[:, :, :3] = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    pixels[:, :, 3] = 255

    whole = _doc_from(pixels)
    SharpenOperation().apply(whole, {"radius": 3, "amount": 200})
    expected = whole.layers[0].pixels

    partial = _doc_from(pixels)
    partial.selection = Selection.from_rect(Rect(8, 10, 12, 9))
    SharpenOperation().apply(partial, {"radius": 3, "amount": 200})
    after = partial.layers[0].pixels

    inside = (slice(10, 19), slice(8, 20))
    np.testing.assert_array_equal(after[inside], expected[inside])

    untouched = np.ones(after.shape[:2], dtype=bool)
    untouched[inside] = False
    np.testing.assert_array_equal(after[untouched], pixels[untouched])
