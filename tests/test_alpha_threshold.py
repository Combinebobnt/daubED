"""Alpha Threshold: the second consumer of the `ops/alpha_space.py` seam, and
the one that lowers alpha as well as raising it.

Qt-free throughout, like `daubed.ops` itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import convert
from daubed.core.geometry import Rect
from daubed.core.selection import Selection
from daubed.ops.alpha_threshold import (
    DEFAULT_THRESHOLD,
    AlphaThresholdOperation,
    threshold_alpha,
)
from tests.ops_fixtures import (
    adversarial_palette,
    half_feathered_selection,
    indexed_doc,
    rgba_doc,
)


def test_the_boundary_is_inclusive_at_the_threshold_itself():
    """The one off-by-one this operation can have. `>=` and `>` agree on
    every value but the threshold, so a fixture that never hits it exactly
    would pass under either."""
    alpha = np.array([126, 127, 128, 129], dtype=np.uint8)

    assert list(threshold_alpha(alpha, 128)) == [0, 0, 255, 255]


def test_it_lowers_alpha_as_well_as_raising_it():
    """The axis this differs from Set All Alpha to Max on."""
    alpha = np.array([0, 1, 200, 255], dtype=np.uint8)

    assert list(threshold_alpha(alpha, 201)) == [0, 0, 0, 255]


def test_the_output_holds_nothing_but_0_and_255():
    document = rgba_doc()

    AlphaThresholdOperation().apply(document, {"threshold": DEFAULT_THRESHOLD})

    assert set(np.unique(document.layers[0].pixels[:, :, 3])) <= {0, 255}


def test_it_never_touches_rgb_on_a_truecolour_document():
    document = rgba_doc()
    before = np.array(document.layers[0].pixels[:, :, :3], copy=True)

    AlphaThresholdOperation().apply(document, {"threshold": 100})

    assert np.array_equal(document.layers[0].pixels[:, :, :3], before)


def _soft_edged_round_trip(*soft_alphas: int):
    """An indexed sprite taken to truecolour, with soft alpha painted onto
    opaque palette colours: the art the threshold exists to make convertible.
    The transparent index is 4, and its RGB matches no other entry."""
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.history import commands
    from daubed.core.layer import Layer, PixelKind
    from daubed.core.palette import Palette

    entries = adversarial_palette().entries.copy()
    entries[:, 3] = 255
    entries[4] = (0, 0, 0, 0)
    palette = Palette(entries=entries, trns_length=6)
    indices = np.array([[0, 5, 6, 7], [7, 4, 5, 6]], dtype=np.uint8)
    document = Document(
        size=Size(4, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=indices, name="L0")],
        palette=palette,
    )
    commands.convert_to_rgba(document)
    soft = [(0, 1), (0, 2), (1, 3)]
    for (y, x), alpha in zip(soft, soft_alphas):
        document.layers[0].pixels[y, x, 3] = alpha
    document.layers[0].touch()
    return document


def test_thresholding_soft_alpha_up_to_opaque_lets_convert_to_indexed_succeed():
    """The half of "threshold, then Convert to Indexed" that works: partials
    at or above the cut become opaque palette colours again. Revert: make
    `threshold_alpha` return its input unchanged."""
    document = _soft_edged_round_trip(128, 200, 254)
    with pytest.raises(convert.ConversionRefused):
        convert.to_indexed(document)

    AlphaThresholdOperation().apply(document, {"threshold": 128})

    conversion = convert.to_indexed(document)
    expected = np.array([[0, 5, 6, 7], [7, 4, 5, 6]], dtype=np.uint8)
    np.testing.assert_array_equal(conversion.layers[0].pixels, expected)


def test_thresholding_soft_alpha_down_to_zero_lets_convert_to_indexed_succeed():
    document = _soft_edged_round_trip(90, 200, 40)
    AlphaThresholdOperation().apply(document, {"threshold": 128})
    assert set(np.unique(document.layers[0].pixels[:, :, 3])) <= {0, 255}

    convert.to_indexed(document)


def test_a_selection_narrows_the_truecolour_write():
    document = rgba_doc(w=6, h=4)
    rect = Rect(1, 1, 3, 2)
    document.selection = Selection.from_rect(rect)
    before = np.array(document.layers[0].pixels[:, :, 3], copy=True)

    assert AlphaThresholdOperation().apply(document, {"threshold": 128}) is True

    after = document.layers[0].pixels[:, :, 3]
    mask = Selection.from_rect(rect).to_mask(document.size)
    assert set(np.unique(after[mask])) <= {0, 255}
    assert np.array_equal(after[~mask], before[~mask])


def test_a_feathered_selection_blends_the_thresholded_alpha():
    """At partial coverage alpha lands between its old and thresholded value by
    coverage / 255, and RGB is untouched. Revert: keep the `to_mask` gather in
    `ops/alpha_space.py` when coverage is present."""
    values = {"threshold": 128}
    doc_full = rgba_doc(w=16, h=12)
    before = doc_full.layers[0].pixels.copy()
    AlphaThresholdOperation().apply(doc_full, values)
    full_a = doc_full.layers[0].pixels[:, :, 3].astype(np.float64)

    document = rgba_doc(w=16, h=12)
    selection = half_feathered_selection(Rect(3, 2, 10, 8))
    document.selection = selection
    assert AlphaThresholdOperation().apply(document, values) is True
    after = document.layers[0].pixels

    coverage = selection.filled_coverage_window(Rect(0, 0, 16, 12))
    t = coverage.astype(np.float64) / 255.0
    expected = before[:, :, 3] + (full_a - before[:, :, 3]) * t
    partial = (coverage > 0) & (coverage < 255)
    moved = partial & (np.abs(full_a - before[:, :, 3]) > 2)
    assert moved.sum() >= 4
    np.testing.assert_allclose(after[:, :, 3][partial], expected[partial], atol=1.0)
    np.testing.assert_array_equal(after[:, :, 3][coverage == 255], full_a[coverage == 255])
    np.testing.assert_array_equal(after[:, :, 3][coverage == 0], before[:, :, 3][coverage == 0])
    np.testing.assert_array_equal(after[:, :, :3], before[:, :, :3])


def test_the_indexed_write_preserves_trns_length_rather_than_deriving_it():
    """Same control as the seam's own, run through this operation: the
    threshold can take every entry to 0 or 255, which is exactly when a
    derived `trns_length` would disagree."""
    document = indexed_doc(adversarial_palette())

    assert AlphaThresholdOperation().apply(document, {"threshold": 128}) is True

    assert document.palette.trns_length == 6
    assert len(document.palette) == 8


def test_the_indexed_write_thresholds_the_palettes_alpha_column():
    """`adversarial_palette`'s alphas are 255, 64, 128, 192, 0, 255, 255,
    255, so a threshold of 128 keeps indices 2 and 3 and drops index 1."""
    document = indexed_doc(adversarial_palette())

    AlphaThresholdOperation().apply(document, {"threshold": 128})

    alpha = document.palette.entries[:, 3]
    assert list(alpha) == [255, 0, 255, 255, 0, 255, 255, 255]


def test_the_indexed_write_never_touches_rgb():
    document = indexed_doc(adversarial_palette())
    before = np.array(document.palette.entries[:, :3], copy=True)

    AlphaThresholdOperation().apply(document, {"threshold": 128})

    assert np.array_equal(document.palette.entries[:, :3], before)


def test_an_already_binary_document_records_no_history_item():
    document = rgba_doc()
    document.layers[0].pixels[:, :, 3] = 255
    document.layers[0].pixels[0, 0, 3] = 0

    assert AlphaThresholdOperation().apply(document, {"threshold": 128}) is False
    assert document.history.undo_items() == ()


def test_a_selection_on_an_indexed_document_is_refused():
    operation = AlphaThresholdOperation()
    document = indexed_doc()
    assert operation.availability(document).enabled is True

    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    refused = operation.availability(document)
    assert refused.enabled is False
    assert "transparency" in refused.reason


def test_a_selection_on_a_truecolour_document_is_not_refused():
    document = rgba_doc()
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))

    assert AlphaThresholdOperation().availability(document).enabled is True
