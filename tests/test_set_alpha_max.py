"""Set All Alpha to Max, and the `ops/alpha_space.py` seam it is built on.

Qt-free throughout, like `daubed.ops` itself: every test here builds a plain
`Document` and drives `apply`/`option_state` with a literal `dict`/`Document`,
never a window.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.selection import Selection
from daubed.ops.alpha_space import (
    SELECTION_ON_INDEXED_ALPHA_REASON,
    apply_alpha_transform,
    refuse_indexed_selection_for_alpha,
)
from daubed.ops.set_alpha_max import (
    INDEXED_INCLUDE_UNAVAILABLE_REASON,
    SetAlphaMaxOperation,
)
from tests.ops_fixtures import adversarial_palette, indexed_doc, rgba_doc

# ----------------------------------------------------------------------
# The seam
# ----------------------------------------------------------------------


def _raise_partials(alpha: np.ndarray) -> np.ndarray:
    return np.where(alpha > 0, np.uint8(255), alpha).astype(np.uint8)


def test_the_indexed_write_preserves_trns_length_rather_than_deriving_it():
    """Control A. `adversarial_palette` is chosen because preserving,
    deriving and padding to 256 all disagree on it (6, 5 and 256), so a
    derived implementation cannot pass this by coincidence."""
    document = indexed_doc(adversarial_palette())
    assert document.palette.trns_length == 6

    assert apply_alpha_transform(document, _raise_partials, description="X") is True

    assert document.palette.trns_length == 6
    assert len(document.palette) == 8


def test_the_indexed_write_raises_partials_and_leaves_the_hole_alone():
    document = indexed_doc(adversarial_palette())

    apply_alpha_transform(document, _raise_partials, description="X")

    alpha = document.palette.entries[:, 3]
    assert list(alpha) == [255, 255, 255, 255, 0, 255, 255, 255]


def test_the_indexed_write_never_touches_rgb():
    document = indexed_doc(adversarial_palette())
    before = np.array(document.palette.entries[:, :3], copy=True)

    apply_alpha_transform(document, _raise_partials, description="X")

    assert np.array_equal(document.palette.entries[:, :3], before)


def test_the_truecolour_write_honours_a_selection():
    """Control B. The plane outside the rect must be bit-identical, not
    merely "mostly unchanged": `rgba_doc` already contains some 255s, so
    "changed inside" alone would be a weaker claim than it looks."""
    document = rgba_doc(w=6, h=4)
    rect = Rect(1, 1, 3, 2)
    document.selection = Selection.from_rect(rect)
    before = np.array(document.layers[0].pixels[:, :, 3], copy=True)

    assert apply_alpha_transform(document, _raise_partials, description="X") is True

    after = document.layers[0].pixels[:, :, 3]
    mask = Selection.from_rect(rect).to_mask(document.size)
    inside_was_partial = mask & (before > 0)
    assert inside_was_partial.any()
    assert (after[inside_was_partial] == 255).all()
    assert np.array_equal(after[~mask], before[~mask])


def test_the_truecolour_write_never_touches_rgb():
    document = rgba_doc()
    before = np.array(document.layers[0].pixels[:, :, :3], copy=True)

    apply_alpha_transform(document, _raise_partials, description="X")

    assert np.array_equal(document.layers[0].pixels[:, :, :3], before)


def test_an_unchanged_alpha_column_records_nothing():
    """Control C, truecolour half."""
    document = rgba_doc()
    document.layers[0].pixels[:, :, 3] = 255

    assert apply_alpha_transform(document, _raise_partials, description="X") is False
    assert document.history.undo_items() == ()


def test_an_unchanged_palette_alpha_column_records_nothing():
    """Control C, indexed half, and it pins the *contract* rather than the
    in-module guard: `commands.set_palette` refuses an equal value downstream
    too, so this stays green with `_apply_indexed`'s own `array_equal` check
    deleted. Measured, not assumed. The guard is kept anyway, mirroring
    `palette_space._apply_indexed`, so no Palette is built for a no-op."""
    palette = adversarial_palette()
    entries = np.array(palette.entries, copy=True)
    entries[:, 3] = 255
    document = indexed_doc(type(palette)(entries=entries, trns_length=6))

    assert apply_alpha_transform(document, _raise_partials, description="X") is False
    assert document.history.undo_items() == ()


def test_an_empty_selection_records_nothing():
    document = rgba_doc()
    document.selection = Selection.from_rect(Rect(0, 0, 0, 0))

    assert apply_alpha_transform(document, _raise_partials, description="X") is False
    assert document.history.undo_items() == ()


def test_a_selection_on_an_indexed_document_is_refused_with_its_own_reason():
    document = indexed_doc()
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))

    refusal = refuse_indexed_selection_for_alpha(document)

    assert refusal.enabled is False
    assert refusal.reason == SELECTION_ON_INDEXED_ALPHA_REASON
    assert "transparency" in refusal.reason


def test_a_selection_on_a_truecolour_document_is_not_refused():
    document = rgba_doc()
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))

    assert refuse_indexed_selection_for_alpha(document).enabled is True


# ----------------------------------------------------------------------
# The operation
# ----------------------------------------------------------------------


def test_the_indexed_force_off_lives_in_apply_not_only_in_the_dialog():
    """Control D. A headless `apply` asking for the destructive mode on an
    indexed document must still leave the fully transparent entry alone; the
    dialog greying is a second layer over this, never the only one."""
    document = indexed_doc(adversarial_palette())

    changed = SetAlphaMaxOperation().apply(document, {"include_transparent": True})

    assert changed is True
    alpha = document.palette.entries[:, 3]
    assert alpha[4] == 0
    assert list(alpha[1:4]) == [255, 255, 255]


def test_the_default_leaves_fully_transparent_pixels_alone():
    """Control E."""
    document = rgba_doc()
    document.layers[0].pixels[0, 0, 3] = 0
    document.layers[0].pixels[1, 1, 3] = 7

    assert SetAlphaMaxOperation().apply(document, {}) is True

    alpha = document.layers[0].pixels[:, :, 3]
    assert alpha[0, 0] == 0
    assert alpha[1, 1] == 255
    assert (alpha[alpha != 0] == 255).all()


def _soft_edged():
    """Holes, a soft ramp and solid pixels together, like a sprite exported
    with anti-aliased edges."""
    document = rgba_doc(w=6, h=4)
    document.layers[0].pixels[:, :, 3] = np.array(
        [
            [0, 0, 40, 255, 90, 0],
            [0, 128, 255, 255, 200, 0],
            [0, 7, 255, 255, 255, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    return document


def test_one_undo_restores_the_soft_edge_exactly():
    """Revert: take `before` after writing the new alpha, in
    `alpha_space._apply_truecolour`'s unselected branch."""
    document = _soft_edged()
    before = np.array(document.layers[0].pixels, copy=True)

    assert SetAlphaMaxOperation().apply(document, {}) is True
    assert len(document.history.undo_items()) == 1
    assert document.history.undo_description == "Set All Alpha to Max"

    document.history.undo(document)

    np.testing.assert_array_equal(document.layers[0].pixels, before)


def test_a_second_run_over_the_hardened_edge_adds_no_history_item():
    """The holes are still there after the first run (the checkbox is off),
    so this is not the already-opaque case. Revert: drop the unselected
    branch's `array_equal` guard in `alpha_space._apply_truecolour`."""
    document = _soft_edged()
    assert SetAlphaMaxOperation().apply(document, {}) is True
    assert (document.layers[0].pixels[:, :, 3] == 0).any()

    assert SetAlphaMaxOperation().apply(document, {}) is False
    assert len(document.history.undo_items()) == 1


def test_include_transparent_fills_the_holes_on_a_truecolour_document():
    document = rgba_doc()
    document.layers[0].pixels[0, 0, 3] = 0

    assert (
        SetAlphaMaxOperation().apply(document, {"include_transparent": True}) is True
    )

    assert (document.layers[0].pixels[:, :, 3] == 255).all()


def test_option_state_greys_the_checkbox_per_document():
    """Control F, the option half. The display value is False as well as
    disabled: a greyed control still showing a stored True would be a widget
    that lies about what `apply` is going to do."""
    operation = SetAlphaMaxOperation()
    operation.set_option("include_transparent", True)

    indexed = operation.option_state("include_transparent", indexed_doc())
    assert indexed.enabled is False
    assert indexed.value is False
    assert indexed.reason == INDEXED_INCLUDE_UNAVAILABLE_REASON

    truecolour = operation.option_state("include_transparent", rgba_doc())
    assert truecolour.enabled is True
    assert truecolour.value is True


def test_option_state_takes_the_zero_document_path_without_raising():
    assert SetAlphaMaxOperation().option_state("include_transparent").enabled is True


def test_availability_is_refused_on_indexed_with_a_selection_only():
    """Control F, the availability half."""
    operation = SetAlphaMaxOperation()

    indexed = indexed_doc()
    assert operation.availability(indexed).enabled is True
    indexed.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    refused = operation.availability(indexed)
    assert refused.enabled is False
    assert refused.reason

    truecolour = rgba_doc()
    truecolour.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert operation.availability(truecolour).enabled is True


def test_an_already_opaque_document_records_no_history_item():
    document = rgba_doc()
    document.layers[0].pixels[:, :, 3] = 255

    assert SetAlphaMaxOperation().apply(document, {}) is False
    assert document.history.undo_items() == ()
