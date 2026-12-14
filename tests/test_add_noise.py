"""Add Noise: the per-pixel perturbation, on both document kinds.

**Every statistical control here runs at Intensity 100, and "perturbed" is
never defined as "changed".** `clamp_round` swallows any deviation under half
a level, so at the default Intensity 16 roughly 4% of gated truecolour pixels
come back byte-identical on all three channels at once, and on the eight-entry
adversarial palette `sigma_idx` is about 0.28, which rounds about 93% of gated
pixels to no change at all. A control phrased as "Coverage 50 changes half the
pixels" would therefore measure about 3.5% and be red on correct code. The
gate is compared against `coverage_mask` directly instead, and the intensity
is in each test's own name where it matters.

Fixtures are 64x64 rather than the builders' 8x6 default, since several
controls below are statistical and unperformable on a 48-pixel document.
`adversarial_palette` has eight entries, a partial-alpha ramp, and the
transparent index at 4 rather than 0.

Each control names the revert that reddens it. Every one was verified by
making that change and watching the test fail.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.noise import coverage_mask
from daubed.core.progress import NULL_PROGRESS, Cancelled, RecordingProgress
from daubed.core.selection import Selection
from daubed.ops.kernel import EdgeBehaviour, tiled
from daubed.ops.noise import (
    DEFAULT_SEED,
    INDEX_OPTION_UNAVAILABLE_REASON,
    SATURATION_OPTION_UNAVAILABLE_REASON,
    SEED_RANGE,
    AddNoiseOperation,
    _kernel_for,
    grain_sigma,
)
from tests.ops_fixtures import (
    assert_blended_through,
    half_feathered_selection,
    indexed_doc,
    rgba_doc,
)


def _indexed():
    return indexed_doc(w=64, h=64)


def _rgba():
    return rgba_doc(w=64, h=64)


def _flat_grey(value: int = 128, *, w: int = 64, h: int = 64, alpha: int = 255):
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :, :3] = value
    pixels[:, :, 3] = alpha
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _values(**over):
    base = {
        "intensity": 100,
        "saturation": 0,
        "coverage": 100,
        "seed": 3,
        "index_a": 0,
        "index_b": 7,
    }
    base.update(over)
    return base


def _apply(doc, values):
    return AddNoiseOperation().apply(doc, values, NULL_PROGRESS)


def test_the_grain_sigma_curve_is_gain_times_intensity_to_the_three_halves():
    assert grain_sigma(0) == 0.0
    assert grain_sigma(100) == pytest.approx(0.16 * 100 * 10.0)
    assert grain_sigma(16) == pytest.approx(0.16 * 16 * 4.0)


# ----------------------------------------------------------------------
# Anchoring: tiled equals untiled, selected equals the matching sub-window
# ----------------------------------------------------------------------


def test_a_tiled_render_is_bit_identical_to_an_untiled_one():
    """Revert: anchor the hash to each tile's own origin. This one control
    covers tiling and document-anchoring at once."""
    doc = _rgba()
    kernel = _kernel_for(doc, _values(saturation=100))
    rect = Rect(0, 0, 512, 512)
    rng = np.random.default_rng(17)
    window = rng.integers(0, 256, size=(512, 512, 4), dtype=np.uint8)

    direct = kernel(window, rect)
    via_tiles = tiled(kernel, radius=0, edge=EdgeBehaviour.CLAMP, tile=48)(window, rect)

    np.testing.assert_array_equal(via_tiles, direct)


@pytest.mark.parametrize("builder", [_indexed, _rgba])
def test_a_selected_render_matches_the_same_region_of_an_unselected_one(builder):
    """Revert: the same anchoring mistake, reached from the other direction."""
    whole = builder()
    _apply(whole, _values())
    expected = whole.layers[0].pixels

    partial = builder()
    before = partial.layers[0].pixels.copy()
    partial.selection = Selection.from_rect(Rect(12, 20, 25, 17))
    _apply(partial, _values())
    after = partial.layers[0].pixels

    inside = (slice(20, 37), slice(12, 37))
    np.testing.assert_array_equal(after[inside], expected[inside])

    untouched = np.ones(after.shape[:2], dtype=bool)
    untouched[inside] = False
    np.testing.assert_array_equal(after[untouched], before[untouched])


# ----------------------------------------------------------------------
# The two identity cases
# ----------------------------------------------------------------------


@pytest.mark.parametrize("builder", [_indexed, _rgba])
def test_intensity_zero_changes_nothing_and_records_no_history(builder):
    """Revert: widen `apply_kernel`'s `np.array_equal` no-op guard."""
    doc = builder()
    before = doc.layers[0].pixels.copy()

    assert _apply(doc, _values(intensity=0)) is False

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


@pytest.mark.parametrize("builder", [_indexed, _rgba])
def test_coverage_zero_is_the_identity(builder):
    """Revert: flip the comparison in the coverage gate."""
    doc = builder()
    before = doc.layers[0].pixels.copy()

    assert _apply(doc, _values(coverage=0)) is False

    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_the_gate_decides_exactly_which_pixels_may_change_at_intensity_100():
    """Every pixel the gate rejects is byte-identical; every pixel that does
    change was accepted by the gate. Compared against the gate rather than
    against "how many pixels moved", because "changed" is not the same
    question as "perturbed": rounding swallows any deviation under half a
    level.

    **The expected gate is rebuilt here from `ST_COVERAGE` rather than read
    back out of `coverage_mask`.** Calling the same helper the operation
    calls makes the stream number cancel out: hashing coverage on `ST_PIXEL`
    would move the operation and this test's expectation together and the
    control would pass on broken code. Revert: hash coverage on `ST_PIXEL`
    inside `coverage_mask`, correlating the gate with the grain.
    """
    from daubed.core.noise import ST_COVERAGE, hash32_grid, uniform

    doc = _flat_grey(128)
    _apply(doc, _values(coverage=50, intensity=100))
    changed = (doc.layers[0].pixels[:, :, :3] != 128).any(axis=2)

    xx = np.arange(64, dtype=np.int64)[None, :]
    yy = np.arange(64, dtype=np.int64)[:, None]
    gated = uniform(hash32_grid(xx, yy, 3, ST_COVERAGE)) < 0.5
    np.testing.assert_array_equal(gated, coverage_mask(xx, yy, 3, 50))

    assert not (changed & ~gated).any(), "a rejected pixel changed"
    # At intensity 100 on flat grey, nearly every accepted pixel clears half
    # a level, so the two sets are close without being required to be equal.
    assert (changed & gated).sum() > 0.9 * gated.sum()
    assert 0.4 < gated.mean() < 0.6


# ----------------------------------------------------------------------
# Truecolour: saturation, alpha, hidden colour
# ----------------------------------------------------------------------


def test_saturation_zero_moves_the_three_channels_together():
    """Revert: drop the mean-blend, so satF stops doing anything."""
    doc = _flat_grey(128)
    _apply(doc, _values(saturation=0, intensity=100))
    rgb = doc.layers[0].pixels[:, :, :3].astype(np.int64)

    np.testing.assert_array_equal(rgb[:, :, 0], rgb[:, :, 1])
    np.testing.assert_array_equal(rgb[:, :, 1], rgb[:, :, 2])


def test_saturation_one_hundred_decorrelates_the_channels():
    """Revert: drop the mean-blend, and the channels stay locked together."""
    doc = _flat_grey(128)
    _apply(doc, _values(saturation=100, intensity=100))
    rgb = doc.layers[0].pixels[:, :, :3].astype(np.float64)

    for first in range(3):
        for second in range(first + 1, 3):
            correlation = float(
                np.corrcoef(rgb[:, :, first].ravel(), rgb[:, :, second].ravel())[0, 1]
            )
            assert abs(correlation) < 0.1


def _mean_channel_spread(saturation: int) -> float:
    """Mean of max minus min channel per pixel on flat grey, at the default
    Intensity: how far apart the grain pushes the three channels."""
    doc = _flat_grey(128)
    _apply(doc, _values(saturation=saturation, intensity=16))
    rgb = doc.layers[0].pixels[:, :, :3].astype(np.float64)
    return float((rgb.max(axis=2) - rgb.min(axis=2)).mean())


def test_saturation_four_hundred_spreads_the_channels_past_one_hundred():
    """Above 100 the slider extrapolates away from the shared mean, measured
    17.5 at 100 against 70.0 at 400. Revert: clamp `sat_f` to 1.0."""
    assert _mean_channel_spread(0) == 0
    assert _mean_channel_spread(400) > 3 * _mean_channel_spread(100) > 0


@pytest.mark.parametrize("saturation", [0, 100, 400])
def test_alpha_is_byte_identical_whatever_the_settings(saturation):
    """Revert: add alpha to the perturbed channels."""
    doc = _rgba()
    before = doc.layers[0].pixels[:, :, 3].copy()
    _apply(doc, _values(saturation=saturation))

    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, 3], before)


def test_a_fully_transparent_pixel_keeps_its_hidden_rgb():
    """Revert: drop the `alpha == 0` passthrough.

    A transparent pixel's RGB is real content in this program, and the
    sibling Set All Alpha to Max is exactly what would later reveal anything
    written there.
    """
    doc = _flat_grey(200, alpha=0)
    before = doc.layers[0].pixels.copy()

    assert _apply(doc, _values()) is False
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_the_grain_at_fifty_percent_coverage_is_half_strength():
    """The source scales the grain by the selection's alpha, which the kernel
    seam's blend now delivers. Revert: gate on `window()` in `ops/kernel.py`."""
    values = _values(intensity=50)
    doc_full = _flat_grey(128)
    before = doc_full.layers[0].pixels.copy()
    _apply(doc_full, values)
    full = doc_full.layers[0].pixels.copy()

    doc_sel = _flat_grey(128)
    selection = half_feathered_selection(Rect(4, 4, 40, 30))
    doc_sel.selection = selection
    assert _apply(doc_sel, values) is True

    assert_blended_through(doc_sel.layers[0].pixels, before, full, selection)


def test_a_feathered_selection_over_transparency_records_nothing():
    """The passthrough above, through the soft band of a feather: the blend
    must not wipe the hidden RGB it was handed back unchanged. Revert: zero
    `out_rgb` where `blend_through`'s blended alpha is 0."""
    doc = _flat_grey(200, alpha=0)
    doc.selection = half_feathered_selection(Rect(4, 4, 40, 30))
    before = doc.layers[0].pixels.copy()

    assert _apply(doc, _values()) is False
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


def test_transparent_pixels_are_skipped_beside_opaque_ones():
    """The same control where the two kinds of pixel share one window, so a
    passthrough that only works on a wholly transparent image cannot pass."""
    doc = _flat_grey(200)
    doc.layers[0].pixels[:, :32, 3] = 0
    before = doc.layers[0].pixels.copy()

    assert _apply(doc, _values()) is True

    np.testing.assert_array_equal(doc.layers[0].pixels[:, :32], before[:, :32])
    assert (doc.layers[0].pixels[:, 32:, :3] != before[:, 32:, :3]).any()


def test_the_same_seed_is_byte_identical_and_a_different_seed_differs():
    """Revert: drop `seed` from the hash mix."""
    first = _rgba()
    _apply(first, _values(seed=11))
    same = _rgba()
    _apply(same, _values(seed=11))
    other = _rgba()
    _apply(other, _values(seed=12))

    np.testing.assert_array_equal(first.layers[0].pixels, same.layers[0].pixels)
    assert not np.array_equal(first.layers[0].pixels, other.layers[0].pixels)


def test_the_seed_is_an_exact_entry_that_drives_the_live_preview(qapp):
    from daubed.ui.operation_dialog import OperationDialog
    from daubed.ui.option_fields import OptionSliderField

    operation = AddNoiseOperation()
    operation.set_option("intensity", 100)
    document = _rgba()
    specs = []
    dialog = OperationDialog(operation, document, None, preview=specs.append)
    field = dialog._resettable["seed"][1]
    assert isinstance(field, OptionSliderField)
    assert (field.spin.minimum(), field.spin.maximum()) == SEED_RANGE
    # The field opens on this opening's drawn seed, not the stored one.
    assert field.value() == dialog.values()["seed"]
    field.setValue(14)

    window = Rect(0, 0, document.size.w, document.size.h)
    field.setValue(12)
    assert dialog.values()["seed"] == 12
    at_twelve = specs[-1].render(window)
    field.setValue(13)
    assert not np.array_equal(specs[-1].render(window), at_twelve)
    field.setValue(12)
    np.testing.assert_array_equal(specs[-1].render(window), at_twelve)
    field.setValue(SEED_RANGE[1])
    assert dialog.values()["seed"] == SEED_RANGE[1]
    # Editing in the dialog is not a change to the stored option until accepted.
    assert operation.options["seed"] == DEFAULT_SEED
    dialog.deleteLater()


@pytest.mark.parametrize("indexed", [False, True])
def test_dialog_hides_irrelevant_fields_and_retains_hidden_cell_values(qapp, indexed):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    from daubed.ui.operation_dialog import OperationDialog

    specs = []
    operation = AddNoiseOperation()
    dialog = OperationDialog(operation, _indexed() if indexed else _rgba(), preview=specs.append)
    dialog.show()
    qapp.processEvents()
    try:
        fields = {name: field for name, (_, field) in dialog._resettable.items()}
        tabs = dialog.tabs
        assert tabs.currentIndex() == 0 and not tabs.isTabEnabled(1)
        assert "Structure" in tabs.tabToolTip(1)
        assert fields["index_a"].isVisible() == indexed
        assert fields["index_b"].isVisible() == indexed
        assert fields["saturation"].isVisible() != indexed
        assert not fields["cell_min"].isVisible()
        assert len(specs) == 1

        mode = fields["cell_mode"]
        mode.setFocus()
        mode.setCurrentIndex(mode.findData("stretched"))
        assert tabs.currentIndex() == 0 and tabs.isTabEnabled(1)
        assert mode.hasFocus()
        assert len(specs) == 2
        tabs.setCurrentIndex(1)
        first, last = fields["cell_min"], fields["cell_max"]
        assert first.parentWidget() is last.parentWidget()
        assert first.accessibleName() != last.accessibleName()
        assert (first.minimum(), first.maximum(), last.minimum(), last.maximum()) == (2, 64, 2, 64)
        first.setFocus()
        QTest.keyClick(first, Qt.Key_Tab)
        assert last.hasFocus()
        first.setValue(42)
        last.setValue(9)
        fields["cell_stretch"].setValue(250)
        mode.setCurrentIndex(mode.findData("organic"))
        assert not fields["cell_stretch"].isVisible()
        mode.setCurrentIndex(mode.findData("stretched"))
        assert fields["cell_stretch"].isVisible() and fields["cell_stretch"].value() == 250
        mode.setCurrentIndex(mode.findData("off"))
        assert tabs.currentIndex() == 0 and not tabs.isTabEnabled(1)
        assert (dialog.values()["cell_min"], dialog.values()["cell_max"]) == (42, 9)

        count = len(specs)
        dialog._restore_defaults()
        assert len(specs) == count + 1
        assert dialog.values()["cell_stretch"] == 100
        assert (dialog.values()["cell_min"], dialog.values()["cell_max"]) == (6, 12)
        dialog.preview_box.setChecked(False)
        assert specs[-1] is None
        assert operation.option("cell_mode") == "off"
    finally:
        dialog.close()
        dialog.deleteLater()


@pytest.mark.parametrize("final", [False, True])
def test_cancelling_cell_noise_before_publish_keeps_the_pixels_and_redo(final):
    from threading import get_ident

    from daubed.core.geometry import Point
    from daubed.core.history import commands

    doc = _flat_grey(w=521, h=13)
    assert commands.set_offsets(doc, Point(17, -8))
    pending_redo = doc.history.undo(doc)
    assert pending_redo is not None
    layer = doc.active_layer
    pixels = layer.pixels.copy()
    revisions = doc.revision, layer.revision
    caller = get_ident()

    class Reporter(RecordingProgress):
        def report(self, done, total, note=""):
            assert get_ident() == caller
            super().report(done, total, note)
            if done == (total if final else 1):
                raise Cancelled

    progress = Reporter()
    values = _values(cell_mode="stretched", cell_min=2, cell_max=2, cell_stretch=10)
    with pytest.raises(Cancelled):
        AddNoiseOperation().apply(doc, values, progress)
    assert [done for done, _, _ in progress.calls] == ([0, 1, 2, 3, 4] if final else [0, 1])
    assert (doc.revision, layer.revision) == revisions
    np.testing.assert_array_equal(layer.pixels, pixels)
    assert doc.history.undo_items() == () and doc.history.redo_items() == (pending_redo,)

    assert _apply(doc, values)
    edited = layer.pixels.copy()
    assert np.any(edited != pixels)
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, edited)


def test_dialog_cancel_leaves_remembered_noise_values_and_the_layer_alone(window, monkeypatch):
    from PyQt5.QtWidgets import QDialog

    from daubed.ui.operation_dialog import OperationDialog

    doc = _flat_grey()
    window._adopt_document(doc, None, append=True)
    op = window._operation("noise")
    assert op.option("cell_mode") == "off"
    for name, value in (("cell_mode", "organic"), ("cell_max", 41), ("seed", 73)):
        op.set_option(name, value)
    before = op.options
    pixels = doc.active_layer.pixels.copy()
    seen = []

    def reject(dialog):
        seen.append(dialog.values())
        assert dialog.tabs.currentIndex() == 0 and dialog.tabs.isTabEnabled(1)
        assert dialog.values()["cell_mode"] == "organic" and dialog.values()["cell_max"] == 41
        assert dialog.values()["seed"] != 73
        dialog._restore_defaults()
        assert dialog.values()["cell_max"] == 12
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", reject)
    window.run_operation("noise")
    assert len(seen) == 1
    assert op.options == before and doc.history.undo_items() == ()
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)


def test_cancelled_noise_does_not_record_a_macro_step(window, monkeypatch):
    from contextlib import nullcontext

    from daubed.core.progress import CancelAfter
    from daubed.ui import progress as progress_ui

    doc = _flat_grey(w=521, h=13)
    window._adopt_document(doc, None, append=True)
    window.macro_recorder.start()
    pixels = doc.active_layer.pixels.copy()
    values = _values(cell_mode="organic")
    monkeypatch.setattr(progress_ui, "open_progress", lambda *_: nullcontext(CancelAfter(2)))
    assert not window._apply_operation("noise", values)
    assert not window.macro_recorder.steps and not doc.history.undo_items()
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    monkeypatch.setattr(progress_ui, "open_progress", lambda *_: nullcontext(NULL_PROGRESS))
    assert window._apply_operation("noise", values)
    (step,) = window.macro_recorder.steps
    assert step.operation == "noise" and step.values["cell_mode"] == "organic"


# ----------------------------------------------------------------------
# Indexed: the run is a membership test and a clamp, not a direction
# ----------------------------------------------------------------------


def _indexed_with(values: np.ndarray):
    doc = _indexed()
    doc.layers[0].pixels[:] = values
    return doc


def test_indexed_writes_only_indices_inside_the_run():
    """Revert: drop the in-run membership test."""
    doc = _indexed()
    _apply(doc, _values(index_a=2, index_b=5, intensity=100))
    before = indexed_doc(w=64, h=64).layers[0].pixels
    after = doc.layers[0].pixels

    moved = after != before
    assert moved.any()
    assert set(np.unique(after[moved]).tolist()) <= {2, 3, 4, 5}


def test_indexed_leaves_pixels_outside_the_run_byte_identical():
    """Revert: the same one, from the other direction."""
    doc = _indexed()
    before = doc.layers[0].pixels.copy()
    _apply(doc, _values(index_a=2, index_b=5, intensity=100))
    after = doc.layers[0].pixels

    outside = (before < 2) | (before > 5)
    np.testing.assert_array_equal(after[outside], before[outside])


def test_indexed_at_full_intensity_reaches_both_ends_and_nothing_beyond():
    """Revert: drop the clamp to the run bounds, letting it spill or wrap."""
    doc = _indexed_with(np.full((64, 64), 4, dtype=np.uint8))
    _apply(doc, _values(index_a=2, index_b=6, intensity=100))
    written = np.unique(doc.layers[0].pixels)

    assert written.min() == 2
    assert written.max() == 6


def test_a_run_spanning_the_transparent_index_jitters_pixels_onto_it():
    """The recorded choice Clouds also makes: the named run is taken as
    given, so jitter can land on the transparent index and punch a hole
    rather than quietly stepping over it. `adversarial_palette` puts that
    index at 4, inside 2..6. Revert: send any pixel jittered onto a
    zero-alpha entry back to its own index."""
    doc = _indexed_with(np.full((64, 64), 3, dtype=np.uint8))
    assert doc.palette.entries[4][3] == 0

    _apply(doc, _values(index_a=2, index_b=6, intensity=100))

    assert (doc.layers[0].pixels == 4).any()


def test_indexed_endpoints_are_a_set_not_a_direction():
    """Revert: use `a` and `b` unsorted as the clamp bounds, which makes a
    descending pair name an empty run."""
    forward = _indexed()
    _apply(forward, _values(index_a=2, index_b=6))
    backward = _indexed()
    _apply(backward, _values(index_a=6, index_b=2))

    np.testing.assert_array_equal(forward.layers[0].pixels, backward.layers[0].pixels)


def test_an_endpoint_beyond_the_palette_clamps():
    """Revert: drop the `len(palette) - 1` clamp, letting Add Noise write an
    index the palette cannot resolve."""
    doc = _indexed()
    assert len(doc.palette) == 8
    _apply(doc, _values(index_a=0, index_b=200, intensity=100))

    assert doc.layers[0].pixels.max() <= 7


def test_the_indexed_amplitude_is_rescaled_into_run_units():
    """One Intensity means the same proportion of the available range on a
    short run as on a 0..255 channel, which is why the default is close to
    inert on an eight-entry palette. Revert: map Intensity straight to run
    steps, and Intensity 16 jumps sixteen entries on an eight-entry run.
    """
    flat = _indexed_with(np.full((64, 64), 4, dtype=np.uint8))
    _apply(flat, _values(index_a=0, index_b=7, intensity=16))
    unchanged = (flat.layers[0].pixels == 4).mean()

    assert unchanged > 0.8, "the documented near-inert default on a short run"

    loud = _indexed_with(np.full((64, 64), 4, dtype=np.uint8))
    _apply(loud, _values(index_a=0, index_b=7, intensity=100))

    assert (loud.layers[0].pixels == 4).mean() < unchanged


def test_an_indexed_run_leaves_the_palette_and_save_bit_depth_untouched():
    """Revert: route through `convert.to_rgba`."""
    doc = _indexed()
    palette_before = doc.palette.entries.copy()
    depth_before = doc.save_bit_depth

    _apply(doc, _values())

    np.testing.assert_array_equal(doc.palette.entries, palette_before)
    assert doc.save_bit_depth == depth_before
    assert doc.layers[0].pixels.ndim == 2
    assert doc.layers[0].pixels.dtype == np.uint8


# ----------------------------------------------------------------------
# Options, availability and history
# ----------------------------------------------------------------------


def test_add_noise_is_enabled_on_an_indexed_document_with_a_selection():
    """Revert: add `refuse_indexed_selection` to `availability`."""
    doc = _indexed()
    doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))

    assert AddNoiseOperation().availability(doc).enabled is True


def test_the_index_pair_is_live_on_indexed_and_saturation_on_truecolour():
    """Revert: return the stored value from `option_state` instead of the
    effective one, or drop the override entirely."""
    op = AddNoiseOperation()
    indexed = _indexed()
    truecolour = _rgba()

    for name in ("index_a", "index_b"):
        assert op.option_state(name, indexed).enabled is True
        state = op.option_state(name, truecolour)
        assert state.enabled is False
        assert state.reason == INDEX_OPTION_UNAVAILABLE_REASON

    assert op.option_state("saturation", truecolour).enabled is True
    state = op.option_state("saturation", indexed)
    assert state.enabled is False
    assert state.reason == SATURATION_OPTION_UNAVAILABLE_REASON


def test_option_state_defers_to_the_base_with_no_document():
    op = AddNoiseOperation()
    for name in ("index_a", "saturation"):
        assert op.option_state(name, None).enabled is True


def test_apply_records_exactly_one_snapshot_described_add_noise():
    doc = _rgba()
    layer = doc.layers[0]
    revision_before = layer.revision

    assert _apply(doc, _values()) is True

    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Add Noise"


def test_apply_with_no_values_uses_the_schema_defaults():
    doc = _rgba()
    assert _apply(doc, {}) is True


def test_the_menu_row_replaced_the_placeholder_rather_than_joining_it(qapp, prompt):
    """`Add Noise...` must appear once, as a built operation, and the greyed
    `Add &Noise...` placeholder must be gone. Revert: leave the placeholder
    in `_add_unbuilt` and the menu carries both."""
    from daubed.ui import prompts
    from daubed.ui.main_window import MainWindow

    window = MainWindow()
    try:
        effects = None
        for action in window.menuBar().actions():
            if action.text() == "Effe&cts":
                effects = action.menu()
        # Walked, since the built row now sits in the Noise submenu.
        from tests.test_main_window import walk_actions

        labels = [a.text() for a in walk_actions(effects)]

        assert labels.count("Add Noise...") == 1
        assert "Add &Noise..." not in labels
    finally:
        prompt.answer = prompts.Decision.DISCARD
        window.close()
        window.deleteLater()


def test_the_menu_item_stays_live_when_a_selection_appears_on_an_indexed_document(
    qapp, prompt
):
    """The same `_after_stroke` sweep control Clouds carries, for the same
    reason and with the same caveat.

    The adjustments each check that "the menu item regreys after a real
    tool-driven rect-select drag". Add Noise is `Availability(True)`
    unconditionally, so it never greys and that check cannot be performed on
    it; the row is inherited from the adjustments, where it is real and
    is already covered by `test_main_window.py`. The property that *is* real
    here is the inverse: Add Noise must stay live when a selection appears on
    an indexed document, because a selection narrows a pixel edit exactly as
    it narrows a brush stroke.

    Revert: add `refuse_indexed_selection` to `availability`.
    """
    from daubed.ui import prompts
    from daubed.ui.main_window import MainWindow

    window = MainWindow()
    try:
        doc = _indexed()
        window._document = doc
        window._update_document_actions()
        action = window._operation_actions["noise"]
        assert action.isEnabled() is True, "nothing selected yet"

        doc.selection = Selection.from_rect(Rect(0, 0, 8, 8))
        window._after_stroke()

        assert action.isEnabled() is True
    finally:
        prompt.answer = prompts.Decision.DISCARD
        window.close()
        window.deleteLater()
