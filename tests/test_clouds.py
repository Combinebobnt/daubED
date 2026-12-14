"""Clouds: the generator's two render modes, on both document kinds.

Qt-free apart from the one menu-sweep control at the end, which needs a real
window to answer the question it asks.

**Fixtures are built at 64x64 and run at a small Scale on purpose.** The
`ops_fixtures` builders default to 8x6, and a 32 px base cell puts a document
that size entirely inside one lattice cell, spanning `x/32` in 0..0.25, which
smoothstep maps into 0..0.16. Every "both endpoints actually appear" control
below would then fail on correct code, for a reason with nothing to do with
the code.

Each control names the revert that reddens it; every one was verified by
making that change and watching the test fail, not by reading it.
"""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import pytest

from daubed.core.geometry import Rect, Size
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.ops.clouds import (
    COLOUR_OPTION_UNAVAILABLE_REASON,
    INDEX_OPTION_UNAVAILABLE_REASON,
    CloudsOperation,
    _kernel_for,
)
from daubed.ops.kernel import EdgeBehaviour, tiled
from tests.ops_fixtures import indexed_doc, rgba_doc


def _indexed(**over):
    doc = indexed_doc(w=64, h=64)
    for key, value in over.items():
        setattr(doc, key, value)
    return doc


def _rgba(**over):
    doc = rgba_doc(w=64, h=64)
    for key, value in over.items():
        setattr(doc, key, value)
    return doc


def _values(**over):
    base = {"scale": 8, "roughness": 50, "seed": 3, "render": "ramp", "tileable": False}
    base.update(over)
    return base


_LEGACY_RENDER_SHA256 = "78596b67eddaeca65aee972120aa496946544e0663f483c180903469af329c0a"


def test_clouds_without_basis_or_fractal_keeps_its_original_pixels():
    doc = _rgba()
    assert CloudsOperation().apply(doc, _values())
    assert sha256(doc.layers[0].pixels.tobytes()).hexdigest() == _LEGACY_RENDER_SHA256


_FRACTALS = ("fbm", "turbulence", "ridged")
_BASES = ("value", "perlin", "simplex", "cells", "cell_edges")
_FIELD_CASES = [
    (basis, fractal, tileable)
    for basis in _BASES
    for fractal in _FRACTALS
    for tileable in (False, True)
    if not (basis == "simplex" and tileable)
]


def test_an_old_clouds_macro_replays_the_pinned_value_fbm_render():
    from daubed.ops.macro import Macro, MacroStep, replay

    doc = _rgba()
    macro = Macro("old-clouds", "Old Clouds", (MacroStep("clouds", _values()),))
    result = replay(macro, doc)
    assert result.completed and result.applied == 1, result.reason
    assert sha256(doc.layers[0].pixels.tobytes()).hexdigest() == _LEGACY_RENDER_SHA256


# ----------------------------------------------------------------------
# Control: a tiled render is bit-identical to an untiled one.
#
# This one control covers both tiling and document-anchoring at once: a
# kernel that anchored the field to each tile's own origin would produce a
# different field per tile and disagree with the serial run immediately.
# ----------------------------------------------------------------------


@pytest.mark.parametrize("basis,fractal,tileable", _FIELD_CASES)
def test_a_tiled_render_is_bit_identical_to_an_untiled_one(basis, fractal, tileable):
    """Revert: anchor the field to each tile's own origin (that is, ignore
    the `rect` the placed kernel is handed)."""
    doc = _rgba()
    values = _values(scale=16, basis=basis, fractal=fractal, tileable=tileable)
    kernel = _kernel_for(doc, values)
    rect = Rect(0, 0, 512, 512)
    window = np.zeros((512, 512, 4), dtype=np.uint8)

    direct = kernel(window, rect)
    # 48, not 64: the document is 64 px wide, so a tileable field's period is
    # exactly 64 and every 64 px tile would start in phase. A tile size that
    # does not divide the period is what makes a per-tile anchoring mistake
    # visible in the tileable case at all.
    via_tiles = tiled(kernel, radius=0, edge=EdgeBehaviour.CLAMP, tile=48)(window, rect)

    np.testing.assert_array_equal(via_tiles, direct)


# ----------------------------------------------------------------------
# Control: a selected render equals the matching sub-window of an
# unselected one, and nothing outside the selection moves.
# ----------------------------------------------------------------------


@pytest.mark.parametrize("builder", [_indexed, _rgba])
def test_a_selected_render_matches_the_same_region_of_an_unselected_one(builder):
    """Revert: anchor the field to `rect`'s own origin instead of the
    document's, so the pattern shifts under a selection."""
    whole = builder()
    CloudsOperation().apply(whole, _values())
    expected = whole.layers[0].pixels

    partial = builder()
    before = partial.layers[0].pixels.copy()
    region = Rect(12, 20, 25, 17)
    partial.selection = Selection.from_rect(region)
    assert CloudsOperation().apply(partial, _values()) is True
    after = partial.layers[0].pixels

    inside = (slice(20, 37), slice(12, 37))
    np.testing.assert_array_equal(after[inside], expected[inside])

    untouched = np.ones(after.shape[:2], dtype=bool)
    untouched[inside] = False
    np.testing.assert_array_equal(after[untouched], before[untouched])


# ----------------------------------------------------------------------
# Controls: the indexed render modes
# ----------------------------------------------------------------------


def test_indexed_dither_writes_only_the_two_endpoints_and_both_appear():
    """Revert: an off-by-one in the Bayer threshold comparison, which drops
    one endpoint entirely."""
    doc = _indexed()
    assert CloudsOperation().apply(doc, _values(render="dither", index_a=1, index_b=6)) is True

    written = set(np.unique(doc.layers[0].pixels).tolist())
    assert written == {1, 6}


def test_indexed_ramp_stays_inside_the_run_and_hits_both_ends():
    """Revert: bucket the field into `abs(b - a)` steps instead of `+ 1`,
    which makes the far endpoint unreachable."""
    doc = _indexed()
    assert CloudsOperation().apply(doc, _values(index_a=1, index_b=6)) is True

    written = np.unique(doc.layers[0].pixels)
    assert written.min() == 1
    assert written.max() == 6
    assert set(written.tolist()) <= {1, 2, 3, 4, 5, 6}


def test_indexed_ramp_with_the_endpoints_swapped_is_the_mirror():
    """Revert: sort the endpoints before mapping, which loses the direction
    the user named them in."""
    forward = _indexed()
    CloudsOperation().apply(forward, _values(index_a=1, index_b=6))
    backward = _indexed()
    CloudsOperation().apply(backward, _values(index_a=6, index_b=1))

    # 1 <-> 6, 2 <-> 5, 3 <-> 4: reflecting one run through its own centre
    # gives the other exactly.
    mirrored = 7 - forward.layers[0].pixels.astype(np.int64)
    np.testing.assert_array_equal(backward.layers[0].pixels, mirrored.astype(np.uint8))


@pytest.mark.parametrize("render", ["ramp", "dither"])
def test_an_index_beyond_the_palette_clamps_rather_than_writing_an_illegal_one(render):
    """Revert: drop the `len(palette) - 1` clamp, letting Clouds write an
    index the palette cannot resolve."""
    doc = _indexed()
    assert len(doc.palette) == 8
    assert CloudsOperation().apply(doc, _values(render=render, index_a=0, index_b=200)) is True

    assert doc.layers[0].pixels.max() <= 7


def test_an_indexed_run_leaves_the_palette_and_save_bit_depth_untouched():
    """Revert: route through `convert.to_rgba`, which converts the document
    out from under the user rather than writing indices."""
    doc = _indexed()
    palette_before = doc.palette.entries.copy()
    trns_before = doc.palette.trns_length
    depth_before = doc.save_bit_depth

    CloudsOperation().apply(doc, _values(index_a=0, index_b=7))

    np.testing.assert_array_equal(doc.palette.entries, palette_before)
    assert doc.palette.trns_length == trns_before
    assert doc.save_bit_depth == depth_before
    assert doc.layers[0].pixels.dtype == np.uint8
    assert doc.layers[0].pixels.ndim == 2


def test_a_run_spanning_the_transparent_index_renders_holes_rather_than_stepping_over_it():
    """The recorded decision, pinned so a later "helpfully skip it" change
    has to argue with a test. `adversarial_palette` puts the transparent
    index at 4, inside the run 2..6."""
    doc = _indexed()
    assert doc.palette.entries[4][3] == 0
    CloudsOperation().apply(doc, _values(index_a=2, index_b=6))

    assert (doc.layers[0].pixels == 4).any()


# ----------------------------------------------------------------------
# Controls: the truecolour render modes
# ----------------------------------------------------------------------


def test_truecolour_dither_writes_only_the_two_endpoint_colours():
    doc = _rgba()
    a = (10, 20, 30, 255)
    b = (200, 210, 220, 255)
    CloudsOperation().apply(doc, _values(render="dither", colour_a=a, colour_b=b))

    pixels = doc.layers[0].pixels.reshape(-1, 4)
    seen = {tuple(int(c) for c in row) for row in np.unique(pixels, axis=0)}
    assert seen == {a, b}


def test_truecolour_ramp_to_a_zero_alpha_endpoint_is_a_real_alpha_gradient():
    """Revert: drop alpha from the lerp, so "one colour fading to nothing"
    comes out fully opaque."""
    doc = _rgba()
    CloudsOperation().apply(
        doc,
        _values(colour_a=(255, 0, 0, 255), colour_b=(255, 0, 0, 0)),
    )
    alpha = doc.layers[0].pixels[:, :, 3]

    assert alpha.min() < 32
    assert alpha.max() > 223
    # Not a two-level dither: a real ramp visits the middle of the range.
    assert ((alpha > 64) & (alpha < 192)).mean() > 0.1


def test_truecolour_ramp_endpoints_are_actually_reached():
    doc = _rgba()
    CloudsOperation().apply(doc, _values(colour_a=(0, 0, 0, 255), colour_b=(255, 255, 255, 255)))
    grey = doc.layers[0].pixels[:, :, 0]

    assert grey.min() == 0
    assert grey.max() == 255


# ----------------------------------------------------------------------
# Controls: options, availability and history
# ----------------------------------------------------------------------


def test_the_seed_decides_the_field_and_nothing_else_does():
    first = _rgba()
    CloudsOperation().apply(first, _values(seed=11))
    same = _rgba()
    CloudsOperation().apply(same, _values(seed=11))
    other = _rgba()
    CloudsOperation().apply(other, _values(seed=12))

    np.testing.assert_array_equal(first.layers[0].pixels, same.layers[0].pixels)
    assert not np.array_equal(first.layers[0].pixels, other.layers[0].pixels)


def _rendered_grey(**over) -> np.ndarray:
    """A black-to-white ramp render's red channel, as floats."""
    doc = _rgba()
    CloudsOperation().apply(doc, _values(**over))
    return doc.layers[0].pixels[:, :, 0].astype(np.float64)


@pytest.mark.parametrize("basis", _BASES[1:])
def test_noise_choice_changes_the_render_at_the_same_seed(basis):
    assert not np.array_equal(_rendered_grey(basis=basis), _rendered_grey(basis="value"))


@pytest.mark.parametrize("basis", _BASES)
@pytest.mark.parametrize("fractal", _FRACTALS[1:])
def test_fractal_choice_changes_the_render_at_the_same_seed(basis, fractal):
    assert not np.array_equal(
        _rendered_grey(basis=basis, fractal=fractal), _rendered_grey(basis=basis, fractal="fbm")
    )


def test_simplex_keeps_tileable_live_but_ignores_it_when_rendering():
    """Revert: let Simplex snap to the canvas's lattice period."""
    # Non-divisor scale so even snapping without wrapping changes the output.
    values = _values(basis="simplex", scale=27, tileable=True)
    operation = CloudsOperation()
    state = operation.option_state_at("tileable", values, _rgba())
    assert state.enabled and state.value is True
    assert "Simplex cannot wrap" in operation.find_option("tileable").tip
    tiled = _rendered_grey(basis="simplex", scale=27, tileable=True)
    untiled = _rendered_grey(basis="simplex", scale=27, tileable=False)
    np.testing.assert_array_equal(tiled, untiled)


def _busyness(grey: np.ndarray) -> float:
    """Mean absolute step between neighbours, both axes: how much fine
    detail a render carries."""
    return float(np.abs(np.diff(grey, axis=1)).mean() + np.abs(np.diff(grey, axis=0)).mean())


def test_a_smaller_scale_renders_a_busier_field():
    """Measured 52.6 at Scale 4 against 3.4 at Scale 128. Revert: read
    `scale` as `DEFAULT_SCALE` in `_kernel_for`, ignoring the option."""
    assert _busyness(_rendered_grey(scale=4)) > 4 * _busyness(_rendered_grey(scale=128))


def test_more_roughness_renders_a_busier_field():
    """Measured 43.4 at Roughness 100 against 6.4 at 0, at Scale 32. Revert:
    read `roughness` as `DEFAULT_ROUGHNESS` in `_kernel_for`."""
    rough = _busyness(_rendered_grey(scale=32, roughness=100))
    smooth = _busyness(_rendered_grey(scale=32, roughness=0))
    assert rough > 3 * smooth


@pytest.mark.parametrize("tileable", [False, True])
def test_only_a_tileable_render_wraps_without_a_seam(tileable):
    """The step across the canvas edge (last column to first, last row to
    first) against the mean step between neighbours inside. Measured at
    Scale 16: about 0.6x inside when tileable, over 6x when not. Revert: read
    `tileable` as `DEFAULT_TILEABLE` in `_kernel_for`."""
    grey = _rendered_grey(scale=16, tileable=tileable)
    across = np.abs(grey[:, 0] - grey[:, -1]).mean() + np.abs(grey[0] - grey[-1]).mean()
    inside = _busyness(grey)

    if tileable:
        assert across < 2 * inside
    else:
        assert across > 4 * inside


def test_a_tileable_render_shows_no_seam_between_tile_copies(qapp):
    """On screen, at 1:1 with the ring on: the pixels either side of a
    vertical and a horizontal seam are the tiled document's own, and the step
    across each is no bigger than a step inside the field. Both seams sit
    between two ghosts, clear of the outline drawn round the centre copy."""
    from PyQt5.QtCore import QPointF
    from PyQt5.QtGui import QImage

    from daubed.render.viewport import ZOOM_STEPS
    from daubed.ui.canvas_widget import CanvasWidget
    from tests.ops_fixtures import opaque_rgba_doc
    from tests.test_canvas_widget import VIEWPORT, render_to_image, tile_both

    doc = opaque_rgba_doc(w=64, h=64)
    CloudsOperation().apply(doc, _values(scale=16, tileable=True))
    canvas = CanvasWidget()
    canvas.resize(*VIEWPORT)
    canvas.show()
    qapp.processEvents()
    try:
        canvas.set_document(doc)
        tile_both(canvas)
        canvas.set_zoom_index(ZOOM_STEPS.index(1.0))
        canvas.center_on_image()
        qapp.processEvents()
        image = render_to_image(canvas).convertToFormat(QImage.Format_RGBA8888)
        origin = canvas.mapFromScene(QPointF(0.0, 0.0))
    finally:
        canvas.hide()
        canvas.deleteLater()
    ptr = image.constBits()
    ptr.setsize(image.byteCount())
    shown = np.frombuffer(ptr, np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)
    tiled = np.tile(doc.layers[0].pixels[..., :3], (3, 3, 1)).astype(int)
    ox, oy = origin.x(), origin.y()

    # Scene x in [-4, 4) at y in [-60, -4), and y in [-4, 4) at x in [-60, -4).
    vertical = shown[oy - 60 : oy - 4, ox - 4 : ox + 4, :3].astype(int)
    horizontal = shown[oy - 4 : oy + 4, ox - 60 : ox - 4, :3].astype(int)
    assert np.abs(vertical - tiled[4:60, 60:68]).max() <= 1
    assert np.abs(horizontal - tiled[60:68, 4:60]).max() <= 1
    inside = _busyness(vertical[:, :4, 0].astype(float)) + _busyness(
        horizontal[:4, :, 0].astype(float)
    )
    across = (
        np.abs(vertical[:, 3] - vertical[:, 4]).mean()
        + np.abs(horizontal[3] - horizontal[4]).mean()
    )
    assert across < 2 * inside


def test_clouds_is_enabled_on_an_indexed_document_with_a_selection():
    """Revert: add `refuse_indexed_selection` to `availability`.

    A generator writes pixels, so a selection narrows it exactly as it
    narrows a brush stroke. That helper answers a different question (a
    whole-palette edit a selection cannot narrow) and must not be used here.
    """
    doc = _indexed()
    doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))

    assert CloudsOperation().availability(doc).enabled is True


def test_the_index_pair_is_live_on_indexed_and_the_colour_pair_on_truecolour():
    """Revert: return the stored value from `option_state` instead of the
    effective one, or drop the override entirely."""
    op = CloudsOperation()
    indexed = _indexed()
    truecolour = _rgba()

    for name in ("index_a", "index_b"):
        assert op.option_state(name, indexed).enabled is True
        state = op.option_state(name, truecolour)
        assert state.enabled is False
        assert state.reason == INDEX_OPTION_UNAVAILABLE_REASON
    for name in ("colour_a", "colour_b"):
        assert op.option_state(name, truecolour).enabled is True
        state = op.option_state(name, indexed)
        assert state.enabled is False
        assert state.reason == COLOUR_OPTION_UNAVAILABLE_REASON


def test_option_state_defers_to_the_base_with_no_document():
    op = CloudsOperation()
    for name in ("index_a", "colour_a"):
        assert op.option_state(name, None).enabled is True


def test_apply_records_exactly_one_snapshot_described_clouds():
    doc = _rgba()
    layer = doc.layers[0]
    revision_before = layer.revision

    assert CloudsOperation().apply(doc, _values()) is True

    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Clouds"


def test_regenerating_the_same_field_records_nothing():
    """Revert: widen `apply_kernel`'s `np.array_equal` no-op guard."""
    doc = _rgba()
    assert CloudsOperation().apply(doc, _values()) is True
    items_after_first = len(doc.history.undo_items())

    assert CloudsOperation().apply(doc, _values()) is False
    assert len(doc.history.undo_items()) == items_after_first


def test_apply_with_no_values_uses_the_schema_defaults():
    doc = _indexed()
    assert CloudsOperation().apply(doc, {}) is True


def test_a_single_entry_palette_still_renders_one_legal_index():
    """A run of length one: `abs(b - a) + 1` is 1, so every bucket is 0 and
    the whole fill is that index. The `steps - 1` clamp is what stops the
    field's exact 1.0 falling off the end of the run."""
    entries = np.array([[5, 6, 7, 255]], dtype=np.uint8)
    doc = _indexed(palette=Palette(entries=entries, trns_length=1))
    doc.layers[0].pixels[:] = 0

    CloudsOperation().apply(doc, _values(index_a=0, index_b=0))
    assert set(np.unique(doc.layers[0].pixels).tolist()) == {0}


# ----------------------------------------------------------------------
# Control: the menu-sweep wiring, through `_after_stroke`.
#
# The adjustments each check that "the menu item regreys after a real
# tool-driven rect-select drag". Clouds is `Availability(True)`
# unconditionally, so it never greys and that check cannot be performed on
# it. The property that *is* real, and that this checks
# through the same sweep, is the opposite one: Clouds must stay live when a
# selection appears on an indexed document. `_after_stroke` is the path a
# rect-select drag commits through, and it is the path that once left the menu items stale.
# ----------------------------------------------------------------------


def test_the_menu_item_stays_live_when_a_selection_appears_on_an_indexed_document(
    qapp, prompt
):
    """Revert: add `refuse_indexed_selection` to `availability`, and the
    action greys the moment a selection is committed."""
    from daubed.ui.main_window import MainWindow

    window = MainWindow()
    try:
        doc = _indexed()
        window._document = doc
        window._update_document_actions()
        action = window._operation_actions["clouds"]
        assert action.isEnabled() is True, "nothing selected yet"

        doc.selection = Selection.from_rect(Rect(0, 0, 8, 8))
        window._after_stroke()

        assert action.isEnabled() is True
    finally:
        from daubed.ui import prompts

        prompt.answer = prompts.Decision.DISCARD
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("basis,fractal,tileable", _FIELD_CASES)
@pytest.mark.parametrize("step", [2, 3, 8])
def test_a_stepped_field_is_the_stride_of_the_full_one(step, basis, fractal, tileable):
    from daubed.core.noise import cloud_field

    rect, size = Rect(7, 5, 91, 83), Size(120, 100)
    values = dict(scale=16, roughness=50, seed=9, basis=basis, fractal=fractal, tileable=tileable)
    assert np.array_equal(
        cloud_field(rect, size, step=step, **values),
        cloud_field(rect, size, **values)[::step, ::step],
    )
