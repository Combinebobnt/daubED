"""Smart Fill: `ops/smart_fill.py`, the document-shaped wrapper around
`core/inpaint.py`.

The algorithm's own properties (reconstruction, determinism, chunking, the
palette traps) are pinned in `test_inpaint.py`. What is pinned here is what
the operation adds: which pixels are the hole and which the source, what a
truecolour match is scored on, the sample band each Sample from builds and how
each mode reaches the core, the search radius raised to fit the hole under
Whole layer, availability, cancellation, and the history item.

Every fill test damages the hole with a value found nowhere else first, so a
fill that did nothing cannot pass as one that reproduced the original.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size, bounding_rect_of_mask
from daubed.core.inpaint import DEFAULT_SEARCH_RADIUS, NoSourcePatch
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import (
    NULL_PROGRESS,
    CancelAfter,
    Cancelled,
    RecordingProgress,
    TimeLeft,
)
from daubed.core.rasterise import dilate_mask_square
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ops import OPERATIONS
from daubed.ops import smart_fill as smart_fill_module
from daubed.ops.base import OperationRefused
from daubed.ops.smart_fill import (
    NO_SELECTION_REASON,
    SAMPLE_AREA_RANGE,
    SAMPLE_AROUND,
    WHOLE_DOCUMENT_REASON,
    SmartFillOperation,
    no_source_reason,
    sample_band,
    smart_fill_hole_render,
    smart_fill_render,
)
from daubed.ui.operation_dialog import OperationDialog
from tests.ops_fixtures import assert_blended_through, half_feathered_selection
from tests.test_main_window import _drag_on_canvas

TRANSPARENT = 5
JUNK = 9


def _palette() -> Palette:
    """Ten distinct opaque colours with index 5 transparent, not index 0."""
    entries = np.array(
        [(25 * i, 255 - 20 * i, (70 * i) % 256, 255) for i in range(10)], dtype=np.uint8
    )
    entries[TRANSPARENT] = (90, 60, 30, 0)
    return Palette(entries=entries)


def _indexed(pixels: np.ndarray) -> Document:
    h, w = pixels.shape
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=_palette(),
    )


def _rgba(pixels: np.ndarray) -> Document:
    h, w = pixels.shape[:2]
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _periodic_indices(h: int, w: int) -> np.ndarray:
    """Indices 1, 2, 5 and 7 tiling with period 2 down and 2 across."""
    yy, xx = np.mgrid[0:h, 0:w]
    return np.array([1, 2, TRANSPARENT, 7], dtype=np.uint8)[(yy % 2) * 2 + xx % 2]


def _periodic_rgba(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    phase = (yy % 3) * 4 + (xx % 4)
    pixels = np.empty((h, w, 4), dtype=np.uint8)
    pixels[:, :, 0] = phase * 20
    pixels[:, :, 1] = 255 - phase * 15
    pixels[:, :, 2] = (phase * 97) % 256
    pixels[:, :, 3] = 255
    return pixels


def _apply(document, progress=NULL_PROGRESS, **values) -> bool:
    return SmartFillOperation().apply(document, values, progress)


# ----------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------


def test_smart_fill_is_registered_as_a_long_running_effect():
    assert OPERATIONS["smart_fill"] is SmartFillOperation
    assert SmartFillOperation.long_running is True


# ----------------------------------------------------------------------
# Indexed: nothing new is invented
# ----------------------------------------------------------------------


def test_an_indexed_fill_writes_only_indices_from_outside_the_hole():
    pixels = _periodic_indices(24, 24)
    doc = _indexed(pixels)
    hole = np.zeros((24, 24), dtype=bool)
    hole[8:16, 8:16] = True
    pixels[hole] = JUNK
    source_values = set(np.unique(pixels[~hole]).tolist())
    outside = pixels[~hole].copy()
    palette_before = doc.palette.entries.copy()
    doc.selection = Selection.from_rect(Rect(8, 8, 8, 8))

    assert _apply(doc, patch_size=3) is True

    written = set(np.unique(doc.layers[0].pixels[hole]).tolist())
    assert written <= source_values
    assert JUNK not in written
    assert np.array_equal(doc.layers[0].pixels[~hole], outside)
    assert np.array_equal(doc.palette.entries, palette_before)


def test_a_hole_straddling_a_sprite_edge_reproduces_the_transparency():
    """Transparent pixels are source content: the background half of the hole
    comes back transparent, the sprite half opaque, exactly as before.

    Needs a patch's height of source above the hole: in a 16-row image with an
    8-row hole no candidate straddles the edge, so the fill drifts it sideways.
    Whole layer, since a Sides band holds no patch straddling the edge."""
    original = np.full((24, 32), TRANSPARENT, dtype=np.uint8)
    original[:, :16] = 3
    doc = _indexed(original.copy())
    doc.layers[0].pixels[8:16, 12:20] = JUNK
    doc.selection = Selection.from_rect(Rect(12, 8, 8, 8))

    assert _apply(doc, sample_from="layer") is True

    assert np.array_equal(doc.layers[0].pixels, original)


# ----------------------------------------------------------------------
# Containment, on a ragged selection
# Control: reverted by building the hole from the selection's bounds rect
# rather than its mask; the corners inside the bounds but outside the disc
# are then refilled and this goes red.
# ----------------------------------------------------------------------


def test_nothing_outside_a_ragged_selection_changes():
    size = 32
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    pixels[:, :] = (120, 120, 120, 255)
    yy, xx = np.mgrid[0:size, 0:size]
    disc = (yy - 16) ** 2 + (xx - 16) ** 2 <= 36
    bounds = Rect(10, 10, 13, 13)
    in_bounds = np.zeros_like(disc)
    in_bounds[bounds.slices()] = True
    corners = in_bounds & ~disc
    assert corners.any()
    pixels[corners] = (200, 40, 40, 255)
    pixels[disc] = (0, 0, 250, 255)
    doc = _rgba(pixels)
    doc.selection = Selection.from_mask(bounds, disc[bounds.slices()])
    before = pixels.copy()

    assert _apply(doc, patch_size=3) is True

    after = doc.layers[0].pixels
    assert np.array_equal(after[~disc], before[~disc])
    assert not (after[disc] == (0, 0, 250, 255)).all(axis=1).any()


# ----------------------------------------------------------------------
# Truecolour scoring hides the RGB of a transparent pixel
# Control: reverted by passing no scoring array, so the raw RGBA is scored
# and the decoy whose hidden RGB matches wins; this goes red.
# ----------------------------------------------------------------------


def test_truecolour_transparent_pixels_match_whatever_rgb_they_hide():
    """A 1-pixel hole whose 3x3 context is two rows of transparent pixels
    hiding red over a row of opaque green. Candidate A matches every visible
    pixel exactly but hides blue; decoy B hides red but its green is off by
    10. Scored on what the user sees, A wins and its marker is copied. Whole
    layer, since both candidates lie far outside any band around the hole."""
    magenta = (255, 0, 255, 255)
    hidden_red = (255, 0, 0, 0)
    hidden_blue = (0, 0, 255, 0)
    green = (0, 200, 0, 255)
    off_green = (0, 210, 0, 255)
    marker_a = (10, 20, 30, 255)
    marker_b = (40, 50, 60, 255)

    pixels = np.empty((16, 16, 4), dtype=np.uint8)
    pixels[:, :] = magenta
    pixels[10:12, 10:13] = hidden_red
    pixels[12, 10:12] = green
    pixels[12, 12] = (1, 2, 3, 255)  # the hole, damaged
    pixels[1:3, 1:4] = hidden_blue
    pixels[3, 1:3] = green
    pixels[3, 3] = marker_a
    pixels[1:3, 6:9] = hidden_red
    pixels[3, 6:8] = off_green
    pixels[3, 8] = marker_b
    doc = _rgba(pixels)
    doc.selection = Selection.from_rect(Rect(12, 12, 1, 1))

    assert _apply(doc, patch_size=3, sample_from="layer") is True

    assert tuple(doc.layers[0].pixels[12, 12]) == marker_a


# ----------------------------------------------------------------------
# Under Whole layer, the search radius is raised to fit the hole
# Control: reverted by searching at the option's radius unmodified; the
# fill then runs out of source before the hole's centre and this goes red.
# ----------------------------------------------------------------------


def test_a_hole_wider_than_twice_the_default_radius_fills_completely():
    size, hole_size, border = 176, 130, 23
    assert hole_size > 2 * DEFAULT_SEARCH_RADIUS
    pixels = _periodic_rgba(size, size)
    hole = np.zeros((size, size), dtype=bool)
    hole[border : border + hole_size, border : border + hole_size] = True
    pixels[hole] = (1, 2, 3, 255)
    doc = _rgba(pixels)
    doc.selection = Selection.from_rect(Rect(border, border, hole_size, hole_size))

    assert (
        _apply(doc, patch_size=15, search_radius=DEFAULT_SEARCH_RADIUS, sample_from="layer")
        is True
    )

    filled = doc.layers[0].pixels[hole]
    assert not (filled == (1, 2, 3, 255)).all(axis=1).any()


# ----------------------------------------------------------------------
# Availability
# Control: each reverted by deleting its own check from `availability`.
# ----------------------------------------------------------------------


def test_available_with_a_selection_that_leaves_something_to_copy():
    doc = _indexed(_periodic_indices(16, 16))
    doc.selection = Selection.from_rect(Rect(4, 4, 4, 4))
    assert SmartFillOperation().availability(doc).enabled is True


def test_disabled_with_a_reason_when_nothing_is_selected():
    availability = SmartFillOperation().availability(_indexed(_periodic_indices(16, 16)))
    assert availability.enabled is False
    assert availability.reason == NO_SELECTION_REASON


def test_disabled_with_a_reason_when_the_selection_covers_the_whole_document():
    doc = _indexed(_periodic_indices(16, 16))
    doc.selection = Selection.all_of(doc.size)
    availability = SmartFillOperation().availability(doc)
    assert availability.enabled is False
    assert availability.reason == WHOLE_DOCUMENT_REASON


def test_disabled_when_a_rectangle_overhangs_the_whole_document():
    doc = _indexed(_periodic_indices(16, 16))
    doc.selection = Selection.from_rect(Rect(-2, -2, 20, 20))
    availability = SmartFillOperation().availability(doc)
    assert availability.enabled is False
    assert availability.reason == WHOLE_DOCUMENT_REASON


def test_disabled_with_a_reason_when_the_hole_is_beyond_the_radius_cap():
    """1050 wide needs a radius of 525 + 7, past the cap of 512. Two rows
    tall, so the document itself stays a few kilobytes. Whole layer only: a
    band is searched whole, with no radius to cap."""
    doc = _indexed(_periodic_indices(2, 1100))
    doc.selection = Selection.from_rect(Rect(0, 0, 1050, 2))
    operation = SmartFillOperation()
    assert operation.availability(doc).enabled is True
    operation.set_option("sample_from", "layer")
    availability = operation.availability(doc)
    assert availability.enabled is False
    assert "too large" in availability.reason


# Sides needs a patch's width beside the rectangle on one side at least; Top and
# bottom a patch's height above or below it. 24 wide, patch 7.
@pytest.mark.parametrize(
    ("sample_from", "rect", "enabled"),
    [
        ("sides", Rect(6, 4, 12, 8), False),
        ("sides", Rect(7, 4, 11, 8), True),
        ("sides", Rect(6, 4, 11, 8), True),
        ("top_bottom", Rect(4, 6, 8, 12), False),
        ("top_bottom", Rect(4, 7, 8, 11), True),
        ("top_bottom", Rect(4, 6, 8, 11), True),
        ("around", Rect(6, 6, 12, 12), True),
    ],
)
def test_a_rectangle_with_no_room_in_the_sampled_direction_is_refused(sample_from, rect, enabled):
    doc = _indexed(_periodic_indices(24, 24))
    doc.selection = Selection.from_rect(rect)
    operation = SmartFillOperation()
    operation.set_option("sample_from", sample_from)
    availability = operation.availability(doc)
    assert availability.enabled is enabled
    if not enabled:
        assert "Sample from" in availability.reason


def test_a_shaped_selection_is_not_refused_by_the_rectangle_rule():
    """The rule is exact only for a rectangle: a wide ellipse's bounds leave a
    pixel either side, which a rectangle would be refused for, but its corners
    hold source."""
    doc = _indexed(_periodic_indices(24, 24))
    yy, xx = np.mgrid[0:12, 0:24]
    ellipse = ((yy - 5.5) / 6) ** 2 + ((xx - 11.5) / 11) ** 2 <= 1
    doc.selection = Selection.from_mask(Rect(0, 6, 24, 12), ellipse)
    assert doc.selection.bounds.x < 7 and 24 - doc.selection.bounds.right < 7
    operation = SmartFillOperation()
    operation.set_option("sample_from", "sides")
    assert operation.availability(doc).enabled is True


# ----------------------------------------------------------------------
# The sample band, and what reaches the core
# ----------------------------------------------------------------------


def _ragged_hole(cy: int, cx: int) -> tuple[np.ndarray, Rect]:
    yy, xx = np.mgrid[0:40, 0:48]
    hole = ((yy - cy) ** 2 + (xx - cx) ** 2 <= 30) | ((yy == cy - 6) & (xx >= cx) & (xx < cx + 8))
    return hole, bounding_rect_of_mask(hole)


@pytest.mark.parametrize(
    "centre", [(20, 22), (6, 2), (36, 45)], ids=["middle", "top_left", "bottom_right"]
)
@pytest.mark.parametrize("area", [1, 3, 9, 60])
@pytest.mark.parametrize("sample_from", ["around", "sides", "top_bottom"])
def test_the_band_is_the_dilated_hole_less_the_hole_cropped_per_mode(sample_from, area, centre):
    hole, rect = _ragged_hole(*centre)
    expected = dilate_mask_square(hole, area) & ~hole
    rows, cols = np.mgrid[0:40, 0:48]
    if sample_from == "sides":
        expected &= (rows >= rect.y) & (rows < rect.bottom)
    elif sample_from == "top_bottom":
        expected &= (cols >= rect.x) & (cols < rect.right)
    np.testing.assert_array_equal(sample_band(hole, rect, area, sample_from), expected)


@pytest.mark.parametrize(
    ("sample_from", "axis"),
    [("around", None), ("sides", "x"), ("top_bottom", "y"), ("layer", None)],
)
def test_each_mode_reaches_the_core_as_its_band_axis_and_radius(sample_from, axis, monkeypatch):
    """On a feathered selection: the band starts past the faint tail, since the
    hole is every pixel with any coverage."""
    seen = {}

    def spy(work, hole, source, **kwargs):
        seen.update(kwargs, hole=hole.copy())
        return 0

    monkeypatch.setattr(smart_fill_module, "inpaint", spy)
    doc = _damaged_rgba()
    doc.selection = half_feathered_selection(FEATHER_RECT)
    render = smart_fill_render(
        doc,
        {"sample_from": sample_from, "sample_area": 3, "fill_direction": "outwards"},
        NULL_PROGRESS,
    )
    render(FEATHER_RECT)

    hole = doc.selection.filled_coverage_window(doc.rect) > 0
    np.testing.assert_array_equal(seen["hole"], hole)
    assert seen["axis"] == axis and seen["order"] == "outwards"
    if sample_from == "layer":
        assert seen["sample"] is None and seen["search_radius"] >= DEFAULT_SEARCH_RADIUS
    else:
        assert seen["search_radius"] is None
        np.testing.assert_array_equal(
            seen["sample"], sample_band(hole, FEATHER_RECT, 3, sample_from)
        )


def test_a_thin_horizontal_hole_fills_under_sides():
    """Four rows are too short for a 7-pixel patch, so the band alone holds no
    candidate; the overlap rule takes patches reaching above and below it."""
    pixels = _periodic_rgba(32, 48)
    original = pixels.copy()
    pixels[14:18, 16:32] = (1, 2, 3, 255)
    doc = _rgba(pixels)
    doc.selection = Selection.from_rect(Rect(16, 14, 16, 4))

    assert _apply(doc, sample_from="sides") is True

    np.testing.assert_array_equal(doc.layers[0].pixels, original)


def test_the_widest_band_on_a_large_canvas_is_built_on_a_window():
    """Measured on 5000x5000 at the widest band: 0.2 s on a window, 9.5 s built
    offset by offset across the canvas, all before the fill can be cancelled."""
    hole = np.zeros((5000, 5000), dtype=bool)
    hole[1000:1064, 1000:1064] = True
    start = time.perf_counter()
    band = sample_band(hole, Rect(1000, 1000, 64, 64), SAMPLE_AREA_RANGE[1], "around")
    assert time.perf_counter() - start < 3.0
    assert band[488, 488] and not band[487, 1000]


# ----------------------------------------------------------------------
# History
# ----------------------------------------------------------------------


def _damaged_document():
    pixels = _periodic_indices(24, 24)
    pixels[8:16, 8:16] = JUNK
    doc = _indexed(pixels)
    doc.selection = Selection.from_rect(Rect(8, 8, 8, 8))
    return doc


def test_one_undo_restores_the_original_in_one_step():
    doc = _damaged_document()
    before = doc.layers[0].pixels.copy()

    assert _apply(doc, patch_size=3) is True
    filled = doc.layers[0].pixels.copy()
    assert len(doc.history.undo_items()) == 1

    doc.history.undo(doc)
    assert np.array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    assert np.array_equal(doc.layers[0].pixels, filled)


def test_a_fill_that_changes_nothing_records_nothing():
    doc = _indexed(_periodic_indices(24, 24))
    doc.selection = Selection.from_rect(Rect(8, 8, 8, 8))
    assert _apply(doc, patch_size=3) is False
    assert doc.history.undo_items() == ()


# Control: reverted by removing `apply`'s `source_refusal` check, so the fill's
# own refusal answers with the ran-out sentence; this goes red.
def test_a_hole_with_no_whole_patch_outside_it_is_refused_unchanged():
    """A 7x7 hole in a 9x9 image leaves a one-pixel ring, too thin to hold
    one 7x7 source patch anywhere, Whole layer included, so the reason
    suggests only a smaller patch."""
    pixels = _periodic_indices(9, 9)
    pixels[1:8, 1:8] = JUNK
    doc = _indexed(pixels)
    doc.selection = Selection.from_rect(Rect(1, 1, 7, 7))
    before = pixels.copy()

    with pytest.raises(OperationRefused) as refused:
        _apply(doc, patch_size=7)

    assert refused.value.reason == no_source_reason(SAMPLE_AROUND, 7, False, False)
    assert "Whole layer" not in refused.value.reason
    assert np.array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


# Control: reverted by swallowing `NoSourcePatch` in the hole render as well;
# this goes red.
def test_the_hole_render_raises_where_the_selection_render_answers_unchanged():
    """The same no-source hole as above: the selection's render answers the
    layer's own pixels, the hole render says why it cannot fill."""
    pixels = _periodic_indices(9, 9)
    pixels[1:8, 1:8] = JUNK
    doc = _indexed(pixels)
    rect = Rect(1, 1, 7, 7)
    doc.selection = Selection.from_rect(rect)
    values = {"patch_size": 7}

    render = smart_fill_render(doc, values, NULL_PROGRESS)
    assert np.array_equal(render(rect), pixels[rect.slices()])

    hole = doc.selection.to_mask(doc.size)
    render = smart_fill_hole_render(doc, rect, hole, None, values, NULL_PROGRESS)
    with pytest.raises(NoSourcePatch):
        render(rect)
    assert np.array_equal(doc.layers[0].pixels, pixels)


# ----------------------------------------------------------------------
# Cancellation
# Control: reverted by moving the assign-back into a `finally`, so the
# partial fill lands; both tests go red.
# ----------------------------------------------------------------------


def test_a_cancelled_fill_leaves_the_layer_and_history_untouched():
    doc = _damaged_document()
    before = doc.layers[0].pixels.copy()
    progress = CancelAfter(3)

    with pytest.raises(Cancelled):
        _apply(doc, progress, patch_size=3)

    assert len(progress.calls) == 3
    assert np.array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


def test_a_fill_reports_its_time_left(monkeypatch):
    """Wired, not timed: with no delay the first report past one percent
    already carries an estimate, which a fill this small puts under a minute."""
    monkeypatch.setattr(TimeLeft, "DELAY", 0.0)
    progress = RecordingProgress()
    assert _apply(_damaged_document(), progress, patch_size=3) is True
    assert progress.calls[-1][2] == "Less than a minute left"


def test_a_cancel_through_run_operation_changes_nothing(window, progress_dialog, monkeypatch):
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: QDialog.Accepted)
    window._document = _damaged_document()
    before = window._document.layers[0].pixels.copy()
    window._operation("smart_fill").set_option("patch_size", 3)
    progress_dialog.progress = CancelAfter(3)

    window.run_operation("smart_fill")

    assert progress_dialog.opened == [(window, SmartFillOperation.title)]
    assert len(progress_dialog.progress.calls) == 3
    assert np.array_equal(window._document.layers[0].pixels, before)
    assert window._document.history.undo_items() == ()


def test_a_completed_run_operation_reports_to_the_end(window, progress_dialog, monkeypatch):
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: QDialog.Accepted)
    window._document = _damaged_document()
    window._operation("smart_fill").set_option("patch_size", 3)
    progress_dialog.progress = RecordingProgress()

    window.run_operation("smart_fill")

    done, total, _ = progress_dialog.progress.calls[-1]
    assert done == total == 64
    assert len(window._document.history.undo_items()) == 1


# ----------------------------------------------------------------------
# The menu item follows a tool-driven selection
# Control: reverted by dropping `_update_operation_actions()` from the
# window's `_after_stroke`; the item then stays greyed after the drag.
# ----------------------------------------------------------------------


def test_a_rect_select_drag_enables_the_item_and_clearing_it_greys_it(window, qapp, tmp_path):
    path = tmp_path / "sprite.png"
    png_doc.save(_indexed(_periodic_indices(16, 16)), path)
    window.load_path(path)
    window.select_tool("select")
    action = window._operation_actions["smart_fill"]
    assert action.isEnabled() is False, "nothing selected yet"

    _drag_on_canvas(window, qapp, Qt.LeftButton, (2, 2), (6, 6))

    selection = window.document.selection
    assert selection is not None, "the drag should have selected"
    assert selection != Selection.all_of(window.document.size)
    assert action.isEnabled() is True

    _drag_on_canvas(window, qapp, Qt.LeftButton, (10, 10), (10, 10))

    assert window.document.selection is None, "a click should have deselected"
    assert action.isEnabled() is False


# ----------------------------------------------------------------------
# Variation and seed reach the fill
# Control: reverted by dropping `variation=` and `seed=` from the `inpaint`
# call in `apply`; every seed then gives the same fill and this goes red.
# ----------------------------------------------------------------------


def test_the_seed_changes_a_varied_fill_and_nothing_else():
    rng = np.random.default_rng(3)
    original = rng.integers(0, 256, size=(32, 32, 4), dtype=np.uint8)
    original[:, :, 3] = 255

    def fill(**values) -> np.ndarray:
        doc = _rgba(original.copy())
        doc.selection = Selection.from_rect(Rect(12, 12, 6, 6))
        assert _apply(doc, patch_size=5, **values) is True
        return doc.layers[0].pixels

    assert np.array_equal(fill(variation=0, seed=1), fill(variation=0, seed=2))
    assert np.array_equal(fill(variation=30, seed=1), fill(variation=30, seed=1))
    assert not np.array_equal(fill(variation=30, seed=1), fill(variation=30, seed=2))


def test_seed_and_variation_are_offered_as_sliders():
    schema = {option.name: option for option in SmartFillOperation().options_schema()}
    assert schema["seed"].slider and schema["variation"].slider
    # At Variation 0 the randomized-on-open Seed would change nothing.
    assert schema["variation"].default > 0


# ----------------------------------------------------------------------
# A feathered selection
# ----------------------------------------------------------------------

FEATHER_RECT = Rect(8, 8, 8, 8)


def _damaged_rgba() -> Document:
    """The periodic pattern with `FEATHER_RECT` painted a colour it never
    holds (red 7 is no multiple of 20), opaque throughout."""
    pixels = _periodic_rgba(24, 24)
    pixels[FEATHER_RECT.slices()] = (7, 7, 7, 255)
    return _rgba(pixels)


def test_a_feathered_fill_blends_by_coverage_and_one_undo_restores_the_tail():
    """The fixture's coverage is non-zero over its whole rect, so the hole and
    source match the hard rectangle's and that fill is the unfeathered edit.
    Controls: a `to_mask` hole with no blend fails the midpoint; recording
    the history from the 50% shape leaves the 64-coverage row behind on undo."""
    hard = _damaged_rgba()
    before = hard.layers[0].pixels.copy()
    hard.selection = Selection.from_rect(FEATHER_RECT)
    assert _apply(hard, patch_size=3) is True
    full = hard.layers[0].pixels.copy()

    doc = _damaged_rgba()
    selection = half_feathered_selection(FEATHER_RECT)
    doc.selection = selection
    assert _apply(doc, patch_size=3) is True
    after = doc.layers[0].pixels.copy()
    assert_blended_through(after, before, full, selection)
    tail = selection.filled_coverage_window(doc.rect) == 64
    assert (after[tail] != before[tail]).any(axis=1).sum() >= 4

    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_a_feathered_selection_all_above_half_is_refused_only_over_the_whole_image():
    """`packed is None` with coverage means every pixel is at least 50%, hence
    all hole: over the whole image nothing is left to copy from."""
    doc = _damaged_rgba()
    inside = Selection.from_coverage(FEATHER_RECT, np.full((8, 8), 200, dtype=np.uint8))
    assert inside.packed is None and inside.coverage is not None
    doc.selection = inside
    assert SmartFillOperation().availability(doc).enabled is True

    whole = Selection.from_coverage(doc.rect, np.full((24, 24), 200, dtype=np.uint8))
    assert whole.packed is None and whole.coverage is not None
    doc.selection = whole
    availability = SmartFillOperation().availability(doc)
    assert availability.enabled is False
    assert availability.reason == WHOLE_DOCUMENT_REASON
