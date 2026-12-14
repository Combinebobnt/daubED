"""The Palette Preview dock on its own: the tables it emits, the cycle timer's
conditions, and that nothing it does is an edit.

The window's wiring (menu, registry, persistence, document switches) is
tested in `test_main_window.py`. Every indexed fixture here puts the
transparent index at 5, not 0.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_view import compose, computed_light_table, cycle_remap
from daubed.ui.palette_preview_dock import (
    COMPUTED_SOURCE_TEXT,
    NOT_CONTIGUOUS,
    TOO_FEW_MARKED,
    PalettePreviewDock,
)
from tests.qt_teardown import dispose
from tests.test_palette_io import _build_wad

TRANSPARENT = 5


def make_palette(n: int = 256, seed: int = 3) -> Palette:
    rng = np.random.default_rng(seed)
    entries = rng.integers(0, 256, size=(n, 4), dtype=np.uint8)
    entries[:, 3] = 255
    if n > TRANSPARENT:
        entries[TRANSPARENT, 3] = 0
    return Palette(entries=entries, trns_length=n)


def indexed_doc(n: int = 256) -> Document:
    pixels = np.random.default_rng(9).integers(0, min(n, 40), (12, 16), dtype=np.uint8)
    return Document(
        size=Size(16, 12),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=make_palette(n),
    )


def rgba_doc() -> Document:
    pixels = np.zeros((12, 16, 4), dtype=np.uint8)
    return Document(size=Size(16, 12), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


@pytest.fixture
def dock(qapp):
    marks = {"value": ()}
    widget = PalettePreviewDock(marked_indices=lambda: marks["value"])
    widget.marks = marks
    widget.emitted = []
    widget.messages = []
    widget.display_remap_changed.connect(widget.emitted.append)
    widget.status_message.connect(widget.messages.append)
    yield widget
    widget._timer.stop()
    dispose(qapp, widget)


def _last(dock):
    assert dock.emitted, "nothing emitted"
    return dock.emitted[-1]


# ----------------------------------------------------------------------
# Eligibility
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "make, reason",
    [
        (lambda: None, "Open an indexed image"),
        (rgba_doc, "truecolour"),
        (lambda: indexed_doc(16), "256-colour"),
    ],
)
def test_both_modes_grey_out_without_an_indexed_256_colour_document(dock, make, reason):
    dock.set_document(make())
    assert not dock.light_action.isEnabled()
    assert not dock.cycle_action.isEnabled()
    assert reason in dock.reason.text()
    assert dock.display_remap is None


def test_an_indexed_256_colour_document_enables_both(dock):
    dock.set_document(indexed_doc())
    assert dock.light_action.isEnabled() and dock.cycle_action.isEnabled()
    assert dock.reason.isHidden()


def test_a_checked_mode_on_a_truecolour_document_emits_no_table(dock):
    """Greyed, and still checked, so returning to an indexed image resumes."""
    dock.set_document(indexed_doc())
    dock.light_action.setChecked(True)
    assert _last(dock) is not None
    dock.set_document(rgba_doc())
    assert _last(dock) is None
    assert dock.light_action.isChecked()
    dock.set_document(indexed_doc())
    assert _last(dock) is not None


# ----------------------------------------------------------------------
# Light
# ----------------------------------------------------------------------


def test_the_computed_light_row_is_what_is_emitted(dock):
    doc = indexed_doc()
    dock.set_document(doc)
    dock.set_fade((255, 0, 0))
    dock.set_light_row(20)
    dock.light_action.setChecked(True)
    np.testing.assert_array_equal(
        _last(dock), computed_light_table(doc.palette, (255, 0, 0))[20]
    )
    dock.set_light_row(3)
    np.testing.assert_array_equal(
        _last(dock), computed_light_table(doc.palette, (255, 0, 0))[3]
    )
    assert dock.source_combo.currentText() == COMPUTED_SOURCE_TEXT


def _wad(tmp_path, *, playpal: Palette | None, name="maps.wad"):
    rng = np.random.default_rng(21)
    colormap = bytes(rng.integers(0, 256, 34 * 256, dtype=np.uint8))
    fogmap = bytes(rng.integers(0, 256, 2 * 256, dtype=np.uint8))
    lumps = {"COLORMAP": colormap, "FOGMAP": fogmap}
    if playpal is not None:
        lumps["PLAYPAL"] = playpal.to_rgb_bytes()
    path = tmp_path / name
    path.write_bytes(_build_wad(lumps))
    return path, colormap, fogmap


def test_a_loaded_colormap_lists_its_tables_and_emits_their_rows(dock, tmp_path):
    doc = indexed_doc()
    dock.set_document(doc)
    path, colormap, fogmap = _wad(tmp_path, playpal=doc.palette)
    assert dock.load_source(path)
    items = [dock.source_combo.itemText(i) for i in range(dock.source_combo.count())]
    assert items == [COMPUTED_SOURCE_TEXT, "COLORMAP", "FOGMAP"]
    assert dock.row_slider.maximum() == 33
    dock.light_action.setChecked(True)
    dock.set_light_row(32)
    assert dock.row_label.text() == "32 - invulnerability"
    np.testing.assert_array_equal(
        _last(dock), np.frombuffer(colormap, np.uint8).reshape(34, 256)[32]
    )
    dock.set_light_source(2)
    assert dock.row_slider.maximum() == 1
    np.testing.assert_array_equal(
        _last(dock), np.frombuffer(fogmap, np.uint8).reshape(2, 256)[1]
    )
    assert not dock.fade_button.isEnabled(), "fade is for a computed table only"


def test_a_colormap_built_for_another_palette_warns(dock, tmp_path):
    doc = indexed_doc()
    dock.set_document(doc)
    path, _, _ = _wad(tmp_path, playpal=make_palette(seed=99))
    dock.load_source(path)
    assert not dock.mismatch_label.isHidden()
    assert "differs from this image's palette" in dock.mismatch_label.text()
    dock.set_light_source(0)
    assert dock.mismatch_label.isHidden(), "computed tables are always this palette's"


def test_a_colormap_with_this_palette_or_none_does_not_warn(dock, tmp_path):
    doc = indexed_doc()
    dock.set_document(doc)
    dock.load_source(_wad(tmp_path, playpal=doc.palette)[0])
    assert dock.mismatch_label.isHidden()
    dock.load_source(_wad(tmp_path, playpal=None, name="bare.wad")[0])
    assert dock.mismatch_label.isHidden()


def test_an_unreadable_source_reports_without_a_dialog(dock, tmp_path):
    dock.set_document(indexed_doc())
    path = tmp_path / "odd.lmp"
    path.write_bytes(b"\x01" * 300)
    assert not dock.load_source(path)
    assert dock.messages and "one row per light level" in dock.messages[-1]
    assert dock.source_combo.count() == 1


def test_light_and_cycle_together_run_the_cycle_under_the_lit_row(dock):
    doc = indexed_doc()
    dock.set_document(doc)
    dock.set_cycle_range(10, 17)
    dock.light_action.setChecked(True)
    dock.cycle_action.setChecked(True)
    dock.step(+2)
    light = computed_light_table(doc.palette, (0, 0, 0))[0]
    np.testing.assert_array_equal(_last(dock), compose(cycle_remap(10, 17, 2), light))


# ----------------------------------------------------------------------
# Cycle
# ----------------------------------------------------------------------


def test_stepping_moves_the_phase_and_wraps(dock):
    dock.set_document(indexed_doc())
    dock.set_cycle_range(10, 13)
    dock.cycle_action.setChecked(True)
    dock.step(+1)
    np.testing.assert_array_equal(_last(dock), cycle_remap(10, 13, 1))
    assert dock.phase_label.text() == "Phase 1 / 4"
    dock.step(-2)
    assert dock.phase == 3
    np.testing.assert_array_equal(_last(dock), cycle_remap(10, 13, 3))
    dock.set_reverse(True)
    np.testing.assert_array_equal(_last(dock), cycle_remap(10, 13, 3, -1))


def test_a_contiguous_marked_run_seeds_the_range(dock):
    dock.set_document(indexed_doc())
    dock.marks["value"] = (33, 31, 32, 34)
    assert dock.use_marked_swatches()
    assert dock.cycle_range == (31, 34)


@pytest.mark.parametrize(
    "marked, message", [((3, 5, 6), NOT_CONTIGUOUS), ((7,), TOO_FEW_MARKED)]
)
def test_a_marked_set_that_is_not_a_run_is_refused_with_its_reason(
    dock, marked, message
):
    dock.set_document(indexed_doc())
    dock.set_cycle_range(10, 17)
    dock.marks["value"] = marked
    assert not dock.use_marked_swatches()
    assert dock.messages[-1] == message
    assert dock.cycle_range == (10, 17)


# ----------------------------------------------------------------------
# The timer
# ----------------------------------------------------------------------


def _ready_to_run(dock, doc=None):
    dock.set_document(indexed_doc() if doc is None else doc)
    dock.show()
    dock.cycle_action.setChecked(True)
    dock.set_playing(True)


def test_the_timer_runs_when_cycling_plays_on_a_shown_indexed_document(dock):
    _ready_to_run(dock)
    assert dock.cycle_running
    assert dock._timer.interval() == 125, "8 steps a second by default"


def test_the_timer_does_not_run_on_a_truecolour_document(dock):
    _ready_to_run(dock, rgba_doc())
    assert not dock.cycle_running


def test_the_timer_does_not_run_while_paused(dock):
    _ready_to_run(dock)
    dock.set_playing(False)
    assert not dock.cycle_running


def test_the_timer_does_not_run_with_the_dock_hidden(dock):
    _ready_to_run(dock)
    dock.hide()
    assert not dock.cycle_running
    assert not dock.cycle_action.isChecked(), "hiding the dock turns cycling off"


def test_the_timer_stops_when_cycling_is_turned_off(dock):
    _ready_to_run(dock)
    dock.cycle_action.setChecked(False)
    assert not dock.cycle_running


def test_a_tick_is_a_view_not_an_edit(dock, qapp):
    """Wired to a real canvas: a tick changes what is drawn and nothing else.
    No recomposite, no revision, no history item."""
    from daubed.render.compositor import document_fingerprint
    from daubed.ui.canvas_widget import CanvasWidget

    canvas = CanvasWidget()
    try:
        doc = indexed_doc()
        canvas.set_document(doc)
        canvas.compositor.composite()
        dock.display_remap_changed.connect(canvas.set_display_remap)
        fingerprint = document_fingerprint(doc)
        revision, history = doc.revision, len(doc.history.undo_items())
        _ready_to_run(dock, doc)
        dock.set_cycle_range(0, 39)
        for _ in range(3):
            dock._tick()
            assert canvas.compositor.dirty_rect is None
        np.testing.assert_array_equal(canvas.display_remap, cycle_remap(0, 39, 3))
        assert document_fingerprint(doc) == fingerprint
        assert doc.revision == revision
        assert len(doc.history.undo_items()) == history
    finally:
        dispose(qapp, canvas)


def test_the_speed_sets_the_interval(dock):
    _ready_to_run(dock)
    dock.set_speed(20)
    assert dock._timer.interval() == 50


# ----------------------------------------------------------------------
# Showing and hiding
# ----------------------------------------------------------------------


def test_checking_a_mode_shows_the_dock(dock):
    dock.set_document(indexed_doc())
    dock.hide()
    dock.light_action.setChecked(True)
    assert not dock.isHidden()


def test_hiding_the_dock_turns_both_modes_off_and_clears_the_table(dock):
    dock.set_document(indexed_doc())
    dock.show()
    dock.light_action.setChecked(True)
    dock.cycle_action.setChecked(True)
    dock.hide()
    assert not dock.light_action.isChecked()
    assert not dock.cycle_action.isChecked()
    assert _last(dock) is None


def test_the_checkboxes_and_actions_are_one_state(dock):
    dock.set_document(indexed_doc())
    dock.light_check.setChecked(True)
    assert dock.light_action.isChecked()
    dock.cycle_action.setChecked(True)
    assert dock.cycle_check.isChecked()


def test_the_dock_never_announces_a_document_change(dock):
    fired = []
    dock.document_changed.connect(lambda: fired.append(True))
    dock.set_document(indexed_doc())
    dock.light_action.setChecked(True)
    dock.step(+1)
    assert fired == []


# ----------------------------------------------------------------------
# Preferences
# ----------------------------------------------------------------------


def test_preferences_round_trip_through_a_fresh_dock(dock, qapp, tmp_path):
    doc = indexed_doc()
    dock.set_document(doc)
    path, _, _ = _wad(tmp_path, playpal=doc.palette)
    dock.load_source(path)
    dock.set_light_source(2)
    dock.set_light_row(1)
    dock.set_fade((10, 200, 30))
    dock.set_speed(12)
    dock.set_cycle_range(40, 47)
    stored = dock.preferences()
    assert stored == {
        "source": str(path),
        "table": "FOGMAP",
        "row": 1,
        "fade": [10, 200, 30],
        "speed": 12,
        "first": 40,
        "last": 47,
    }

    fresh = PalettePreviewDock()
    try:
        fresh.set_document(doc)
        fresh.apply_preferences(stored)
        assert fresh.preferences() == stored
        assert not fresh.light_action.isChecked(), "on/off is never restored"
    finally:
        dispose(qapp, fresh)


def test_a_vanished_source_falls_back_to_computed(qapp, tmp_path):
    fresh = PalettePreviewDock()
    try:
        fresh.set_document(indexed_doc())
        fresh.apply_preferences(
            {"source": str(tmp_path / "gone.wad"), "table": "COLORMAP", "row": 4}
        )
        assert fresh.source_combo.currentText() == COMPUTED_SOURCE_TEXT
        assert fresh.row_slider.value() == 4
    finally:
        dispose(qapp, fresh)


def test_a_change_the_window_should_store_is_announced(dock):
    changed = []
    dock.preferences_changed.connect(lambda: changed.append(True))
    dock.set_document(indexed_doc())
    dock.set_fade((1, 2, 3))
    dock.set_speed(3)
    assert len(changed) == 2
