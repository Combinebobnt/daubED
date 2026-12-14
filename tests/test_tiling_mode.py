"""View > Tiling's one mode choice, Show Tile Copies and No Overpainting.

The mode is a radio group over `Symmetry`'s two tile flags; the ring of
copies follows it, Show Tile Copies only hides that ring, and No Overpainting
takes tiling away from what tools see while the canvas keeps the real mode.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PyQt5.QtCore import QSettings

from daubed.core.document import Document
from daubed.core.geometry import NO_SYMMETRY, Size, Symmetry
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.tools.eyedropper import EyedropperTool
from daubed.tools.fill import FillTool
from daubed.tools.pencil import PencilTool
from daubed.ui.main_window import MainWindow
from daubed.ui.settings import KEY_SHOW_TILE_COPIES, KEY_TILE_NO_OVERPAINT, WindowSettings
from tests.qt_teardown import dispose

W, H = 8, 6
PAINT = 2


@pytest.fixture
def settings(tmp_path):
    return WindowSettings(QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat))


@pytest.fixture
def blank_png(tmp_path):
    """Index 0 everywhere but one marked pixel at (W - 1, 2), so a pick on
    the ring can tell which image pixel it read."""
    pixels = np.zeros((H, W), dtype=np.uint8)
    pixels[2, W - 1] = 1
    entries = np.array(
        [[0, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    doc = Document(
        size=Size(W, H),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Layer")],
        palette=Palette(entries=entries),
    )
    path = tmp_path / "blank.png"
    png_doc.save(doc, path)
    return path


def _open(window, path):
    window.load_path(path)
    window.palette_panel.strip.set_selected(PAINT)
    return window.document.layers[0]


def _pencil(window, *points):
    ctx = window.canvas.tool_context()
    pencil = PencilTool()
    pencil.on_press(ctx, *points[0])
    for point in points[1:]:
        pencil.on_move(ctx, *point)
    pencil.on_release(ctx, *points[-1])


def test_the_mode_is_one_exclusive_choice_starting_at_none(window):
    keys = ("view-tile-none", "view-tile-h", "view-tile-v", "view-tile-both")
    actions = [window._actions[key] for key in keys]
    assert all(action.isCheckable() for action in actions)
    assert [action.isChecked() for action in actions] == [True, False, False, False]
    group = actions[0].actionGroup()
    assert group is not None and group.isExclusive()
    assert all(action.actionGroup() is group for action in actions)
    labels = [a.text() for a in window._tiling_menu.actions() if not a.isSeparator()]
    assert labels == [
        "&None",
        "Hori&zontal",
        "&Vertical",
        "&Both",
        "Show Tile &Copies",
        "No &Overpainting",
        "Tiling &Settings...",
    ]

    for key, axes in zip(keys, ((False, False), (True, False), (False, True), (True, True))):
        window._actions[key].trigger()
        symmetry = window.canvas.symmetry
        assert (symmetry.tile_horizontal, symmetry.tile_vertical) == axes, key
        assert [action.isChecked() for action in actions] == [k == key for k in keys]
    # Vertical after Horizontal is Vertical alone, not both: a choice, not two toggles.
    window._actions["view-tile-h"].trigger()
    window._actions["view-tile-v"].trigger()
    assert window.canvas.symmetry == Symmetry(tile_vertical=True)


def test_the_ring_follows_the_mode_and_show_tile_copies_only_hides_it(window, blank_png):
    _open(window, blank_png)
    canvas = window.canvas
    assert window._actions["view-tiling"].isChecked()
    assert canvas.ring_axes == (False, False)
    window.set_tile_mode(True, False)
    assert canvas.ring_axes == (True, False)
    assert canvas.tool_context().ring_axes == (True, False)
    window.set_tile_mode(False, True)
    assert canvas.ring_axes == (False, True)

    window._actions["view-tiling"].trigger()
    assert canvas.ring_axes == (False, False)
    assert canvas.tool_context().ring_axes == (False, False)
    # Hidden copies still wrap: a dab off the bottom lands at the top.
    _pencil(window, (3, H))
    assert window.document.layers[0].pixels[0, 3] == PAINT


@pytest.mark.parametrize("no_overpaint", [False, True])
def test_no_overpainting_keeps_strokes_and_presses_on_the_image(
    window, blank_png, no_overpaint
):
    """The positive control is the unticked case: the same stroke and the
    same press do wrap and repeat there."""
    layer = _open(window, blank_png)
    window.set_tile_mode(True, True)
    window.set_tile_no_overpaint(no_overpaint)

    # A stroke from inside running off the right edge.
    _pencil(window, (W - 2, 4), (W + 1, 4))
    assert (layer.pixels[4, 0:2] == PAINT).all() == (not no_overpaint)
    assert layer.pixels[4, W - 1] == PAINT

    # A pencil press and a fill press on a ring copy.
    before = layer.pixels.copy()
    _pencil(window, (3, -2))
    ctx = window.canvas.tool_context()
    fill = FillTool()
    fill.on_press(ctx, -3, 1)
    fill.on_release(ctx, -3, 1)
    layer = window.document.layers[0]
    changed = not np.array_equal(layer.pixels, before)
    assert changed == (not no_overpaint)


@pytest.mark.parametrize("no_overpaint", [False, True])
def test_no_overpainting_stops_an_in_image_interval_repeat(window, blank_png, no_overpaint):
    layer = _open(window, blank_png)
    window.set_tile_mode(True, False)
    window.canvas.set_symmetry(replace(window.canvas.symmetry, interval_horizontal=4))
    window.set_tile_no_overpaint(no_overpaint)
    _pencil(window, (1, 0))
    assert layer.pixels[0, 1] == PAINT
    assert (layer.pixels[0, 5] == PAINT) == (not no_overpaint)


def test_no_overpainting_keeps_the_ring_and_picking_off_it(window, blank_png):
    _open(window, blank_png)
    window.set_tile_mode(True, True)
    window.set_tile_no_overpaint(True)
    canvas = window.canvas
    assert canvas.ring_axes == (True, True)
    assert canvas.symmetry.tile_horizontal and canvas.symmetry.tile_vertical
    ctx = canvas.tool_context()
    assert ctx.symmetry == replace(canvas.symmetry, tile_horizontal=False, tile_vertical=False)
    assert ctx.ring_axes == (True, True)

    picked = []
    ctx = replace(ctx, pick_value=lambda value, secondary=False: picked.append(value))
    picker = EyedropperTool()
    # The west copy's last column shows the marked pixel at (W - 1, 2).
    picker.on_press(ctx, -1, 2)
    picker.on_release(ctx, -1, 2)
    assert picked == [1]


def test_both_new_choices_persist_and_store_only_a_change(qapp, settings, prompt):
    first = MainWindow(settings=settings)
    try:
        assert first.show_tile_copies is True and first.tile_no_overpaint is False
        first._actions["view-tiling"].trigger()
        first._actions["view-tile-no-overpaint"].trigger()
        first.set_tile_mode(True, True)
        assert settings.show_tile_copies is False
        assert settings.tile_no_overpaint is True
    finally:
        dispose(qapp, first)
    second = MainWindow(settings=settings)
    try:
        assert not second._actions["view-tiling"].isChecked()
        assert second._actions["view-tile-no-overpaint"].isChecked()
        assert second.canvas.tiling_enabled is False
        assert second.canvas.lattice_enabled is False
        # The mode itself is never stored.
        assert second._actions["view-tile-none"].isChecked()
        assert second.canvas.symmetry.tile_horizontal is False
        second.set_show_tile_copies(True)
        second.set_tile_no_overpaint(False)
        assert second._actions["view-tiling"].isChecked()
        assert not second._actions["view-tile-no-overpaint"].isChecked()
        assert second.canvas.lattice_enabled is True
    finally:
        dispose(qapp, second)
    backend = settings._settings
    assert not backend.contains(KEY_SHOW_TILE_COPIES)
    assert not backend.contains(KEY_TILE_NO_OVERPAINT)


def test_a_window_with_no_store_still_starts_with_copies_shown(window):
    assert window.canvas.tiling_enabled is True
    assert window.canvas.symmetry == NO_SYMMETRY


def test_a_mode_change_announces_the_ring_resize_and_a_shrink_keeps_the_zoom(
    window, blank_png, monkeypatch
):
    """The ring changes `boundingRect`, so the item must announce it before
    the symmetry moves; growing refits, shrinking only narrows the scene."""
    _open(window, blank_png)
    canvas = window.canvas
    item = canvas._item
    calls = []
    real_prepare = item.prepareGeometryChange

    def prepare():
        calls.append(item.boundingRect())
        real_prepare()

    monkeypatch.setattr(item, "prepareGeometryChange", prepare)
    before = item.boundingRect()
    window.set_tile_mode(True, True)
    assert calls == [before]
    both_item = item.boundingRect()
    assert both_item.height() - before.height() == 2 * H

    canvas.set_zoom_index(canvas._ladder.index + 2)
    zoomed = canvas.scale
    both_scene = canvas.sceneRect()
    window.set_tile_mode(True, False)
    assert len(calls) == 2
    assert canvas.scale == zoomed
    assert item.boundingRect().width() == both_item.width()
    assert item.boundingRect().height() == before.height()
    assert canvas.sceneRect().height() == both_scene.height() - 2 * H


def test_unticking_no_overpainting_names_an_axis_that_stopped_wrapping_meanwhile(window):
    window.new_file(Size(64, 64))
    window.set_tile_mode(True, False)
    window.set_tile_no_overpaint(True)
    window.canvas.set_symmetry(replace(window.canvas.symmetry, interval_horizontal=70))
    window._note_edge_wrap()
    assert "wrap" not in window.status_message
    window.set_tile_no_overpaint(False)
    assert "won't wrap" in window.status_message


# Controls: `_tiling_settings_command` not passing `no_overpaint` shows a
# count: red; passing `_tool_symmetry()` as the symmetry turns tiling off on
# OK: red.
def test_tiling_settings_under_no_overpainting_says_so_and_ok_keeps_the_mode(
    window, monkeypatch
):
    from PyQt5.QtWidgets import QDialog

    from daubed.ui.tiling_dialog import NO_OVERPAINT_TEXT, TilingDialog

    window.new_file(Size(64, 64))
    window.set_tile_mode(True, True)
    window.set_tile_no_overpaint(True)
    seen = []

    def exec_(dialog):
        seen.append(dialog.copies_text())
        dialog._across.setValue(16)
        return QDialog.Accepted

    monkeypatch.setattr(TilingDialog, "exec_", exec_)
    window._actions["view-tile-settings"].trigger()
    assert window._tile_mode() == (True, True)
    assert window._actions["view-tile-both"].isChecked()
    assert seen == [NO_OVERPAINT_TEXT]
    assert window.canvas.symmetry.interval_horizontal == 16

    window.set_tile_no_overpaint(False)
    window._actions["view-tile-settings"].trigger()
    assert seen[1].startswith("Up to ")


# Control: `set_tile_no_overpaint` without its `set_lattice_enabled` call: red.
def test_no_overpainting_hides_the_lattice_lines_and_unticking_brings_them_back(window):
    window.new_file(Size(64, 64))
    window.set_tile_mode(True, True)
    assert window.canvas.lattice_enabled is True
    window._actions["view-tile-no-overpaint"].trigger()
    assert window.canvas.lattice_enabled is False
    window._actions["view-tile-no-overpaint"].trigger()
    assert window.canvas.lattice_enabled is True
