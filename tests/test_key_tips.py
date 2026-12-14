"""Command buttons name their bound key at the end of their tooltip."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QToolButton

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.ui.key_tips import KeyTips, key_suffix


def _native(key: str) -> str:
    return QKeySequence(key).toString(QKeySequence.NativeText)


# --- the mechanism, on a bare button -------------------------------------


@pytest.fixture
def bare(qapp):
    keys = {"cmd": ("Ctrl+N", "")}
    tips = KeyTips(lambda cid: keys.get(cid, ("", "")))
    button = QToolButton()
    button.setToolTip("Base.")
    button.setStatusTip("Status.")
    yield tips, button, keys
    button.deleteLater()


def test_key_suffix_format():
    assert key_suffix(("Ctrl+N", "")) == f"  ({_native('Ctrl+N')})"
    assert key_suffix(("X", "F7")) == "  (X or F7)"
    assert key_suffix(("", "F7")) == "  (F7)"
    assert key_suffix(("", "")) == ""


def test_a_bound_button_ends_with_its_key_and_an_unbound_one_does_not(bare):
    tips, button, _keys = bare
    tips.bind(button, "cmd")
    assert button.toolTip() == "Base." + key_suffix(("Ctrl+N", ""))
    other = QToolButton()
    other.setToolTip("Other.")
    tips.bind(other, "unbound")
    assert other.toolTip() == "Other."


def test_a_later_tooltip_write_keeps_the_key(bare):
    tips, button, _keys = bare
    tips.bind(button, "cmd")
    button.setToolTip("Rewritten.")
    assert button.toolTip() == "Rewritten." + key_suffix(("Ctrl+N", ""))
    button.setToolTip("Rewritten.")
    assert button.toolTip() == "Rewritten." + key_suffix(("Ctrl+N", ""))


def test_disabling_drops_the_key_and_enabling_restores_it(bare):
    tips, button, _keys = bare
    tips.bind(button, "cmd")
    button.setEnabled(False)
    assert button.toolTip() == "Base."
    button.setEnabled(True)
    assert button.toolTip().endswith(key_suffix(("Ctrl+N", "")))


def test_refresh_follows_the_resolver_and_leaves_the_status_tip(bare):
    tips, button, keys = bare
    tips.bind(button, "cmd")
    keys["cmd"] = ("F7", "")
    tips.refresh("cmd")
    assert button.toolTip() == "Base.  (F7)"
    keys["cmd"] = ("", "")
    tips.refresh()
    assert button.toolTip() == "Base."
    assert button.statusTip() == "Status."


def test_binding_twice_appends_the_key_once(bare):
    tips, button, _keys = bare
    tips.bind(button, "cmd")
    tips.bind(button, "cmd")
    assert button.toolTip() == "Base." + key_suffix(("Ctrl+N", ""))


def test_an_empty_tip_stays_empty(bare):
    tips, button, _keys = bare
    button.setToolTip("")
    tips.bind(button, "cmd")
    assert button.toolTip() == ""


def test_a_destroyed_button_is_forgotten(bare, qapp):
    from PyQt5 import sip

    tips, _button, _keys = bare
    doomed = QToolButton()
    doomed.setToolTip("Doomed.")
    tips.bind(doomed, "cmd")
    assert len(tips._bound) == 1
    sip.delete(doomed)
    assert tips._bound == {}
    tips.refresh()


# --- the window ----------------------------------------------------------


def _open_rgba(window, layers: int = 2) -> None:
    document = Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.full((3, 4, 4), 200, dtype=np.uint8), name=f"L{n}")
                for n in range(layers)],
    )
    document.active_index = layers - 1
    window._adopt_document(document, None)


#: `(surface, button getter, command id)`: every button `_bind_key_tips` binds.
KEYED_BUTTONS = [
    ("toolbar", lambda w: w.toolbar.widgetForAction(w._actions["file-new"]), "file-new"),
    ("toolbar", lambda w: w.toolbar.widgetForAction(w._actions["file-open"]), "file-open"),
    ("toolbar", lambda w: w.toolbar.widgetForAction(w._actions["view-zoom-in"]), "view-zoom-in"),
    ("toolbar", lambda w: w.toolbar.widgetForAction(w._actions["view-grid"]), "view-grid"),
    ("status bar", lambda w: w._fit_button, "view-zoom-fit"),
    ("palette", lambda w: w.palette_panel.swap_button, "palette-swap"),
    ("palette", lambda w: w.palette_panel.load_button, "palette-load"),
    ("palette", lambda w: w.palette_panel.recolour_button, "palette-recolour-many"),
    ("colours", lambda w: w.colours_panel.picker_button, "palette-primary"),
    ("colours", lambda w: w.colours_panel.swap_button, "palette-swap"),
    ("layers", lambda w: w.layers_panel.add_button, "layer-add"),
    ("layers", lambda w: w.layers_panel.group_button, "layer-group"),
    ("layers", lambda w: w.layers_panel.duplicate_button, "layer-duplicate"),
    ("layers", lambda w: w.layers_panel.delete_button, "layer-delete"),
    ("layers", lambda w: w.layers_panel.raise_button, "layer-raise"),
    ("layers", lambda w: w.layers_panel.lower_button, "layer-lower"),
    ("layers", lambda w: w.layers_panel.merge_button, "layer-merge"),
    ("frames", lambda w: w.layers_panel.frame_prev_button, "frame-prev"),
    ("frames", lambda w: w.layers_panel.frame_next_button, "frame-next"),
    ("frames", lambda w: w.layers_panel.onion_button, "view-onion-skin"),
    ("frames", lambda w: w.layers_panel.play_button, "frame-play"),
    ("preview", lambda w: w.palette_preview_dock.light_check, "view-light-preview"),
    ("preview", lambda w: w.palette_preview_dock.cycle_check, "view-palette-cycle"),
]

_IDS = [f"{surface}-{cid}" for surface, _get, cid in KEYED_BUTTONS]


def _expected(window, button, command_id):
    if not button.isEnabled() or not button.toolTip():
        return ""
    return key_suffix(window._keybinds.get(command_id, ("", "")))


@pytest.mark.parametrize(("surface", "get", "command_id"), KEYED_BUTTONS, ids=_IDS)
def test_each_command_button_shows_its_key_or_nothing(window, tmp_path, surface, get, command_id):
    _open_rgba(window)
    button = get(window)
    if surface == "frames":
        # Enabled only in Frame View; by hand, so the shipped `,` and `.` show.
        button.setEnabled(True)
    assert window._key_tips.is_bound(button)
    tip = button.toolTip()
    suffix = _expected(window, button, command_id)
    if suffix:
        assert tip.endswith(suffix)
        assert not tip[: -len(suffix)].endswith(")")
    else:
        assert "  (" not in tip


@pytest.mark.parametrize(("surface", "get", "command_id"), [
    next(row for row in KEYED_BUTTONS if row[0] == surface)
    for surface in dict.fromkeys(row[0] for row in KEYED_BUTTONS)
], ids=lambda value: value if isinstance(value, str) else "")
def test_rebinding_changes_the_tip_and_clearing_removes_it(
    window, tmp_path, surface, get, command_id
):
    _open_rgba(window)
    button = get(window)
    # Enabled only in Frame View or on an indexed image; by hand here. The
    # preview check follows its action, which a rebind re-reads.
    if surface == "frames":
        button.setEnabled(True)
    elif surface == "preview":
        window._light_preview_action.setEnabled(True)
    assert button.isEnabled()
    window.set_keybind(command_id, 0, "F7")
    assert button.toolTip().endswith("  (F7)")
    window.set_keybinds(command_id, ("", ""))
    assert "  (" not in button.toolTip()


def test_every_default_action_button_is_bound(window, tmp_path):
    _open_rgba(window)
    actions = set(window._actions.values())
    tools = set(window.tools_panel.findChildren(QToolButton))
    unbound = [
        button.toolTip() for button in window.findChildren(QToolButton)
        if button.defaultAction() in actions and button not in tools
        and not window._key_tips.is_bound(button)
    ]
    assert unbound == []


def test_a_toolbar_button_keeps_its_key_after_its_action_changes(window, tmp_path):
    _open_rgba(window)
    action = window._actions["file-open"]
    button = window.toolbar.widgetForAction(action)
    action.setToolTip("Open something")
    assert button.toolTip() == "Open something" + key_suffix(window._keybinds["file-open"])


def test_a_multi_select_rewrites_raise_and_keeps_its_key_and_merge_follows(
    window, tmp_path, qapp
):
    from tests.test_layer_multi_select_menu import ctrl_select

    _open_rgba(window, 3)
    window.set_keybinds("layer-merge-selected", ("F8", ""))
    panel = window.layers_panel
    panel.select_layer(1)
    single = panel.raise_button.toolTip()
    assert single.endswith(key_suffix(window._keybinds["layer-raise"]))
    assert not panel.merge_button.toolTip().endswith("  (F8)")
    ctrl_select(window, 0)
    assert panel.is_multi_selected()
    raise_tip = panel.raise_button.toolTip()
    assert raise_tip != single
    assert raise_tip.endswith(key_suffix(window._keybinds["layer-raise"]))
    assert panel.merge_button.isEnabled()
    assert panel.merge_button.toolTip().endswith("  (F8)")


def test_a_refused_add_shows_its_reason_with_no_key(window, tmp_path):
    path = tmp_path / "opaque.png"
    entries = np.array([[0, 0, 0, 255], [255, 0, 0, 255]], dtype=np.uint8)
    png_doc.save(Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((3, 4), dtype=np.uint8), name="L")],
        palette=Palette(entries=entries, trns_length=0),
    ), path)
    window.load_path(path)
    add = window.layers_panel.add_button
    assert not add.isEnabled()
    assert "  (" not in add.toolTip()
    delete = window.layers_panel.delete_button
    window.set_keybinds("layer-delete", ("F9", ""))
    assert not delete.isEnabled()
    assert "  (F9)" not in delete.toolTip()


def test_the_effect_brush_settings_button_shows_its_key(window, tmp_path):
    _open_rgba(window)
    window.set_keybinds("effects-brush-settings", ("F10", ""))
    window.select_tool("effect_brush")
    button = window.options_strip.command_buttons["effects-brush-settings"]
    window._update_effect_brush_settings_action()
    assert window._key_tips.is_bound(button)
    assert button.isEnabled()
    assert button.toolTip().endswith("  (F10)")
    window._actions["effects-brush-settings"].setToolTip("Rewritten.")
    assert button.toolTip() == "Rewritten.  (F10)"


def test_rebuilding_the_options_strip_forgets_its_old_buttons(window, qapp):
    from PyQt5.QtCore import QCoreApplication, QEvent

    _open_rgba(window)
    # Fold mode: wrap mode's box takes its buttons with it anyway.
    window.set_wrap_tool_options(False)
    window.select_tool("effect_brush")
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert window.options_strip._wrap_box is None
    count = len(window._key_tips)
    for _ in range(3):
        window.select_tool("pencil")
        window.select_tool("effect_brush")
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert len(window._key_tips) == count


def test_the_tools_panel_suffix_uses_the_shared_format(window):
    window.set_keybinds("tool-pencil", ("F11", ""))
    tip = window.tools_panel.buttons["pencil"].toolTip()
    assert key_suffix(("F11", "")) in tip
