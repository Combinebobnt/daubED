"""The Effect Brush in the window: it paints the values the operation's own
menu item would apply, it is reachable the way every stroke tool is, and its
Settings button edits those values without applying them."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QHBoxLayout, QLabel, QVBoxLayout

from daubed.core.availability import Availability
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.options import IntOption
from daubed.core.palette import Palette
from daubed.core.stamp import TIP_SQUARE
from daubed.ops import OPERATION_REGISTRY, OPERATIONS
from daubed.ops.base import MENU_EFFECTS, Operation
from daubed.tools import defaults
from daubed.tools.effect_brush import (
    FIXED_EFFECTS,
    FIXED_NO_SETTINGS,
    SETTINGS_COMMAND,
    EffectBrushTool,
    effect_choices,
    effect_label,
)
from daubed.tools.stroke import MAX_SIZE
from daubed.ui import main_window
from daubed.ui.brush_host import BrushHost
from daubed.ui.effect_brush_settings import (
    BRUSH_WINDOWS,
    EffectBrushSettingsWindow,
    LiveBrushSettings,
)
from daubed.ui.operation_dialog import OperationDialog
from daubed.ui.tool_window import ToolWindowKeys

SIDE = 48


def _noise_document() -> Document:
    pixels = np.random.default_rng(5).integers(0, 256, (SIDE, SIDE, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    return Document(
        size=Size(SIDE, SIDE), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _blurred(radius: int) -> np.ndarray:
    document = _noise_document()
    operation = OPERATIONS["blur"]()
    operation.set_option("radius", radius)
    assert operation.apply(document, operation.options)
    return document.layers[0].pixels


def _cover(window) -> None:
    """One full-strength Square dab over the whole image, as a recorded stroke."""
    window.select_tool("effect_brush")
    tool = window.canvas.tool
    for name, value in (
        ("effect", "blur"), ("size", MAX_SIZE), ("tip", TIP_SQUARE), ("hardness", 100),
    ):
        tool.set_option(name, value)
    ctx = window.canvas.tool_context()
    tool.on_press(ctx, SIDE // 2, SIDE // 2)
    tool.on_release(ctx, SIDE // 2, SIDE // 2)


def test_the_brush_paints_what_the_menu_item_would_apply_now(window):
    """Radius 4 is Blur's default. The window's Blur is moved to 1, as
    accepting its dialog would, and the brush follows with no option of its
    own to set."""
    window._adopt_document(_noise_document(), None)
    assert window._store_operation_values("blur", {"radius": 1})

    _cover(window)

    document = window._document
    assert (_blurred(1) != _blurred(4)).any()
    np.testing.assert_array_equal(document.layers[0].pixels, _blurred(1))
    assert [item.description for item in document.history.undo_items()] == [
        "Effect Brush (Blur)"
    ]


def test_the_brush_follows_the_menu_item_after_it_runs(window):
    """Running Effects > Blur at another radius moves what the brush paints:
    one copy of the values, the operation's. Undoing the run takes the image
    back and leaves the radius where the run put it."""
    window._adopt_document(_noise_document(), None)
    untouched = window._document.layers[0].pixels.copy()
    assert window._apply_operation("blur", {"radius": 2})
    window.undo()
    np.testing.assert_array_equal(window._document.layers[0].pixels, untouched)

    _cover(window)

    np.testing.assert_array_equal(window._document.layers[0].pixels, _blurred(2))


def test_the_window_knows_no_values_for_a_name_no_operation_answers_to(window):
    assert window.canvas.tool_context() is None
    window._adopt_document(_noise_document(), None)
    ctx = window.canvas.tool_context()
    assert ctx.operation_values("no_such_operation") is None
    assert window._store_operation_values("blur", {"radius": 3})
    operation, values = ctx.operation_values("blur")
    assert operation is window._operation("blur")
    assert values["radius"] == 3


def test_the_stored_default_tier_sees_an_operation_registered_later():
    """The tool-defaults cache holds the schema entries, Effect's choices
    among them, so it has to move when the operation registry does: no tool
    registers when an addon effect loads."""

    class LateEffect(Operation):
        name = "late_effect_defaults_probe"
        title = "Late For Defaults..."
        status_tip = "A probe."
        menu = MENU_EFFECTS

        def preview_window(self, values, document):
            return lambda rect: document.active_layer.pixels[rect.slices()]

        def apply(self, document, values):
            return False

    def offered() -> set[str]:
        (effect,) = (
            option for option in defaults.owned_options("effect_brush")
            if option.name == "effect"
        )
        return {name for name, _label in effect.choices}

    assert LateEffect.name not in offered()
    OPERATION_REGISTRY.register(LateEffect)
    try:
        assert LateEffect.name in offered()
    finally:
        OPERATION_REGISTRY.reset_addons()
    assert LateEffect.name not in offered()


# ----------------------------------------------------------------------
# The Settings button
# ----------------------------------------------------------------------


def _indexed_document() -> Document:
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, :3] = np.arange(8).reshape(-1, 1) * 30
    entries[:, 3] = 255
    entries[5, 3] = 0
    return Document(
        size=Size(SIDE, SIDE),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.full((SIDE, SIDE), 2, dtype=np.uint8), name="L0")],
        palette=Palette(entries=entries, trns_length=8),
    )


def _settings(window):
    return window._actions[SETTINGS_COMMAND]


def _no_dialog(monkeypatch) -> None:
    monkeypatch.setattr(
        OperationDialog, "exec_", lambda self: pytest.fail("opened a dialog")
    )


def test_the_strip_button_is_the_window_actions_own(window):
    """The registered command's QAction is the strip's button, so its key and
    the button cannot disagree about whether Settings can open. It sits on the
    window, where its key fires, and in no menu. The button wears the action's
    short text, since the strip already names the tool."""
    from tests.test_main_window import walk_actions

    action = _settings(window)
    assert action in window.actions()
    assert action not in walk_actions(window.menuBar())
    assert action.text() == "Effect Brush Settings..."
    assert EffectBrushTool.strip_commands == (SETTINGS_COMMAND,)

    window.select_tool("brush")
    assert window.options_strip.command_buttons == {}
    window.select_tool("effect_brush")
    (button,) = window.options_strip.command_buttons.values()
    assert button.defaultAction() is action
    assert button.text() == main_window.EFFECT_BRUSH_SETTINGS_SHORT

    # Disabled with no image, and the button follows the action both ways.
    assert not action.isEnabled() and not button.isEnabled()
    window._adopt_document(_noise_document(), None)
    assert action.isEnabled() and button.isEnabled()


def test_the_button_survives_a_strip_rebuild_in_either_mode(window):
    window.select_tool("effect_brush")
    for wrap in (False, True, False):
        window.options_strip.set_wrap(wrap)
        (button,) = window.options_strip.command_buttons.values()
        assert button.defaultAction() is _settings(window)


def _field(window, name):
    return window._effect_brush_window._resettable[name][1]


def test_an_edit_in_settings_stores_the_value_and_applies_nothing(window, monkeypatch):
    """Settings opens a window, not a modal dialog, and each edit is stored
    as it is made: the next stroke paints it with no OK to press."""
    _no_dialog(monkeypatch)
    window._adopt_document(_noise_document(), None)
    document = window._document
    before = document.layers[0].pixels.copy()
    assert window._operation("blur").option("radius") != 9

    _settings(window).trigger()
    brush_window = window._effect_brush_window
    assert isinstance(brush_window, EffectBrushSettingsWindow)
    # The menu row's trailing dots are dropped, as in every suffixed title.
    assert (
        brush_window.windowTitle() == f"{effect_label(OPERATIONS['blur'], 'blur')} (Effect Brush)"
    )
    _field(window, "radius").setValue(9)

    assert window._operation("blur").option("radius") == 9
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert document.history.undo_items() == ()
    assert window._last_effect is None

    _cover(window)
    np.testing.assert_array_equal(document.layers[0].pixels, _blurred(9))
    assert window._effect_brush_window is brush_window


def test_revert_and_close_put_the_values_back_and_leave_no_preview(window, monkeypatch):
    _no_dialog(monkeypatch)
    window._adopt_document(_noise_document(), None)
    document = window._document
    before = document.layers[0].pixels.copy()
    radius = window._operation("blur").option("radius")

    _settings(window).trigger()
    brush_window = window._effect_brush_window
    _field(window, "radius").setValue(9)
    assert window._operation("blur").option("radius") == 9
    brush_window.revert()
    assert window._operation("blur").option("radius") == radius
    assert _field(window, "radius").value() == radius

    brush_window._showing = True
    brush_window._push_preview()
    assert window.canvas.preview is not None
    brush_window.close()
    assert window._effect_brush_window is None
    assert window._operation("blur").option("radius") == radius
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert document.history.undo_items() == ()
    assert window.canvas.preview is None


def test_settings_opens_on_the_stored_seed_not_a_fresh_one(window, monkeypatch):
    """A seeded effect's own menu item draws a new seed each time it opens.
    Settings shows the one the brush is painting with."""
    _no_dialog(monkeypatch)
    assert "noise" in {name for name, _label in effect_choices()}
    window._adopt_document(_noise_document(), None)
    assert window._store_operation_values("noise", {"seed": 31337})
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", "noise")
    _settings(window).trigger()
    assert window._effect_brush_window.values()["seed"] == 31337
    assert window._operation("noise").option("seed") == 31337


class _StubBrushDialog(QDialog):
    """A hand-built dialog with no settings window class, as an addon's
    would be: Settings falls back to opening it modally."""

    def __init__(self, operation, document=None, parent=None, *, preview=None, layers=None):
        super().__init__(parent)
        self.setWindowTitle(operation.title)
        self._operation = operation

    def values(self) -> dict:
        return dict(self._operation.options)


class _StubDialogEffect(Operation):
    name = "stub_dialog_effect_probe"
    title = "Stub Dialog..."
    status_tip = "A probe."
    menu = MENU_EFFECTS
    dialog = "stub_brush_dialog_probe"

    def options_schema(self):
        return (IntOption(name="amount", label="Amount", minimum=0, maximum=100, default=10,
                          tip="How much.", slider=True),)

    def preview_window(self, values, document):
        return lambda rect: document.active_layer.pixels[rect.slices()]

    def apply(self, document, values):
        return False


@pytest.fixture
def stub_dialog(monkeypatch):
    """A registered brushable effect whose dialog key has no window class."""
    from daubed.ui import custom_dialogs

    monkeypatch.setitem(custom_dialogs.CUSTOM_DIALOGS, _StubDialogEffect.dialog, _StubBrushDialog)
    OPERATION_REGISTRY.register(_StubDialogEffect)
    try:
        yield _StubDialogEffect.name
    finally:
        OPERATION_REGISTRY.reset_addons()


def test_brush_windows_cover_the_decided_dialogs():
    """Written out, not read from the registry: a dialog gains a window class
    by a decision, and every other one falls back to its modal dialog. Every
    built-in brushable effect has one, so none reaches the modal fallback."""
    from daubed.tools.effect_brush import brushable

    assert sorted(BRUSH_WINDOWS) == [
        "", "apply_colormap", "apply_translation", "channel_mixer", "dither",
        "edge_detection", "hue_saturation", "levels", "match_colours", "shift_to_target",
        "threshold", "white_balance",
    ]
    builtin = {"", *(cls.dialog for cls in OPERATIONS.values() if brushable(cls))}
    assert set(BRUSH_WINDOWS) == builtin
    assert BRUSH_WINDOWS[""] is EffectBrushSettingsWindow
    for window_class in BRUSH_WINDOWS.values():
        assert issubclass(window_class, LiveBrushSettings)


def test_an_effect_with_no_window_class_still_opens_its_dialog_modally(
    window, stub_dialog, monkeypatch,
):
    """Settings opens it as before, and accepting stores its values."""
    assert _StubDialogEffect.dialog not in BRUSH_WINDOWS
    window._adopt_document(_noise_document(), None)
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", stub_dialog)
    opened = []

    def accept(dialog):
        opened.append(dialog)
        return QDialog.Accepted

    monkeypatch.setattr(_StubBrushDialog, "exec_", accept)
    monkeypatch.setattr(_StubBrushDialog, "values", lambda self: {"amount": 37})
    _settings(window).trigger()

    assert len(opened) == 1
    assert opened[0].windowTitle() == "Stub Dialog (Effect Brush)"
    assert window._effect_brush_window is None
    assert window._operation(stub_dialog).option("amount") == 37
    assert window.canvas.preview is None


def test_settings_greys_with_the_reason_where_it_cannot_open(window, monkeypatch):
    """The reason is on both tips, as a strip field's is: the status bar
    reads one and the strip button's tooltip the other. A refused trigger
    (a script, a stale state) says the same thing and opens nothing."""
    _no_dialog(monkeypatch)
    action = _settings(window)

    def refused(reason: str) -> None:
        assert not action.isEnabled()
        assert action.statusTip() == action.toolTip() == reason
        window.effect_brush_settings()
        assert window.status_message == reason
        # A wrongly opened window never calls `exec_`, so ask for it by name.
        assert window._effect_brush_window is None

    refused(main_window.EFFECT_BRUSH_SETTINGS_NEEDS_IMAGE)

    # Blur, the default effect, cannot open on an indexed image. Asked before
    # the tool was ever selected: the action can carry a key.
    window._adopt_document(_indexed_document(), None)
    blur_reason = window._operation("blur").can_open(window._document).reason
    assert blur_reason
    refused(blur_reason)

    window._adopt_document(_noise_document(), None)
    assert action.isEnabled()
    assert action.statusTip() == action.toolTip() == main_window.EFFECT_BRUSH_SETTINGS_TIP

    # Moving the Effect combo re-asks: Invert has nothing to set.
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", "invert")
    label = effect_label(OPERATIONS["invert"], "invert")
    refused(main_window.EFFECT_BRUSH_NO_SETTINGS.format(label=label))
    window.options_strip.set_option("effect", "blur")
    assert action.isEnabled()

    # A fixed entry has only Strength, though its operation has a dialog.
    for fixed in FIXED_EFFECTS:
        window.options_strip.set_option("effect", fixed.key)
        refused(FIXED_NO_SETTINGS.format(label=fixed.label))
    window.options_strip.set_option("effect", "blur")
    assert action.isEnabled()

    # A stored default reaches the brush while another tool is active.
    window.select_tool("brush")
    window.set_tool_option_default("effect_brush", "effect", "invert")
    assert not action.isEnabled()
    window.set_tool_option_default("effect_brush", "effect", "blur")
    assert action.isEnabled()


def test_settings_refuses_while_a_canvas_edit_is_pending(window, monkeypatch):
    _no_dialog(monkeypatch)
    window._adopt_document(_noise_document(), None)
    monkeypatch.setattr(
        type(window.canvas), "tool_has_uncommitted_change", property(lambda self: True)
    )
    window.effect_brush_settings()
    assert window.status_message == main_window.FINISH_CANVAS_EDIT
    assert window._effect_brush_window is None


def test_settings_opens_for_a_colour_effect_inside_a_selection_on_indexed(window, monkeypatch):
    """The brush paints a colour effect inside a selection on an indexed
    image, where the effect's menu item refuses, so its settings must be
    reachable there too, and an edit must store them."""
    from daubed.core.geometry import Rect
    from daubed.core.selection import Selection

    _no_dialog(monkeypatch)
    document = _indexed_document()
    document.selection = Selection.from_rect(Rect(4, 4, 20, 20))
    window._adopt_document(document, None)
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", "brightness_contrast")
    operation = window._operation("brightness_contrast")
    assert not operation.can_open(document).enabled
    assert not window._operation_actions["brightness_contrast"].isEnabled()
    before = document.layers[0].pixels.copy()
    palette = document.palette

    assert _settings(window).isEnabled()
    _settings(window).trigger()
    brush_window = window._effect_brush_window
    assert brush_window is not None and brush_window._document is not document
    _field(window, "brightness").setValue(30)

    assert operation.option("brightness") == 30
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert document.palette is palette and document.selection is not None
    assert document.history.undo_items() == ()

    # A window effect that cannot open on indexed stays refused there, and
    # the open window goes with it.
    window.options_strip.set_option("effect", "blur")
    assert not _settings(window).isEnabled()
    assert window._effect_brush_window is None


# ----------------------------------------------------------------------
# The settings window, live
# ----------------------------------------------------------------------


def _activate(brush_window) -> None:
    QApplication.sendEvent(brush_window, QEvent(QEvent.WindowActivate))


def _deactivate(brush_window) -> None:
    QApplication.sendEvent(brush_window, QEvent(QEvent.WindowDeactivate))


def _open_on(window, effect: str = "blur", document=None):
    window._adopt_document(document if document is not None else _noise_document(), None)
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", effect)
    _settings(window).trigger()
    brush_window = window._effect_brush_window
    assert brush_window is not None
    return brush_window


def _press_canvas(window):
    """Press the canvas over the image, as a real stroke starts. The caller
    releases (`no_held_mouse_button` fails a leaked press)."""
    window.resize(900, 700)
    window.canvas.center_on_image()
    viewport = window.canvas.viewport()
    point = viewport.rect().center()
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, point)
    return viewport, point


class _Capped(Operation):
    """A generated, brushable effect whose `can_run` refuses an amount over
    50: no built-in one refuses by value alone."""

    name = "capped_effect_probe"
    title = "Capped..."
    status_tip = "A probe."
    menu = MENU_EFFECTS

    def options_schema(self):
        return (IntOption(name="amount", label="Amount", minimum=0, maximum=100, default=10,
                          tip="How much.", slider=True),)

    def set_option(self, name, value):
        # Rounds down to even: a store that moves the value it was handed.
        super().set_option(name, value - value % 2 if name == "amount" else value)

    def can_run(self, document, values=None):
        values = self.options if values is None else values
        if values.get("amount", 0) > 50:
            return Availability(False, "Amount over 50 is refused.")
        return super().can_run(document, values)

    def preview_window(self, values, document):
        return lambda rect: document.active_layer.pixels[rect.slices()]

    def apply(self, document, values):
        return False


@pytest.fixture
def capped():
    OPERATION_REGISTRY.register(_Capped)
    try:
        yield _Capped.name
    finally:
        OPERATION_REGISTRY.reset_addons()


def test_each_edit_paints_on_the_next_stroke(window, monkeypatch):
    _no_dialog(monkeypatch)
    brush_window = _open_on(window)
    document = window._document
    _field(window, "radius").setValue(2)
    assert document.history.undo_items() == ()
    _cover(window)
    np.testing.assert_array_equal(document.layers[0].pixels, _blurred(2))
    window.undo()

    _field(window, "radius").setValue(6)
    _cover(window)
    np.testing.assert_array_equal(document.layers[0].pixels, _blurred(6))
    assert window._effect_brush_window is brush_window


def test_a_refused_value_is_not_stored_and_shows_why_with_no_preview(window, capped):
    brush_window = _open_on(window, capped)
    operation = window._operation(capped)
    field = _field(window, "amount")
    _activate(brush_window)
    field.setValue(40)
    assert operation.option("amount") == 40
    assert window.canvas.preview is not None

    field.setValue(70)
    assert operation.option("amount") == 40
    assert brush_window.values_refusal_label.isVisibleTo(brush_window)
    assert brush_window.values_refusal_label.text() == "Amount over 50 is refused."
    assert window.canvas.preview is None

    field.setValue(30)
    assert operation.option("amount") == 30
    assert not brush_window.values_refusal_label.isVisibleTo(brush_window)


def test_revert_and_restore_defaults_store_what_they_show(window):
    brush_window = _open_on(window)
    operation = window._operation("blur")
    opened = operation.option("radius")
    _field(window, "radius").setValue(opened + 5)
    brush_window.revert()
    assert operation.option("radius") == opened
    _field(window, "radius").setValue(opened + 5)
    brush_window._restore_defaults()
    (radius,) = operation.options_schema()
    assert operation.option("radius") == radius.default


def test_a_canvas_press_takes_the_preview_down_with_the_window_still_active(window):
    brush_window = _open_on(window)
    _activate(brush_window)
    assert window.canvas.preview is not None
    viewport, point = _press_canvas(window)
    try:
        assert window.canvas.stroke_in_progress
        # No deactivate was sent, and the sync the press set off left it down.
        assert window.canvas.preview is None
        window._sync_effect_brush_settings()
        assert window.canvas.preview is None
    finally:
        QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, point)
    assert window._effect_brush_window is brush_window


def test_the_preview_follows_activation_playback_and_close(window, monkeypatch):
    brush_window = _open_on(window)
    assert window.canvas.preview is None
    _activate(brush_window)
    assert window.canvas.preview is not None
    _deactivate(brush_window)
    assert window.canvas.preview is None

    _activate(brush_window)
    window._set_playing(True)
    assert window.canvas.preview is None

    monkeypatch.setattr(type(window), "is_playing", property(lambda self: True))
    _activate(brush_window)
    assert window.canvas.preview is None
    monkeypatch.undo()

    _activate(brush_window)
    assert window.canvas.preview is not None
    brush_window.close()
    assert window.canvas.preview is None


def test_a_clear_never_takes_down_another_dialogs_preview(window):
    brush_window = _open_on(window)
    _activate(brush_window)
    other = object()
    window.canvas.set_preview(other)
    _deactivate(brush_window)
    assert window.canvas.preview is other
    window.canvas.set_preview(None)


def test_an_undo_while_showing_rebuilds_the_preview(window):
    brush_window = _open_on(window)
    _cover(window)
    _activate(brush_window)
    before = window.canvas.preview
    assert before is not None
    window.undo()
    after = window.canvas.preview
    assert after is not None and after is not before


def test_an_effect_change_replaces_the_window_in_place(window, monkeypatch):
    brush_window = _open_on(window)
    brush_window.move(123, 77)
    position = brush_window.pos()
    window.options_strip.set_option("effect", "noise")
    replacement = window._effect_brush_window
    assert replacement is not None and replacement is not brush_window
    assert replacement._operation is window._operation("noise")
    assert replacement.pos() == position
    assert replacement.size() == replacement.sizeHint()

    # An unchanged context builds nothing, however often it is asked.
    window._sync_effect_brush_settings()
    window._sync_effect_brush_settings()
    assert window._effect_brush_window is replacement


def test_a_replacement_takes_activation_only_if_the_old_window_had_it(window, monkeypatch):
    from daubed.ui.effect_brush_settings import EffectBrushSettingsWindow as Shown

    activated = []
    monkeypatch.setattr(Shown, "activateWindow", lambda self: activated.append(self))
    _open_on(window)
    activated.clear()
    monkeypatch.setattr(Shown, "isActiveWindow", lambda self: False)
    window.options_strip.set_option("effect", "noise")
    assert activated == []
    monkeypatch.setattr(Shown, "isActiveWindow", lambda self: True)
    window.options_strip.set_option("effect", "blur")
    assert activated == [window._effect_brush_window]


def _indexed_two_layers() -> Document:
    from daubed.core.geometry import Rect
    from daubed.core.selection import Selection

    document = _indexed_document()
    document.layers.append(Layer(pixels=np.full((SIDE, SIDE), 3, dtype=np.uint8), name="L1"))
    document.selection = Selection.from_rect(Rect(4, 4, 20, 20))
    return document


def test_an_active_layer_switch_rebuilds_over_the_new_layer(window):
    brush_window = _open_on(window, "brightness_contrast", _indexed_two_layers())
    document = window._document
    _activate(brush_window)
    first = window.canvas.preview
    assert first is not None and first.layer_uid == document.active_layer.uid
    target = 0 if document.active_index == 1 else 1
    window.layers_panel.select_layer(target)
    assert document.active_index == target
    replacement = window._effect_brush_window
    assert replacement is not None and replacement is not brush_window
    _activate(replacement)
    assert window.canvas.preview.layer_uid == document.active_layer.uid


def _rgba_two_layers() -> Document:
    document = _noise_document()
    document.layers.append(Layer(pixels=document.layers[0].pixels[::-1].copy(), name="L1"))
    return document


def test_the_tab_showing_survives_a_layer_switch_replacement(window):
    """Values are stored live, so only what is showing has to be carried."""
    brush_window = _open_on(window, "sine_wave", _rgba_two_layers())
    assert brush_window.tabs.count() == 2 and brush_window.tabs.currentIndex() == 0
    brush_window.tabs.setCurrentIndex(1)
    document = window._document
    window.layers_panel.select_layer(0 if document.active_index == 1 else 1)
    replacement = window._effect_brush_window
    assert replacement is not None and replacement is not brush_window
    assert replacement.tabs.currentIndex() == 1

    # Another effect is a new form, opening on its first tab.
    window.options_strip.set_option("effect", "gradient_map")
    assert window._effect_brush_window.tabs.currentIndex() == 0


def test_the_tab_showing_survives_a_replacement_by_the_settings_press(window):
    """A Settings press finding the context moved rebuilds the window too."""
    brush_window = _open_on(window, "sine_wave", _rgba_two_layers())
    brush_window.tabs.setCurrentIndex(1)
    document = window._document
    # Moved behind the window's back: no signal, so no sync rebuilds first.
    document.active_index = 0 if document.active_index == 1 else 1
    assert window._effect_brush_window is brush_window
    _settings(window).trigger()
    replacement = window._effect_brush_window
    assert replacement is not None and replacement is not brush_window
    assert replacement.tabs.currentIndex() == 1


def test_the_window_closes_where_settings_would_not_open(window, stub_dialog, monkeypatch):
    _open_on(window)
    window.options_strip.set_option("effect", FIXED_EFFECTS[0].key)
    assert window._effect_brush_window is None

    _open_on(window)
    # An effect with no window class: closed, and no modal dialog from the sync.
    monkeypatch.setattr(QDialog, "exec_", lambda self: pytest.fail("opened a dialog"))
    window.options_strip.set_option("effect", stub_dialog)
    assert window._effect_brush_window is None

    _open_on(window)
    window.close_document(0)
    assert window._effect_brush_window is None


def test_leaving_the_tool_closes_it_and_another_tools_open_keeps_it(window):
    _open_on(window)
    window.select_tool("brush")
    assert window._effect_brush_window is None

    # Opened while another tool is active (a key, a stored default), it stays.
    _settings(window).trigger()
    brush_window = window._effect_brush_window
    assert brush_window is not None
    window._sync_effect_brush_settings()
    window.select_tool("pencil")
    assert window._effect_brush_window is brush_window


def test_a_stroke_in_progress_does_not_close_it(window):
    brush_window = _open_on(window)
    viewport, point = _press_canvas(window)
    try:
        assert window.canvas.stroke_in_progress
        window._sync_effect_brush_settings()
        assert window._effect_brush_window is brush_window
    finally:
        QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, point)
    assert window._effect_brush_window is brush_window


def test_text_typed_and_not_committed_is_not_stored_by_a_replacement(window):
    brush_window = _open_on(window, "brightness_contrast", _indexed_two_layers())
    operation = window._operation("brightness_contrast")
    stored = operation.option("brightness")
    brush_window.show()
    spin = _field(window, "brightness").spin
    spin.setFocus()
    spin.lineEdit().selectAll()
    spin.lineEdit().insert(str(stored + 17))
    assert operation.option("brightness") == stored
    document = window._document
    window.layers_panel.select_layer(0 if document.active_index == 1 else 1)
    assert window._effect_brush_window is not brush_window
    QApplication.processEvents()
    assert operation.option("brightness") == stored


def test_values_stored_elsewhere_reshow_on_activate(window, capped):
    brush_window = _open_on(window, capped)
    field = _field(window, "amount")
    assert window._store_operation_values(capped, {"amount": 26})
    assert field.value() != 26
    _activate(brush_window)
    assert field.value() == 26

    # A refused draft is the form's, not someone else's edit: it survives.
    field.setValue(70)
    _deactivate(brush_window)
    _activate(brush_window)
    assert field.value() == 70
    assert window._operation(capped).option("amount") == 26


def test_a_value_the_operation_moves_does_not_count_as_moved(window, capped, monkeypatch):
    brush_window = _open_on(window, capped)
    _field(window, "amount").setValue(31)
    assert window._operation(capped).option("amount") == 30
    applied = []
    monkeypatch.setattr(brush_window, "_apply_preset", lambda values: applied.append(values))
    _activate(brush_window)
    assert applied == []


def test_levels_are_recounted_on_activate_only_after_the_image_moved(window, monkeypatch):
    from daubed.core import histogram

    brush_window = _open_on(window, "curves")
    assert brush_window._histogram_fields
    counts = []
    real = histogram.tone_histograms
    monkeypatch.setattr(histogram, "tone_histograms", lambda doc: counts.append(doc) or real(doc))
    _activate(brush_window)
    assert counts == []
    window._document.active_layer.touch()
    _activate(brush_window)
    assert len(counts) == 1
    _activate(brush_window)
    assert len(counts) == 1
    window.select_all()
    _activate(brush_window)
    assert len(counts) == 2


def test_return_in_a_spin_box_keeps_the_window_and_commits_nothing(window, qapp, monkeypatch):
    """With a selection Commit is live, and with the window really active its
    key could fire; the window claims Return instead."""
    window.show()
    brush_window = _open_on(window)
    window.select_all()
    assert window._actions["edit-commit"].isEnabled()
    commits = []
    window._actions["edit-commit"].triggered.connect(lambda *_: commits.append(1))
    brush_window.show()
    brush_window.activateWindow()
    qapp.processEvents()
    assert qapp.activeWindow() is brush_window
    spin = _field(window, "radius").spin
    spin.setFocus()
    spin.lineEdit().selectAll()
    spin.lineEdit().insert("7")
    QTest.keyClick(spin, Qt.Key_Return)
    assert window._effect_brush_window is brush_window and brush_window.isVisible()
    assert window._operation("blur").option("radius") == 7
    assert commits == []


def test_escape_closes_the_window(window):
    brush_window = _open_on(window)
    brush_window.show()
    QTest.keyClick(brush_window, Qt.Key_Escape)
    assert window._effect_brush_window is None


def test_it_is_disabled_while_an_operation_runs_and_settings_refuses(window):
    brush_window = _open_on(window)
    window._operation_running = True
    try:
        assert not brush_window.isEnabled()
        brush_window.close()
        _settings(window).trigger()
        assert window._effect_brush_window is None
    finally:
        window._operation_running = False
    _settings(window).trigger()
    assert window._effect_brush_window is not None
    assert window._effect_brush_window.isEnabled()


def test_a_tool_letter_from_the_window_switches_tool_and_closes_it(window, qapp):
    window.show()
    brush_window = _open_on(window)
    brush_window.show()
    brush_window.activateWindow()
    qapp.processEvents()
    assert qapp.activeWindow() is brush_window
    spin = _field(window, "radius").spin
    spin.setFocus()
    QTest.keyClick(spin, Qt.Key_B)
    assert window.canvas.tool.name == "brush"
    assert window._effect_brush_window is None


def test_a_replacement_for_an_inactive_window_shows_without_activating(window):
    """A bare `show()` activates a tool window, taking focus off the canvas.
    The attribute is what stops that (offscreen ignores it: an xcb check)."""
    from PyQt5.QtCore import Qt as QtFlags

    _open_on(window)
    window.options_strip.set_option("effect", "noise")
    assert window._effect_brush_window.testAttribute(QtFlags.WA_ShowWithoutActivating)


def test_an_undo_takes_the_preview_down_before_it_writes(window, monkeypatch):
    """A build reading the layer is joined before history writes it."""
    brush_window = _open_on(window)
    _cover(window)
    _activate(brush_window)
    assert window.canvas.preview is not None
    seen = []
    history = window._document.history
    real_undo = history.undo
    monkeypatch.setattr(
        history, "undo", lambda doc: seen.append(window.canvas.preview) or real_undo(doc)
    )
    window.undo()
    assert seen == [None]
    assert window.canvas.preview is not None


def test_a_run_takes_the_preview_down_and_none_is_built_during_it(window):
    brush_window = _open_on(window)
    _activate(brush_window)
    assert window.canvas.preview is not None
    window._operation_running = True
    try:
        assert window.canvas.preview is None
        brush_window.refresh_preview()
        assert window.canvas.preview is None
    finally:
        window._operation_running = False


def test_an_edit_while_inactive_does_not_put_the_preview_up(window):
    """A spin box commits on focus-out after the window went inactive."""
    brush_window = _open_on(window)
    _activate(brush_window)
    _deactivate(brush_window)
    _field(window, "radius").setValue(9)
    assert window._operation("blur").option("radius") == 9
    assert window.canvas.preview is None


class _PlainHost(BrushHost, QDialog):
    """The smallest hand-built dialog meeting the window's contract: its own
    layout, no `values_refusal_label`, one value tail, and a refusal of its
    own for an amount over 80 (shown, in a real one, in its own label)."""

    def __init__(self, operation, document=None, parent=None, *, preview=None):
        super().__init__(parent)
        self._operation = operation
        self._document = document
        self._values = dict(operation.options)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Amount"))
        row = QHBoxLayout()
        row.addWidget(self._make_buttons())
        layout.addLayout(row)
        self.stored_drafts = 0

    def _draft_refusal(self) -> str:
        return "Over 80." if self._values["amount"] > 80 else ""

    def _draft_stored(self) -> None:
        self.stored_drafts += 1

    def set_amount(self, value: int) -> None:
        self._values["amount"] = value
        self._values_changed()
        self._push_preview()

    def _apply_preset(self, values: dict) -> None:
        self._values.update(values)
        self._values_changed()

    def _restore_defaults(self) -> None:
        self._apply_preset({"amount": 10})

    def _push_preview(self) -> None:
        pass


class _PlainWindow(LiveBrushSettings, ToolWindowKeys, _PlainHost):
    pass


def _plain_window(operation, refusal: str = ""):
    stored = []

    def store(values):
        if not refusal:
            operation.set_option("amount", values["amount"])
            stored.append(values)
        return refusal

    window = _PlainWindow(
        operation, None, None, store=store, preview=lambda spec: None,
        current_preview=lambda: None, may_preview=lambda: True,
    )
    return window, stored


def test_a_plain_host_gets_a_store_refusal_label_above_its_buttons(qapp):
    operation = _Capped()
    window, stored = _plain_window(operation, refusal="Refused by the store.")
    label = window._store_refusal_label
    layout = window._brush_buttons.parentWidget().layout()
    row = layout.itemAt(1).layout()
    assert row.itemAt(0).widget() is label and row.itemAt(1).widget() is window._brush_buttons
    assert not label.isVisibleTo(window)
    window.set_amount(20)
    assert label.isVisibleTo(window) and label.text() == "Refused by the store."
    assert stored == [] and window.stored_drafts == 0
    window.done(QDialog.Rejected)


def test_a_draft_the_dialog_refuses_is_not_stored_and_shows_no_second_reason(qapp):
    operation = _Capped()
    window, stored = _plain_window(operation)
    assert stored == []
    window.set_amount(30)
    assert stored == [{"amount": 30}] and window.stored_drafts == 1
    window.set_amount(90)
    assert stored == [{"amount": 30}] and window.stored_drafts == 1
    assert window._refused == "Over 80."
    assert not window._store_refusal_label.isVisibleTo(window)
    window.revert()
    assert operation.option("amount") == 10
    window.done(QDialog.Rejected)


def test_stores_opening_draft_stores_once_at_open_and_reverts_to_it(qapp, monkeypatch):
    operation = _Capped()
    monkeypatch.setattr(_PlainHost, "stores_opening_draft", True)
    real_init = _PlainHost.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        self._values["amount"] = 44  # A remembered value replaced at open.

    monkeypatch.setattr(_PlainHost, "__init__", init)
    window, stored = _plain_window(operation)
    assert stored == [{"amount": 44}]
    window.set_amount(60)
    window.revert()
    assert operation.option("amount") == 44
    window.done(QDialog.Rejected)


def test_unticking_preview_never_clears_another_dialogs_preview(window):
    brush_window = _open_on(window)
    _activate(brush_window)
    other = object()
    window.canvas.set_preview(other)
    brush_window.preview_box.setChecked(False)
    assert window.canvas.preview is other
    window.canvas.set_preview(None)


def test_the_tip_says_a_dialog_with_no_window_class_opens_modally(window, stub_dialog):
    window._adopt_document(_noise_document(), None)
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", stub_dialog)
    assert _settings(window).statusTip() == main_window.EFFECT_BRUSH_SETTINGS_MODAL_TIP
    window.options_strip.set_option("effect", "blur")
    assert _settings(window).statusTip() == main_window.EFFECT_BRUSH_SETTINGS_TIP
