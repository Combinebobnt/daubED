"""The command registry, and the guard that moving 23 shortcuts into it changed
none of them.

**`SHIPPED_SHORTCUTS` was written from the source as it stood before the
registry existed**, by reading every `_add_action` call, and it is deliberately
a literal rather than anything derived. A table generated from the registry and
then compared against the registry proves only that the registry equals itself;
the whole risk of the move is that one key quietly changes, and only a
hand-copied expectation can catch that.

Do not regenerate this table. If a default genuinely changes, change it here
too, in the same commit, so the diff shows a shortcut moving rather than a test
following the code.
"""

from __future__ import annotations

import pytest
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QAction

from daubed.ui import command_registry, main_window
from daubed.ui.main_window import MainWindow

#: Every keyed action in the program before the registry, and the shortcut
#: literal it carried inline. `""` means the action existed with no shortcut.
SHIPPED_SHORTCUTS = {
    "file-open": "Ctrl+O",
    "file-save": "Ctrl+S",
    "file-save-as": "Ctrl+Shift+S",
    "file-close": "Ctrl+W",
    "edit-undo": "Ctrl+Z",
    "edit-redo": "Ctrl+Shift+Z",
    "edit-select-all": "Ctrl+A",
    "edit-deselect": "Ctrl+D",
    "view-zoom-in": "Ctrl++",
    "view-zoom-out": "Ctrl+-",
    "view-zoom-actual": "Ctrl+0",
    "view-zoom-fit": "Ctrl+B",
    "view-grid": "",
    "layer-visibility": "",
    "layer-rename": "",
    "layer-raise": "Ctrl+PgUp",
    "layer-lower": "Ctrl+PgDown",
    "layer-add": "Ctrl+Shift+N",
    "layer-duplicate": "Ctrl+Shift+D",
    "layer-delete": "",
    "layer-merge": "Ctrl+M",
    "palette-recolour": "",
    "palette-primary": "",
    "palette-to-rgba": "",
    "palette-to-indexed": "",
}

#: Actions that carried a shortcut but no id, so nothing could enumerate them.
#: `E&xit` held `Ctrl+Q` and was not in `_actions` at all; About had neither.
#: Both gain ids with the registry, which is what makes `_actions` complete.
NEWLY_KEYED = {
    "file-exit": "Ctrl+Q",
    "help-about": "",
}


def test_every_shipped_shortcut_survived_the_move_into_the_registry(window):
    """The one guard on a wide mechanical change to shipped chrome.

    Compared as `QKeySequence`, not as text: Qt normalises a sequence when it
    parses one, so asserting on `toString()` would compare the registry's
    spelling rather than the key it actually binds.
    """
    for command_id, literal in SHIPPED_SHORTCUTS.items():
        action = window._actions[command_id]
        assert action.shortcut() == QKeySequence(literal), (
            f"{command_id} used to bind {literal!r} and now binds "
            f"{action.shortcut().toString()!r}"
        )


def test_the_two_previously_unkeyed_actions_are_now_addressable(window):
    """`E&xit` in particular: it had a shortcut and no id, so an editor walking
    `_actions` could not have found the one action it most needed to."""
    for command_id, literal in NEWLY_KEYED.items():
        action = window._actions[command_id]
        assert action.shortcut() == QKeySequence(literal)


def test_centre_image_is_registered_in_view_without_a_default_key():
    command = command_registry.by_id()["view-centre"]
    assert command.label == "Centre Image"
    assert command.default == ""
    assert command_registry.section_of(command.id) == "View"


def test_every_command_in_the_registry_has_an_action_behind_it(window):
    """A registry row with no action is a keybind row that edits nothing, and
    it looks exactly like one that works."""
    for command in command_registry.commands():
        assert command.id in window._actions, f"{command.id} has no action"


def test_the_registry_label_matches_the_text_its_action_actually_shows(window, macro_dir):
    """The registry carries a display label and the menu carries its own
    ampersanded text, so the two could drift. This is what stops them.

    **Menu, tool, palette and macro actions alike**: every command in the
    registry, since every surface builds a QAction whose text a user reads. The
    mnemonic ampersand is a fact about a menu rather than about the command, so
    it is stripped before comparing rather than stored in the registry. Stripped
    the way Qt reads it, `&&` as a literal ampersand, since a macro's title is
    the user's own text and may hold one.

    The name the keybind lists show (`listed_label`) is the menu text too,
    except on the `LISTED_WITH_CONTEXT` rows, which get exactly the name
    listed there.
    """
    import re

    from daubed import macro_store
    from daubed.ops.macro import Macro, MacroStep

    macro_store.save(Macro("ab", "A & B", (MacroStep("invert"),)), macro_dir)
    window.reload_macros()
    assert "macro-run-ab" in command_registry.by_id()
    for command in command_registry.commands():
        shown = re.sub(r"&(.)", r"\1", window._actions[command.id].text())
        assert shown == command.label, (
            f"{command.id} shows {shown!r} but the registry calls it "
            f"{command.label!r}"
        )
        listed = LISTED_WITH_CONTEXT.get(command.id, shown)
        assert command.listed_label == listed, (
            f"{command.id} is listed as {command.listed_label!r}, not {listed!r}"
        )


#: The only rows the keybind editor and the Keyboard Shortcuts window name
#: differently from their menu text, and the name each gets. Written out, so
#: a context added to any other row turns the test above red.
LISTED_WITH_CONTEXT = {
    "view-tile-none": "Tiling: None",
    "view-tile-h": "Tiling: Horizontal",
    "view-tile-v": "Tiling: Vertical",
    "view-tile-both": "Tiling: Both",
}


def test_a_row_with_a_context_is_a_radio_item(window):
    """`Command.context` is for an exclusive choice whose menu text only names
    the choice; a plain command or toggle names itself and needs none."""
    with_context = [c for c in command_registry.commands() if c.context]
    assert {c.id for c in with_context} == set(LISTED_WITH_CONTEXT)
    for command in with_context:
        action = window._actions[command.id]
        group = action.actionGroup()
        assert action.isCheckable() and group is not None and group.isExclusive(), command.id


def test_the_whole_image_geometry_keys_are_the_ones_that_were_decided():
    """Written out rather than read from the registry, the same reason
    `SHIPPED_SHORTCUTS` and `test_the_tool_keys_are_the_ones_that_were_decided`
    are: a table taken from the registry and compared against the registry
    proves only that the registry equals itself."""
    ids = {
        "image-crop",
        "image-trim",
        "image-resize",
        "image-canvas-size",
        "image-offset",
        "image-flip-h",
        "image-flip-v",
        "image-rotate-cw",
        "image-rotate-ccw",
        "image-rotate-180",
    }
    bound = {
        command.id: command.default
        for command in command_registry.commands()
        if command.id in ids
    }
    assert bound == {
        "image-crop": "Ctrl+Shift+X",
        # Asked for by users; pairs with Crop to Selection's Ctrl+Shift+X.
        "image-trim": "Ctrl+Alt+X",
        "image-resize": "Ctrl+R",
        "image-canvas-size": "Ctrl+Shift+R",
        # Unbound, like the flips: it is a texture-authoring step rather than
        # an everyday one, and no editor this follows ships a key for it.
        "image-offset": "",
        "image-flip-h": "",
        "image-flip-v": "",
        "image-rotate-cw": "Ctrl+H",
        "image-rotate-ccw": "Ctrl+G",
        # Unbound, matching Paint.NET, which has no key for this either.
        "image-rotate-180": "",
    }


def test_the_layer_geometry_keys_are_the_ones_that_were_decided():
    """The Layers menu's per-layer flip, rotate and offset all ship unbound:
    the image flips ship unbound too, and the image rotates already hold
    Ctrl+H and Ctrl+G. Written out for the reason the table above gives."""
    ids = {
        "layer-flip-h",
        "layer-flip-v",
        "layer-rotate-cw",
        "layer-rotate-ccw",
        "layer-rotate-180",
        "layer-offset",
    }
    bound = {
        command.id: command.default
        for command in command_registry.commands()
        if command.id in ids
    }
    assert bound == {
        "layer-flip-h": "",
        "layer-flip-v": "",
        "layer-rotate-cw": "",
        "layer-rotate-ccw": "",
        "layer-rotate-180": "",
        "layer-offset": "",
    }
    assert {command_registry.section_of(command_id) for command_id in ids} == {"Layers"}


def test_the_layer_stack_move_keys_are_the_ones_that_were_decided():
    """Raise and Lower on Ctrl+PgUp/PgDown, Krita's pair; the two moves to an
    end add Shift to them. Written out for the reason the tables above give."""
    ids = {"layer-raise", "layer-lower", "layer-move-top", "layer-move-bottom"}
    bound = {
        command.id: (command.label, command.default)
        for command in command_registry.commands()
        if command.id in ids
    }
    assert bound == {
        "layer-raise": ("Raise Layer", "Ctrl+PgUp"),
        "layer-lower": ("Lower Layer", "Ctrl+PgDown"),
        "layer-move-top": ("Move Layer to Top", "Ctrl+Shift+PgUp"),
        "layer-move-bottom": ("Move Layer to Bottom", "Ctrl+Shift+PgDown"),
    }
    assert {command_registry.section_of(command_id) for command_id in ids} == {"Layers"}


def test_the_layer_group_keys_are_the_ones_that_were_decided():
    ids = {"layer-group", "layer-ungroup"}
    assert {c.id: (c.label, c.default) for c in command_registry.commands() if c.id in ids} == {
        "layer-group": ("Group Layers", ""),
        "layer-ungroup": ("Ungroup Layers", ""),
    }
    assert {command_registry.section_of(key) for key in ids} == {"Layers"}


def test_the_frame_keys_are_the_ones_that_were_decided():
    """Frame stepping on bare `,` and `.`, Aseprite's keys; the onion toggle
    and playback ship unbound."""
    ids = {"frame-prev", "frame-next", "view-onion-skin", "frame-play"}
    bound = {
        command.id: command.default
        for command in command_registry.commands()
        if command.id in ids
    }
    assert bound == {
        "frame-prev": ",",
        "frame-next": ".",
        "view-onion-skin": "",
        "frame-play": "",
    }
    assert command_registry.section_of("frame-prev") == "Frames"


def test_the_navigation_keys_are_the_ones_that_were_decided():
    """The deterministic layer, image and frame targets. Alt+] and Alt+[ pair
    with Raise/Lower's Ctrl forms; Home/End avoid a layout-dependent
    Shift+bracket. Images and frames ship unbound."""
    ids = {
        "layer-select-above",
        "layer-select-below",
        "layer-select-top",
        "layer-select-bottom",
        "file-first-document",
        "file-last-document",
        "frame-first",
        "frame-last",
    }
    bound = {
        command.id: (command.default, command.secondary)
        for command in command_registry.commands()
        if command.id in ids
    }
    assert bound == {
        "layer-select-above": ("Alt+]", ""),
        "layer-select-below": ("Alt+[", ""),
        "layer-select-top": ("Alt+Home", ""),
        "layer-select-bottom": ("Alt+End", ""),
        "file-first-document": ("", ""),
        "file-last-document": ("", ""),
        "frame-first": ("", ""),
        "frame-last": ("", ""),
    }
    assert {command_registry.section_of(command_id) for command_id in ids} == {
        "Layers", "File", "Frames",
    }


def test_every_macro_command_is_a_registry_row_under_the_same_name():
    """A macro file and the keybind editor name a command the same way."""
    from daubed.ops.macro_commands import MACRO_COMMANDS

    rows = command_registry.by_id()
    for command_id, command in MACRO_COMMANDS.items():
        assert command_id in rows, command_id
        # A dialog command's menu label ends in "..."; a step's title does not.
        label = rows[command_id].label
        assert (label[:-3] if label.endswith("...") else label) == command.title


def test_the_invert_selection_key_is_the_one_that_was_decided():
    """Kept apart from the tables above, as Flatten's is."""
    bound = {
        command.id: command.default
        for command in command_registry.commands()
        if command.id == "edit-invert-selection"
    }
    # Paint.NET's key for the same command; unclaimed here when it landed.
    assert bound == {"edit-invert-selection": "Ctrl+I"}


def test_the_flatten_key_is_the_one_that_was_decided():
    """Kept apart from the geometry table above: Flatten Image changes the
    layer stack, not the image's size or shape."""
    bound = {
        command.id: command.default
        for command in command_registry.commands()
        if command.id == "image-flatten"
    }
    # Paint.NET's key for the same command; unclaimed here when it landed.
    assert bound == {"image-flatten": "Ctrl+Shift+F"}


def test_the_tool_keys_are_the_ones_that_were_decided():
    """Written out rather than read from `TOOL_DEFAULT_KEYS`, for the same
    reason `SHIPPED_SHORTCUTS` is: a table taken from the registry and compared
    against the registry proves the registry equals itself.

    **Scoped to the tools this program ships**, because this is a decision
    record about them: a tool registered at runtime gets a row here too, and
    an exact equality over every tool row would either absorb that tool's
    letter into a decision nobody took or report its presence as a defect.
    """
    from daubed.tools import TOOL_REGISTRY

    shipped = {f"tool-{name}" for name in TOOL_REGISTRY.builtin_names()}
    bound = {
        command.id: command.default
        for command in command_registry.commands()
        if command.id in shipped
    }
    assert bound == {
        "tool-pencil": "P",
        # The Brush is a second tool rather than a mode of the Pencil, so it
        # gets its own key rather than joining a cycle group.
        "tool-brush": "B",
        "tool-eraser": "E",
        "tool-fill": "F",
        "tool-recolour": "R",
        "tool-shapes": "D",
        "tool-line": "L",
        "tool-text": "T",
        "tool-gradient": "G",
        "tool-eyedropper": "K",
        "tool-clone": "C",
        # `U`, since GIMP's `S` is the selection cycle here.
        "tool-smudge": "U",
        # No mnemonic letter is free: `E`, `F` and `X` are taken.
        "tool-effect_brush": "J",
        # Cycles with the Effect Brush, as the selection tools share `S`.
        "tool-smart_fill_brush": "J",
        # Warp. Free since the selection tools gave it up for `S`.
        "tool-liquify": "W",
        # The four selection tools share one key and cycle on repeat, so `W`
        # is retired rather than reassigned.
        "tool-select": "S",
        "tool-ellipse": "S",
        "tool-lasso": "S",
        "tool-wand": "S",
        # The two Move tools share `M` and cycle for the same reason: one moves
        # the pixels under the selection, the other moves the outline over them.
        "tool-move": "M",
        "tool-bounds": "M",
        # No `tool-offsets`: the offsets crosshair is not a peer tool. `O` now
        # belongs to `image-offsets`, the dialog that drives it.
        "tool-spray": "A",
        # The optional view tools ship unbound: hidden by default, a default
        # key would clash with a saved binding over a tool nobody can see.
        "tool-pan": "",
        "tool-zoom": "",
    }


def test_the_operation_keys_are_the_ones_that_were_decided():
    """Written out rather than read from `OPERATION_DEFAULT_KEYS`, for the
    same reason `SHIPPED_SHORTCUTS` and `test_the_tool_keys_are_the_ones_that_were_decided`
    are: a table taken from the registry and compared against the registry
    proves only that the registry equals itself.

    **Scoped to the operations this program ships**, for the same reason the
    tool test is: a `.json` addon operation gets a row here too, and an exact
    equality over every operation row would either absorb its default into a
    decision nobody took or report its presence as a defect.
    """
    from daubed.ops import OPERATION_REGISTRY, OPERATIONS

    shipped = {
        f"{OPERATIONS[name].menu}-{name}"
        for name in OPERATION_REGISTRY.builtin_names()
    }
    bound = {
        command.id: command.default
        for command in command_registry.commands()
        if command.id in shipped
    }
    assert bound == {
        # Ctrl+Shift+T, chosen by the maintainer; free in this program's table.
        "adjustments-brightness_contrast": "Ctrl+Shift+T",
        # Ctrl+Shift+U, chosen by the maintainer; free in this program's table.
        "adjustments-hue_saturation": "Ctrl+Shift+U",
        # Ctrl+Shift+G and Ctrl+Shift+E, chosen by the maintainer; both were
        # confirmed unclaimed when the four recolouring adjustments landed.
        "adjustments-black_and_white": "Ctrl+Shift+G",
        "adjustments-black_and_white_mix": "",
        "adjustments-sepia": "Ctrl+Shift+E",
        # Ctrl+Shift+M, Paint.NET's own Curves key; confirmed unclaimed
        # in this program's table when Curves landed.
        "adjustments-curves": "Ctrl+Shift+M",
        # Ctrl+L, Paint.NET's own Levels key; confirmed unclaimed in this
        # program's table when Levels landed.
        "adjustments-levels": "Ctrl+L",
        # Ctrl+Shift+L, Paint.NET's own Auto Level key; confirmed unclaimed
        # in this program's table when Auto Level landed.
        "adjustments-auto_level": "Ctrl+Shift+L",
        # Unbound: a default would need a clash survey for little gain.
        "adjustments-auto_contrast": "",
        # Unbound, for Auto Contrast's reason.
        "adjustments-auto_level_midtones": "",
        # Unbound since Find Command took Ctrl+Shift+P, the key users know
        # from code editors' command palettes.
        "adjustments-posterize": "",
        "adjustments-color_balance": "",
        "adjustments-exposure": "",
        "adjustments-shadows_highlights": "",
        "adjustments-threshold": "",
        "adjustments-channel_mixer": "",
        "adjustments-match_colours": "",
        "adjustments-shift_to_target": "",
        "adjustments-luma_alpha": "",
        "adjustments-vibrance": "",
        "adjustments-white_balance": "",
        "adjustments-colorize": "",
        "adjustments-colour_key": "",
        "adjustments-colour_to_alpha": "",
        "adjustments-remove_background": "",
        "adjustments-gradient_map": "",
        "adjustments-metallize": "",
        "adjustments-alpha_threshold": "",
        "adjustments-apply_colormap": "",
        "adjustments-apply_translation": "",
        "adjustments-set_alpha_max": "",
        "adjustments-tint": "",
        "adjustments-invert": "",
        "effects-perspective_3d": "",
        "effects-noise": "",
        "effects-antialias": "",
        "effects-bleed_edges": "",
        "effects-blur": "",
        "effects-box_blur": "",
        "effects-local_contrast": "",
        "effects-vignette": "",
        "effects-motion_blur": "",
        "effects-radial_blur": "",
        "effects-reduce_noise": "",
        "effects-zoom_blur": "",
        "effects-despeckle": "",
        "effects-simplify_regions": "",
        "effects-dither": "",
        "effects-clouds": "",
        "effects-crystallize": "",
        "effects-dents": "",
        "effects-drop_shadow": "",
        "effects-edge_detection": "",
        "effects-emboss": "",
        "effects-bevel": "",
        "effects-extremes_gradient": "",
        "effects-feather": "",
        "effects-frame_gradient_map": "",
        "effects-frame_hue_shift": "",
        "effects-frame_jitter": "",
        "effects-frosted_glass": "",
        "effects-glow": "",
        "effects-seamless": "",
        "effects-median": "",
        "effects-morphology": "",
        "effects-normal_map": "",
        "effects-relight": "",
        "effects-oil_paint": "",
        "effects-outline": "",
        "effects-pastel": "",
        "effects-pixelate": "",
        "effects-polar_coordinates": "",
        "effects-quantize": "",
        "effects-scatter": "",
        "effects-sharpen": "",
        "effects-panel_shift": "",
        "effects-rgb_split": "",
        "effects-jitter": "",
        "effects-kaleidoscope": "",
        "effects-sine_wave": "",
        "effects-skew": "",
        "effects-smart_fill": "",
        "effects-surface_blur": "",
        "effects-swirl": "",
        "effects-twist": "",
        "effects-vanishing_point": "",
        "effects-wobble": "",
        "effects-grid": "",
        "effects-checkerboard": "",
        "effects-stripes": "",
        "effects-maze": "",
    }


def test_an_addon_tool_gets_a_keybind_row_and_ships_unbound(register_addon_tool):
    """A tool that arrived at runtime is bindable, and starts bound to
    nothing.

    Both halves matter. Without a row the tool works and there is no way to
    bind it and nothing saying so, which is the failure the generated table
    exists to prevent. And the key is the user's to choose: nothing here knows
    which letters they have already spent on their own addons.
    """
    register_addon_tool()

    assert "tool-demo_addon" in command_registry.by_id()
    assert command_registry.defaults()["tool-demo_addon"] == ("", "")


def test_an_addon_is_never_handed_a_letter_a_shipped_tool_holds(register_addon_tool):
    """The direction an auto-assigned key would break, spelled out because the
    absence of a feature is easy to test for by accident.

    A letter picked from the title is the obvious implementation and the wrong
    one: this stub's title starts with the Pencil's `P`, and two *enabled*
    actions sharing a sequence make Qt activate neither, silently, which is
    the whole reason the keybind editor refuses a clash rather than storing
    it.
    """
    register_addon_tool(name="pencil_plus", title="Pencil Plus")

    holders: dict[str, list[str]] = {}
    for command_id, pair in command_registry.defaults().items():
        for sequence in command_registry.bound_keys(pair):
            holders.setdefault(sequence.lower(), []).append(command_id)

    declared = {frozenset(group) for group in command_registry.CYCLE_GROUPS}
    for sequence, ids in holders.items():
        if len(ids) > 1:
            assert frozenset(ids) in declared, f"{sequence!r} ships on {sorted(ids)}"
    assert "tool-pencil_plus" not in {i for ids in holders.values() for i in ids}


def test_an_addon_operation_gets_a_keybind_row_and_ships_unbound(
    register_addon_operation,
):
    """An operation that arrived at runtime is bindable, and starts bound to
    nothing.

    `_operation_commands`'s sibling to the tool test above: the tool half
    already had this coverage, the operation half did not, and
    `register_addon_operation` existed in `conftest.py` unused.
    """
    from daubed.ops import MENU_ADJUSTMENTS

    register_addon_operation()

    command_id = f"{MENU_ADJUSTMENTS}-demo_addon"
    assert command_id in command_registry.by_id()
    assert command_registry.defaults()[command_id] == ("", "")


def test_no_two_commands_ship_on_one_key_unless_they_cycle_together():
    """The guard that a duplicate default is deliberate.

    Without it an accidental one ships as two dead keys and nothing says so:
    Qt activates neither of two enabled actions sharing a sequence, which is
    the whole reason the editor refuses a clash.
    """
    holders: dict[str, list[str]] = {}
    for command_id, pair in command_registry.defaults().items():
        for sequence in command_registry.bound_keys(pair):
            holders.setdefault(sequence.lower(), []).append(command_id)

    declared = {frozenset(group) for group in command_registry.CYCLE_GROUPS}
    for sequence, ids in holders.items():
        if len(ids) > 1:
            assert frozenset(ids) in declared, (
                f"{sequence!r} ships on {sorted(ids)}, which is not a declared "
                f"cycle group, so Qt would activate none of them"
            )


@pytest.mark.parametrize(("command_id", "label", "key"), [
    ("effects-repeat-last", "Repeat Last Effect", "Ctrl+F"),
    ("effects-reopen-last", "Reopen Last Effect...", "Ctrl+Alt+F"),
])
def test_repeat_effect_command_registration_and_rebinding(window, command_id, label, key):
    assert command_registry.by_id()[command_id].label == label
    assert command_registry.default_for(command_id) == (key, "")
    assert command_registry.section_of(command_id) == "Effects"
    action = window._actions[command_id]
    assert action.shortcut().toString() == key
    window.set_keybinds(command_id, ("Ctrl+Alt+9", ""))
    assert action.shortcut().toString() == "Ctrl+Alt+9"


def test_repeat_commands_open_the_contiguous_effects_section(register_addon_operation):
    register_addon_operation()
    ids = [command.id for command in command_registry.commands()]
    first = ids.index("effects-repeat-last")
    assert ids[first:first + 2] == ["effects-repeat-last", "effects-reopen-last"]
    sections = [i for i, command_id in enumerate(ids)
                if command_registry.section_of(command_id) == "Effects"]
    assert sections == list(range(first, sections[-1] + 1))


@pytest.mark.parametrize("name", ["repeat-last", "reopen-last"])
def test_an_effect_addon_cannot_shadow_a_repeat_command(window, register_addon_operation, name):
    from daubed.core.registry import ShadowedNameError
    from daubed.ops import MENU_ADJUSTMENTS, MENU_EFFECTS

    command_id = f"effects-{name}"
    with pytest.raises(ShadowedNameError, match=command_id):
        register_addon_operation(name=name, menu=MENU_EFFECTS)
    # The same operation name would not collide in the other menu.
    register_addon_operation(name=name, menu=MENU_ADJUSTMENTS)
    assert [command.id for command in command_registry.commands()].count(command_id) == 1
    effects = next(a.menu() for a in window.menuBar().actions() if a.text() == "Effe&cts")
    row = effects.actions()[0 if name == "repeat-last" else 1]
    assert row is window._actions[command_id]


def test_two_slot_registry_contract():
    assert command_registry.Command("x", "X", "").secondary == ""
    assert command_registry.default_for("edit-commit") == ("Return", "Enter")
    assert command_registry.describe_keys(("Ctrl+Z", "Ctrl+Y")) == "Ctrl+Z or Ctrl+Y"
    assert command_registry.bound_keys(("", "Ctrl+Y")) == ("Ctrl+Y",)
    assert {command.id: command.secondary for command in command_registry.commands()
            if command.secondary} == {"edit-commit": "Enter", "edit-place-text": "Ctrl+Enter"}


def test_override_priority_is_primary_then_secondary_then_registry_order(monkeypatch):
    monkeypatch.setattr(command_registry, "commands", lambda: (
        command_registry.Command("a", "A", "A", "B"),
        command_registry.Command("b", "B", "B"),
        command_registry.Command("c", "C", "C"),
    ))
    table, suppressed = command_registry.resolve({"c": "K", "b": "K"}, {"a": "K"})
    assert table == {"a": ("A", ""), "b": ("K", ""), "c": ("", "")}
    assert suppressed == [("c", 0, "K", "b", 0), ("a", 1, "K", "b", 0)]
    table, suppressed = command_registry.resolve({}, {"a": "B"})
    assert table == {"a": ("A", "B"), "b": ("", ""), "c": ("C", "")}
    assert suppressed == [("b", 0, "B", "a", 1)]


def test_a_cycle_group_may_share_a_key_but_nothing_else_may():
    bindings = command_registry.defaults()
    assert command_registry.conflicts_with("tool-lasso", ("S", ""), bindings) is None
    # A tool outside the group, and a non-tool command, both still clash.
    assert command_registry.conflicts_with("tool-pencil", ("S", ""), bindings) is not None
    assert command_registry.conflicts_with("file-open", ("S", ""), bindings) is not None


#: Group 1, the two Move tools, shipped sharing `M`, and group 2, the two
#: brushes sharing `J`. None of the edits below touches either, so both appear
#: in every expected result, named once rather than repeated, so a change to
#: those groups fails in one place instead of four. The assertions stay
#: whole-dict deliberately: a spurious extra class is exactly the failure they
#: exist to catch, and a subset check would pass it.
MOVE_CLASS = {
    1: (("M", ("tool-move", "tool-bounds")),),
    2: (("J", ("tool-effect_brush", "tool-smart_fill_brush")),),
}


def test_a_cycle_class_forms_only_where_members_actually_share_a_key():
    shipped = command_registry.cycle_classes(command_registry.defaults())
    assert shipped == {
        0: (("S", ("tool-select", "tool-ellipse", "tool-lasso", "tool-wand")),),
        **MOVE_CLASS,
    }

    # A member rebound away leaves the class rather than dragging its key out.
    moved, _ = command_registry.resolve({"tool-lasso": "G"}, {})
    assert command_registry.cycle_classes(moved) == {
        0: (("S", ("tool-select", "tool-ellipse", "tool-wand")),),
        **MOVE_CLASS,
    }

    # One member alone has nobody to cycle with, so it is not a class and
    # keeps its own shortcut: group 0 drops out entirely, while groups 1
    # and 2, which nothing here rebound, are untouched.
    alone, _ = command_registry.resolve(
        {"tool-ellipse": "", "tool-lasso": "", "tool-wand": ""}, {}
    )
    assert command_registry.cycle_classes(alone) == MOVE_CLASS


def test_a_group_split_across_two_keys_is_two_classes():
    """Reachable in two accepted edits, not only by hand-editing a config: the
    checker allows a same-group share, so moving two of four members to another
    key one row at a time lands here. Each class needs its own carrier: one
    per group would hand the second key back to its member actions."""
    split, _ = command_registry.resolve({"tool-select": "Q", "tool-ellipse": "Q"}, {})
    assert command_registry.cycle_classes(split) == {
        0: (("Q", ("tool-select", "tool-ellipse")), ("S", ("tool-lasso", "tool-wand"))),
        **MOVE_CLASS,
    }

    # Interleaved, not merely adjacent: a class is the members holding one key,
    # not a contiguous run of the declared order, and adjacency would hide a
    # scan that assumed otherwise.
    interleaved, _ = command_registry.resolve({"tool-select": "Q", "tool-lasso": "Q"}, {})
    assert command_registry.cycle_classes(interleaved) == {
        0: (("Q", ("tool-select", "tool-lasso")), ("S", ("tool-ellipse", "tool-wand"))),
        **MOVE_CLASS,
    }


def test_a_hand_edited_config_spelling_still_forms_one_class():
    """`_same_sequence` exists to absorb `"s"` against `"S"`, and this is the
    case where failing to would silently produce two carriers on one key."""
    scruffy, _ = command_registry.resolve({"tool-lasso": " s "}, {})
    assert command_registry.cycle_classes(scruffy) == {
        0: (("S", ("tool-select", "tool-ellipse", "tool-lasso", "tool-wand")),),
        **MOVE_CLASS,
    }


def test_a_tool_cannot_exist_without_a_keybind_row():
    """The row list is generated from the tool registry rather than written
    out, so this is checking the generation still covers it, not that someone
    remembered to add four lines.

    The four size commands share the prefix and select no tool, so they are
    named here on their own rather than counted as tools."""
    from daubed.tools import TOOL_CLASSES

    rows = {c.id for c in command_registry.commands() if c.id.startswith("tool-")}
    assert rows == {f"tool-{name}" for name in TOOL_CLASSES} | set(SIZE_COMMANDS)


SIZE_COMMANDS = (
    "tool-size-decrease",
    "tool-size-increase",
    "tool-size-decrease-large",
    "tool-size-increase-large",
)


def test_the_tool_size_commands_are_the_ones_that_were_decided():
    """Written out, like the tool keys above. Bare brackets were unbound; the
    Ctrl pair took the layer raise/lower keys, which moved to Ctrl+PgUp/PgDown.
    The rows sit straight after the tool rows, inside the one Tools section."""
    by_id = command_registry.by_id()
    assert {
        command_id: (by_id[command_id].label, by_id[command_id].default)
        for command_id in SIZE_COMMANDS
    } == {
        "tool-size-decrease": ("Decrease Tool Size", "["),
        "tool-size-increase": ("Increase Tool Size", "]"),
        "tool-size-decrease-large": ("Decrease Tool Size by Step", "Ctrl+["),
        "tool-size-increase-large": ("Increase Tool Size by Step", "Ctrl+]"),
    }
    for command_id in SIZE_COMMANDS:
        assert command_registry.section_of(command_id) == "Tools"
        assert command_registry.GROUP_OF.get(command_id) is None
    ids = [command.id for command in command_registry.commands()]
    tools = [i for i, command_id in enumerate(ids) if command_id.startswith("tool-")]
    assert tools == list(range(tools[0], tools[-1] + 1)), "the Tools section split"
    assert ids[tools[-4]:tools[-1] + 1] == list(SIZE_COMMANDS)
    bindings, _ = command_registry.resolve({}, {})
    for command_id in SIZE_COMMANDS:
        assert command_registry.conflicts_with(
            command_id, bindings[command_id], bindings
        ) is None
    assert command_registry.conflicts_with("tool-pencil", ("[", ""), bindings) == (
        "tool-size-decrease", 0
    )


def test_the_new_help_commands_ship_unbound():
    by_id = command_registry.by_id()
    for command_id in ("help-contents", "help-shortcuts", "help-project-page", "help-licence"):
        assert by_id[command_id].default == ""


def test_feather_selection_ships_unbound_in_the_edit_section():
    by_id = command_registry.by_id()
    assert by_id["edit-feather-selection"].default == ""
    assert command_registry.section_of("edit-feather-selection") == (
        command_registry.section_of("edit-deselect")
    )


# ----------------------------------------------------------------------
# Shortcut rows
# ----------------------------------------------------------------------


def _all_rows(sections):
    return [row for section in sections for row in section.rows]


def test_every_command_lands_in_exactly_one_shortcut_section():
    sections = command_registry.shortcut_rows(command_registry.defaults())
    ids = [row.id for row in _all_rows(sections)]
    assert len(ids) == len(set(ids)), "a command id appears in more than one section"
    assert set(ids) == {command.id for command in command_registry.commands()}


def test_the_shortcut_sections_come_back_in_registry_order():
    """Order is a fact about `commands()`, not about `SECTION_TITLES`'
    declaration order, so this is checked against a first-appearance walk of
    the command list rather than against the dict literal."""
    expected: list[str] = []
    for command in command_registry.commands():
        title = command_registry.section_of(command.id)
        if title not in expected:
            expected.append(title)

    sections = command_registry.shortcut_rows(command_registry.defaults())
    assert [section.title for section in sections] == expected


def test_a_saved_macro_is_an_unbound_row_in_the_macros_section():
    command_registry.set_macro_rows((("flip", "Flip twice"),))
    command = command_registry.by_id()["macro-run-flip"]
    assert command_registry.macro_command_id("flip") == "macro-run-flip"
    assert (command.label, command.default) == ("Flip twice", "")
    assert command_registry.section_of(command.id) == "Macros"


def test_macro_rows_follow_the_macros_menu_rows_in_the_order_given():
    command_registry.set_macro_rows((("b", "B"), ("a", "A")))
    ids = [command.id for command in command_registry.commands()]
    at = ids.index("macro-manage")
    assert ids[at + 1 : at + 3] == ["macro-run-b", "macro-run-a"]


# Control: reverted by appending the macro rows after the operations rather
# than splicing them in after `macro-manage`; this goes red.
def test_every_sections_rows_are_contiguous_with_macros_present():
    """The keybind editor starts a new header whenever a row's section differs
    from the row before, so a scattered section renders twice."""
    command_registry.set_macro_rows((("flip", "Flip"), ("soften", "Soften")))
    seen: list[str] = []
    for command in command_registry.commands():
        title = command_registry.section_of(command.id)
        if not seen or seen[-1] != title:
            assert title not in seen, f"the {title} section is split"
            seen.append(title)


def test_a_script_is_an_unbound_row_in_the_scripts_section():
    command_registry.set_script_rows((("tidy", "tidy"),))
    command = command_registry.by_id()["script-run-tidy"]
    assert command_registry.script_command_id("tidy") == "script-run-tidy"
    assert (command.label, command.default) == ("tidy", "")
    assert command_registry.section_of(command.id) == "Scripts"
    assert command_registry.section_of("script-folder") == "Scripts"


def test_script_rows_come_straight_before_open_scripts_folder_in_the_order_given():
    command_registry.set_script_rows((("b", "b"), ("a", "a")))
    ids = [command.id for command in command_registry.commands()]
    at = ids.index("script-folder")
    assert ids[at - 2 : at] == ["script-run-b", "script-run-a"]


# Control: reverted by splicing the script rows in after the operations
# rather than before `script-folder`; this goes red.
def test_every_sections_rows_are_contiguous_with_macros_and_scripts_present():
    command_registry.set_macro_rows((("flip", "Flip"),))
    command_registry.set_script_rows((("tidy", "tidy"), ("pad", "pad")))
    seen: list[str] = []
    for command in command_registry.commands():
        title = command_registry.section_of(command.id)
        if not seen or seen[-1] != title:
            assert title not in seen, f"the {title} section is split"
            seen.append(title)
    assert seen.index("Scripts") == seen.index("Macros") + 1


def test_an_unbound_macro_is_pruned_and_a_bound_one_is_kept():
    command_registry.set_macro_rows((("flip", "Flip"),))
    assert command_registry.prune_to_overrides({"macro-run-flip": ""}, 0) == {}
    assert command_registry.prune_to_overrides({"macro-run-flip": "F9"}, 0) == {
        "macro-run-flip": "F9"
    }


def test_the_four_selection_tools_share_one_key_and_name_each_other():
    """The regression test for the `action.shortcut()` trap: a tool sharing a
    cycle key carries no shortcut on its own action, only on a separately-built
    carrier action, so a builder that reads actions instead of `bindings`
    would report these four as unbound and name no partners at all.
    """
    sections = command_registry.shortcut_rows(command_registry.defaults())
    by_id = {row.id: row for row in _all_rows(sections)}
    group = ("tool-select", "tool-ellipse", "tool-lasso", "tool-wand")

    for command_id in group:
        row = by_id[command_id]
        assert row.sequences == ("S", "")
        assert row.cycles_with == (("S", tuple(cid for cid in group if cid != command_id)),)


def test_a_stored_override_reaches_the_rows():
    bindings, _ = command_registry.resolve({"file-new": "Ctrl+J"}, {})
    sections = command_registry.shortcut_rows(bindings)
    row = next(row for row in _all_rows(sections) if row.id == "file-new")
    assert row.sequences == ("Ctrl+J", "")


def test_an_unbound_command_comes_back_with_an_empty_sequence():
    sections = command_registry.shortcut_rows(command_registry.defaults())
    row = next(row for row in _all_rows(sections) if row.id == "view-grid")
    assert row.sequences == ("", "")


# ----------------------------------------------------------------------
# Resolution and storage
# ----------------------------------------------------------------------


def test_an_override_replaces_a_default():
    resolved, _ = command_registry.resolve({"file-open": "Ctrl+Shift+O"}, {})
    assert resolved["file-open"] == ("Ctrl+Shift+O", "")
    assert resolved["file-save"] == ("Ctrl+S", "")


def test_an_override_to_empty_is_honoured_rather_than_treated_as_absent():
    """Unbinding is a real choice, so the merge cannot be by truthiness: a
    command the user deliberately cleared must not quietly come back."""
    assert command_registry.resolve({"file-open": ""}, {})[0]["file-open"] == ("", "")


def test_an_override_for_a_command_that_no_longer_exists_is_dropped():
    resolved, _ = command_registry.resolve({"file-teleport": "Ctrl+T"}, {})
    assert "file-teleport" not in resolved


def test_pruning_keeps_only_what_differs_from_the_shipped_default():
    pruned = command_registry.prune_to_overrides(
        {"file-open": "Ctrl+O", "file-save": "Ctrl+Shift+K"}, 0
    )
    assert pruned == {"file-save": "Ctrl+Shift+K"}


def test_pruning_keeps_a_binding_for_an_id_this_build_has_no_command_for():
    """The opposite answer to `resolve`'s, on the same entry, on purpose.

    There is no default to compare it against and no way to tell a command
    that is gone from one that is simply not loaded this session. Guessing
    "gone" costs the user every binding they ever set for anything absent, on
    their next unrelated edit, silently. Guessing "absent" costs one line in a
    file, and the entry never reaches the live table anyway.
    """
    pruned = command_registry.prune_to_overrides(
        {"tool-no-such-tool": "Ctrl+N", "file-open": "Ctrl+O"}, 0
    )
    assert pruned == {"tool-no-such-tool": "Ctrl+N"}


def test_a_preserved_binding_still_does_not_reach_the_resolved_table():
    """Which is what keeps the asymmetry from being a contradiction. The
    resolved table is what `conflicts_with` searches, so a binding nothing can
    activate must stay out of it or a stored `S` refuses the user a key no
    action is holding."""
    stored = {"tool-no-such-tool": "S"}
    assert command_registry.prune_to_overrides(stored, 0) == stored

    bindings, _ = command_registry.resolve(stored, {})
    assert "tool-no-such-tool" not in bindings
    assert command_registry.conflicts_with("tool-select", ("S", ""), bindings) is None


def test_a_binding_back_at_its_default_leaves_the_stored_blob_entirely(
    qapp, tmp_path
):
    """**Asserted on the stored JSON, not through the property.** A round trip
    would pass either way; only the raw blob shows whether the entry is gone,
    which is what decides if a later build changing that default reaches a user
    who once customised it.
    """
    import json

    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import KEY_KEYBINDS, WindowSettings

    backend = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    window = MainWindow(settings=WindowSettings(backend))
    try:
        window.set_keybind("file-open", 0, "Ctrl+Shift+O")
        assert "file-open" in json.loads(backend.value(KEY_KEYBINDS))

        window.set_keybinds("file-open", command_registry.default_for("file-open"))
        assert json.loads(backend.value(KEY_KEYBINDS)) == {}
    finally:
        window.close()
        window.deleteLater()


def test_a_binding_for_a_command_this_session_lacks_survives_editing_another(
    qapp, tmp_path
):
    """The data loss this preservation branch exists to stop, end to end.

    A binding stored under an id the running build has no command for is not
    garbage: it is most likely a tool the user has installed and is not
    running right now. Dropping it means the user rebinds one unrelated key
    and silently loses every binding they ever set for anything absent.

    **Asserted on the stored JSON**, because a round trip reads back through
    `resolve`, which drops the unknown id on purpose, so the property cannot
    see the difference between preserved and erased.

    Two mechanisms have to hold for this to pass, which is why it is written
    at the window rather than against `prune_to_overrides` alone: the prune
    has to keep the entry, and `set_keybind` has to hand it a dict the entry
    is still in. The window's own resolved table has already dropped it.
    """
    import json

    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import KEY_KEYBINDS, WindowSettings

    backend = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    backend.setValue(KEY_KEYBINDS, json.dumps({"tool-no-such-tool": "A"}))
    window = MainWindow(settings=WindowSettings(backend))
    try:
        window.set_keybind("file-open", 0, "Ctrl+Shift+O")

        stored = json.loads(backend.value(KEY_KEYBINDS))
        assert stored == {"tool-no-such-tool": "A", "file-open": "Ctrl+Shift+O"}
    finally:
        window.close()
        window.deleteLater()


def test_resetting_every_binding_leaves_the_ones_for_absent_commands(qapp, tmp_path):
    """The keybind tab's Reset All, which is the fastest route to the loss.

    It walks `commands()` and rebinds each through `set_keybind`, so it can
    only reach ids this build has, and it inherits the preservation rather
    than needing its own. Pinned anyway: the tools page's equivalent had to be
    fixed separately because it wrote the blob directly, so "resets what the
    page shows" is a property of this one rather than a rule it follows.
    """
    import json

    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import KEY_KEYBINDS, WindowSettings

    backend = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    backend.setValue(
        KEY_KEYBINDS,
        json.dumps({"tool-no-such-tool": "A", "file-open": "Ctrl+Shift+O"}),
    )
    window = MainWindow(settings=WindowSettings(backend))
    try:
        for command in command_registry.commands():
            window.set_keybinds(command.id, command_registry.default_for(command.id))

        assert json.loads(backend.value(KEY_KEYBINDS)) == {"tool-no-such-tool": "A"}
    finally:
        window.close()
        window.deleteLater()


# ----------------------------------------------------------------------
# Conflicts
# ----------------------------------------------------------------------


def test_a_sequence_held_by_a_default_still_counts_as_a_conflict():
    """The check runs against the resolved table, not the stored overrides.
    Against overrides alone, everything sitting on its default would look free,
    which is most of the program."""
    bindings, _ = command_registry.resolve({}, {})
    assert (
        command_registry.conflicts_with("file-save", ("Ctrl+O", ""), bindings) == ("file-open", 0)
    )


def test_a_command_does_not_conflict_with_itself():
    bindings, _ = command_registry.resolve({}, {})
    assert command_registry.conflicts_with("file-open", ("Ctrl+O", ""), bindings) is None


def test_any_number_of_commands_may_be_unbound():
    bindings, _ = command_registry.resolve({"file-open": "", "file-save": ""}, {})
    assert command_registry.conflicts_with("file-close", ("", ""), bindings) is None


def test_a_hand_edited_config_spelling_still_registers_as_a_conflict():
    bindings, _ = command_registry.resolve({"file-open": "ctrl+o"}, {})
    assert (
        command_registry.conflicts_with("file-save", ("Ctrl+O", ""), bindings) == ("file-open", 0)
    )


# ----------------------------------------------------------------------
# Platform-conditional bindings and macOS menu roles
# ----------------------------------------------------------------------


def test_merge_down_avoids_the_key_macos_reserves():
    """Cmd+M is Minimize Window system-wide on macOS, and Qt maps Ctrl to
    Command there, so shipping `Ctrl+M` everywhere would put Merge Layer
    Down on a dead key that reads as the command being broken.

    Both branches asserted from one platform on purpose: the machine that
    would exercise the macOS answer is the one nobody has.
    """
    assert command_registry._merge_down_default("darwin") == "Ctrl+E"
    assert command_registry._merge_down_default("linux") == "Ctrl+M"
    assert command_registry._merge_down_default("win32") == "Ctrl+M"


def test_the_macos_merge_key_is_not_taken_by_anything_else():
    """The duplicate guard above runs against the *live* table, so it can only
    see this platform's answer. Qt activates neither of two enabled actions
    sharing a sequence, so a clash introduced only on macOS would ship as two
    dead keys with nothing saying so."""
    darwin = command_registry.defaults()
    darwin["layer-merge"] = (command_registry._merge_down_default("darwin"), "")

    holders: dict[str, list[str]] = {}
    for command_id, pair in darwin.items():
        for sequence in command_registry.bound_keys(pair):
            holders.setdefault(sequence.lower(), []).append(command_id)

    declared = {frozenset(group) for group in command_registry.CYCLE_GROUPS}
    for sequence, ids in holders.items():
        if len(ids) > 1:
            assert frozenset(ids) in declared, (
                f"{sequence!r} ships on {sorted(ids)} under the macOS table"
            )


def test_the_three_commands_macos_relocates_declare_their_role(window):
    """macOS moves Quit, Preferences and About into the application menu.

    Declared rather than left to Qt's default `TextHeuristicRole`, which
    matches on the action's *text*: a command later called "Options..." would
    start migrating with nobody deciding it, and one renamed away from the
    matched words would silently stop.
    """
    assert window._actions["file-exit"].menuRole() == QAction.QuitRole
    assert window._actions["edit-preferences"].menuRole() == QAction.PreferencesRole
    assert window._actions["help-about"].menuRole() == QAction.AboutRole


def test_every_other_action_is_pinned_to_no_role(window):
    """The other half of the same decision, and over *every* action the window
    owns rather than only the registry-backed ones.

    Seven places in the window build a `QAction` and only one of them is
    `_add_action`, so a per-call-site assignment would have left the rest on
    the text heuristic. The greyed placeholders standing in for unbuilt menus
    are the sharpest case: one of those relocating would promote a
    do-nothing item into the application menu as though it were real.
    """
    special = {window._actions[cid] for cid in main_window.MENU_ROLES}
    others = [a for a in window.findChildren(QAction) if a not in special]
    assert others, "found no ordinary actions, so this asserts nothing"
    for action in others:
        assert action.menuRole() == QAction.NoRole, action.text()


def test_merge_selected_layers_ships_unbound():
    """Merge Layer Down keeps the merge key, and the editor refuses two actions
    sharing a default, so the multi-layer merge ships with no key at all."""
    assert command_registry.default_for("layer-merge-selected") == ("", "")
    assert command_registry.default_for("layer-alpha-from-layer") == ("", "")
