"""`MainWindow`'s Adjustments menu, generated from `daubed.ops.OPERATIONS`
rather than hand-listed, plus `run_operation`'s dialog-or-apply-directly flow.

A separate file from `test_main_window.py` rather than another section in it:
that file is already very large, and this keeps the operations-menu wiring
reviewable on its own.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtGui import QColor, QIcon, QPalette
from PyQt5.QtWidgets import QDialog, QMenu, QSlider

from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import FrameInfo, Layer, PixelKind
from daubed.core.options import IntOption
from daubed.core.palette import Palette
from daubed.core.progress import CancelAfter, RecordingProgress
from daubed.core.selection import Selection
from daubed.ops import MENU_ADJUSTMENTS, MENU_EFFECTS, OPERATIONS
from daubed.ops.base import Operation
from daubed.ui import prompts
from daubed.ui.main_window import MainWindow
from daubed.ui.operation_dialog import OperationDialog
from tests.ops_fixtures import RowFillOperation


def _indexed_document(*, transparent_index: int = 0) -> Document:
    entries = np.zeros((6, 4), dtype=np.uint8)
    entries[:, :3] = np.arange(6).reshape(-1, 1) * 20
    entries[:, 3] = 255
    entries[transparent_index, 3] = 0
    return Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((4, 4), dtype=np.uint8), name="L0")],
        palette=Palette(entries=entries, trns_length=6),
    )


def _rgba_document() -> Document:
    pixels = np.zeros((4, 4, 4), dtype=np.uint8)
    pixels[:, :, :3] = 100
    pixels[:, :, 3] = 255
    return Document(
        size=Size(4, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _adjustments_menu(window) -> QMenu:
    for action in window.menuBar().actions():
        if action.text() == "&Adjustments":
            return action.menu()
    raise AssertionError("no Adjustments menu")


def _effects_menu(window) -> QMenu:
    for action in window.menuBar().actions():
        if action.text() == "Effe&cts":
            return action.menu()
    raise AssertionError("no Effects menu")


#: Dialog rows that lead a category submenu but are not operations.
LEADING_ROWS = (
    "adjustments-recolour-wizard",
    "effects-displace-by-map",
    "effects-style-transfer",
    "effects-synthesise-texture",
)


# ----------------------------------------------------------------------
# Menu construction is registry-driven
# ----------------------------------------------------------------------


def _submenus(menu: QMenu) -> dict[str, QMenu]:
    """The submenus directly under `menu`, by title as stored (so an `&` in
    an addon's label reads `&&` here)."""
    return {
        action.text(): action.menu()
        for action in menu.actions()
        if isinstance(action.menu(), QMenu)
    }


def _row_titles(menu: QMenu) -> list[str]:
    """The operation rows directly in `menu`: no separators, no submenus."""
    return [
        action.text()
        for action in menu.actions()
        if not action.isSeparator() and not isinstance(action.menu(), QMenu)
    ]


def test_the_adjustments_menu_carries_a_row_for_every_registered_adjustment(window):
    """Each one sits in the submenu its `category` names, not merely somewhere
    in the menu: a flat menu holding every title would pass a looser check."""
    submenus = _submenus(_adjustments_menu(window))
    for cls in OPERATIONS.values():
        if cls.menu == MENU_ADJUSTMENTS:
            assert cls.title in _row_titles(submenus[cls.category]), cls.name


def test_the_effects_menu_carries_a_row_for_every_registered_effect(window):
    """Morphology is the first builtin effect: until it shipped, `OPERATIONS`
    held only Adjustments-menu entries, so a menu-scoped assertion like this
    one had nothing here to check against and this test did not exist."""
    submenus = _submenus(_effects_menu(window))
    for cls in OPERATIONS.values():
        if cls.menu == MENU_EFFECTS:
            assert cls.title in _row_titles(submenus[cls.category]), cls.name


def test_the_builtin_submenus_come_in_alphabetical_order(window):
    assert list(_submenus(_adjustments_menu(window))) == ["Alpha", "Colour", "Tone"]
    assert list(_submenus(_effects_menu(window))) == [
        "Animation",
        "Blur and Sharpen",
        "Distort",
        "Edges",
        "Noise",
        "Render",
        "Stylize",
        "Texture",
    ]


def test_color_balance_sits_above_colorize_in_the_colour_submenu(window):
    """Rows keep registration order inside a submenu. Compared by position
    only, so a later colour adjustment does not turn this red."""
    rows = _row_titles(_submenus(_adjustments_menu(window))["Colour"])
    assert rows.index("Color Balance...") < rows.index("Colorize...")


def test_distort_submenu_titles_are_in_order(window):
    assert _row_titles(_submenus(_effects_menu(window))["Distort"]) == [
        "Displace by Map...",
        "3D Perspective...",
        "Dents...",
        "Frosted Glass...",
        "Kaleidoscope...",
        "Panel Shift...",
        "Polar Coordinates...",
        "RGB Split...",
        "Jitter / Displacement...",
        "Sine Wave...",
        "Skew...",
        "Swirl...",
        "Twist...",
        "Vanishing Point...",
        "Wobble...",
    ]


def test_render_submenu_titles_are_in_order(window):
    assert _row_titles(_submenus(_effects_menu(window))["Render"]) == [
        "Clouds...",
        "Grid...",
        "Checkerboard...",
        "Stripes...",
        "Maze...",
    ]


def test_noise_submenu_holds_the_noise_makers_and_removers(window):
    """Add Noise and Scatter change existing pixels rather than drawing new
    material, so they sit with the noise removers, not in Render."""
    assert set(_row_titles(_submenus(_effects_menu(window))["Noise"])) == {
        "Add Noise...",
        "Despeckle...",
        "Median...",
        "Reduce Noise...",
        "Scatter Colours...",
        "Simplify Regions...",
    }


def test_the_effects_menu_has_no_placeholder_and_ends_on_no_separator(window):
    """Emboss was the last effect listed as greyed, so nothing is left to
    separate. The only plain rows are the two repeat rows, which apply to
    every effect; Effect Brush Settings lives on that tool's strip instead."""
    (repeat, reopen, separator, *effects) = _effects_menu(window).actions()
    assert repeat is window._actions["effects-repeat-last"]
    assert reopen is window._actions["effects-reopen-last"]
    assert separator.isSeparator()
    assert all(isinstance(action.menu(), QMenu) for action in effects)


@pytest.mark.parametrize("command_id, category", [
    ("effects-displace-by-map", "Distort"),
    ("effects-style-transfer", "Stylize"),
    ("effects-synthesise-texture", "Texture"),
])
def test_a_dialog_effect_leads_its_submenu_above_a_separator(window, command_id, category):
    first, separator, *_ = _submenus(_effects_menu(window))[category].actions()
    assert first is window._actions[command_id]
    assert separator.isSeparator()


def test_the_adjustments_menu_has_no_placeholder_and_ends_on_no_separator(window):
    """Every adjustment it once listed as greyed is built, so nothing is left
    to separate: the menu ends on its last submenu. Above the submenus sit
    only Color Lookup and its separator."""
    lookup, separator, *adjustments = _adjustments_menu(window).actions()
    assert lookup is window._actions["adjustments-color-lookup"]
    assert separator.isSeparator()
    assert all(isinstance(action.menu(), QMenu) for action in adjustments)


def test_colour_starts_with_the_wizard_and_apply_recipe_with_distinct_mnemonics(window):
    colour = _submenus(_adjustments_menu(window))["Colour"]
    wizard, apply, separator, *operations = colour.actions()
    assert wizard is window._actions["adjustments-recolour-wizard"]
    assert wizard.text() == "Recolour &Wizard..."
    assert apply.text() == "Apply Recolour &Recipe" and isinstance(apply.menu(), QMenu)
    assert apply.statusTip() == "Apply a saved recolour recipe to the selected images."
    assert separator.isSeparator() and operations[0] in window._operation_actions.values()
    texts = [a.text().replace("&&", "") for a in colour.actions()]
    keys = [text.split("&", 1)[1][0].lower() for text in texts if "&" in text]
    assert len(keys) == len(set(keys))


@pytest.fixture
def fresh_window(qapp, prompt):
    """A window built on demand, after the test has filed its addon stubs:
    the `window` fixture is built before the test body runs, too early for a
    stub to reach its menus."""
    built = []

    def build() -> MainWindow:
        built.append(MainWindow())
        return built[-1]

    yield build
    prompt.answer = prompts.Decision.DISCARD
    for win in built:
        win.close()
        win.deleteLater()


def test_an_addon_category_no_builtin_uses_opens_its_own_submenu(
    register_addon_operation, fresh_window
):
    register_addon_operation(
        name="zzz_demo", title="Zzz Demo", menu=MENU_EFFECTS, category="Zzz Addon"
    )
    submenus = _submenus(_effects_menu(fresh_window()))
    assert list(submenus)[-1] == "Zzz Addon"
    assert _row_titles(submenus["Zzz Addon"]) == ["Zzz Demo"]


def test_two_addons_whose_labels_differ_only_in_case_share_a_submenu(
    register_addon_operation, fresh_window
):
    register_addon_operation(name="first", title="First", category="Shared Label")
    register_addon_operation(name="second", title="Second", category="  shared label ")
    submenus = _submenus(_adjustments_menu(fresh_window()))
    assert [title for title in submenus if title.casefold() == "shared label"] == [
        "Shared Label"
    ]
    assert _row_titles(submenus["Shared Label"]) == ["First", "Second"]


def test_an_addon_can_join_a_builtin_submenu(register_addon_operation, fresh_window):
    register_addon_operation(
        name="edge_demo", title="Edge Demo", menu=MENU_EFFECTS, category="edges"
    )
    submenus = _submenus(_effects_menu(fresh_window()))
    assert "edges" not in submenus
    assert _row_titles(submenus["Edges"])[-1] == "Edge Demo"


def test_an_uncategorised_addon_sits_top_level_above_the_placeholders(
    register_addon_operation, fresh_window
):
    register_addon_operation(name="loose", title="Loose Demo")
    menu = _adjustments_menu(fresh_window())
    rows = [a.text() for a in menu.actions() if not isinstance(a.menu(), QMenu)]
    assert rows == ["Color Lookup...", "", "", "Loose Demo"]


def test_an_ampersand_in_a_category_is_literal(register_addon_operation, fresh_window):
    """Escaped to `&&`, the same as a macro title, or Qt would underline the
    next letter and make it a mnemonic nobody chose."""
    register_addon_operation(name="salt", title="Salt", category="Salt & Pepper")
    submenus = _submenus(_adjustments_menu(fresh_window()))
    assert "Salt && Pepper" in submenus
    assert "Salt & Pepper" not in submenus


# ----------------------------------------------------------------------
# Operation icons
# ----------------------------------------------------------------------


def _icon_pixels(action, size=16):
    image = action.icon().pixmap(size, size).toImage()
    return bytes(image.bits().asstring(image.byteCount()))


def _expected_menu_icon(action, name):
    from daubed.ui import icons

    menu = next(widget for widget in action.associatedWidgets() if isinstance(widget, QMenu))
    return icons.provider().menu_icon(name, menu.palette().buttonText().color(),
                                      icons.menu_faces(menu, action))


@pytest.mark.parametrize(("menu", "count"), [(MENU_ADJUSTMENTS, 33), (MENU_EFFECTS, 58)])
def test_every_builtin_operation_row_wears_its_own_icon(window, menu, count):
    """Pixels compared, not just `isNull`, so a row wearing a neighbour's
    icon fails too."""
    from daubed.ops import OPERATION_REGISTRY
    builtins = [
        name for name in OPERATION_REGISTRY.builtin_names() if OPERATIONS[name].menu == menu
    ]
    assert len(builtins) == count
    for name in builtins:
        action = window._operation_actions[name]
        assert not action.icon().isNull(), name
        expected = _expected_menu_icon(action, OPERATIONS[name].icon).pixmap(16, 16).toImage()
        assert action.icon().pixmap(16, 16).toImage() == expected, name


def test_a_theme_switch_re_inks_a_builtin_operation_icon(window):
    action = window._operation_actions["invert"]
    window.set_window_theme("light")
    light = _icon_pixels(action)
    window.set_window_theme("dark")
    assert _icon_pixels(action) != light


def test_an_installed_operation_icon_follows_its_submenus_highlight(window):
    action = window._operation_actions["invert"]
    menu = _submenus(_adjustments_menu(window))["Colour"]
    window.set_window_theme("light")
    palette = QPalette(menu.palette())
    palette.setColor(QPalette.ButtonText, QColor("black"))
    keys = []
    for face, ink in (("white", "black"), ("black", "white"), ("white", "black")):
        palette.setColor(QPalette.Highlight, QColor(face))
        menu.setPalette(palette)
        icon = action.icon()
        keys.append(icon.cacheKey())
        # The top left is the solid ink half of Invert, well inside its edge.
        assert icon.pixmap(16, 16, QIcon.Active).toImage().pixelColor(4, 4) == QColor(ink)
    assert keys[0] != keys[1] and keys[0] == keys[2]


def test_an_addon_operation_naming_an_icon_wears_it(register_addon_operation, fresh_window):
    register_addon_operation(name="named", title="Named", icon="layer-add")
    action = fresh_window()._operation_actions["named"]
    assert not action.icon().isNull()
    expected = _expected_menu_icon(action, "layer-add").pixmap(16, 16).toImage()
    assert action.icon().pixmap(16, 16).toImage() == expected


def test_an_addon_operation_with_no_icon_is_text_only(register_addon_operation, fresh_window):
    register_addon_operation(name="plain", title="Plain")
    assert fresh_window()._operation_actions["plain"].icon().isNull()


def test_an_addon_operation_can_wear_its_own_png(
    register_addon_operation, fresh_window, write_png_icon
):
    register_addon_operation(name="own", title="Own", icon=f"addon:{write_png_icon()}")
    action = fresh_window()._operation_actions["own"]
    image = action.icon().pixmap(16, 16).toImage()
    assert image.pixelColor(8, 8).getRgb() == (0x80, 0x40, 0x20, 0xFF)


def test_a_theme_switch_re_inks_a_named_operation_icon(
    register_addon_operation, fresh_window
):
    """The same re-issue `ACTION_ICONS` rows get. Pixels, not identity: the
    QIcon is replaced either way."""
    register_addon_operation(name="named", title="Named", icon="layer-add")
    win = fresh_window()
    action = win._operation_actions["named"]
    win.set_window_theme("light")
    light = _icon_pixels(action)
    win.set_window_theme("dark")
    assert _icon_pixels(action) != light


def test_a_theme_switch_leaves_an_addon_png_as_it_is(
    register_addon_operation, fresh_window, write_png_icon
):
    register_addon_operation(name="own", title="Own", icon=f"addon:{write_png_icon()}")
    win = fresh_window()
    action = win._operation_actions["own"]
    win.set_window_theme("light")
    light = _icon_pixels(action)
    win.set_window_theme("dark")
    assert not action.icon().isNull()
    assert _icon_pixels(action) == light


def test_an_addon_png_that_will_not_decode_leaves_its_row_text_only(
    register_addon_operation, fresh_window, write_png_icon
):
    """Registration reads the header only, so a file with nothing behind a
    valid header loads, and the menu is built without its icon, not broken."""
    register_addon_operation(
        name="broken", title="Broken", icon=f"addon:{write_png_icon(header_only=True)}"
    )
    win = fresh_window()
    assert "Broken" in _row_titles(_adjustments_menu(win))
    assert win._operation_actions["broken"].icon().isNull()


def test_the_command_id_ignores_the_submenu(window):
    """`<menu>-<name>`, with no category in it, so a stored keybind outlives
    an operation moving submenu. The action is the one in Blur and Sharpen.
    Invert Colours is the case that actually moved, from Tone to Colour, and
    kept the id a keybind stored before the move names."""
    action = window._actions["effects-blur"]
    assert action is window._operation_actions["blur"]
    blur_and_sharpen = _submenus(_effects_menu(window))["Blur and Sharpen"]
    assert action in blur_and_sharpen.actions()

    invert = window._actions["adjustments-invert"]
    assert invert is window._operation_actions["invert"]
    adjustments = _submenus(_adjustments_menu(window))
    assert invert in adjustments["Colour"].actions()
    assert invert not in adjustments["Tone"].actions()

    threshold = window._actions["adjustments-threshold"]
    assert threshold is window._operation_actions["threshold"]
    assert threshold in adjustments["Tone"].actions()
    assert window._operation_actions["channel_mixer"] in adjustments["Colour"].actions()
    assert window._operation_actions["luma_alpha"] in adjustments["Alpha"].actions()


def test_every_builtin_operation_is_in_operation_actions(window):
    assert set(window._operation_actions) == {
        "alpha_threshold",
        "apply_colormap",
        "apply_translation",
        "channel_mixer",
        "luma_alpha",
        "match_colours",
        "shift_to_target",
        "auto_level",
        "auto_level_midtones",
        "auto_contrast",
        "invert",
        "brightness_contrast",
        "hue_saturation",
        "black_and_white",
        "black_and_white_mix",
        "color_balance",
        "exposure",
        "shadows_highlights",
        "threshold",
        "vibrance",
        "white_balance",
        "colorize",
        "colour_key",
        "colour_to_alpha",
        "curves",
        "gradient_map",
        "levels",
        "metallize",
        "posterize",
        "remove_background",
        "sepia",
        "set_alpha_max",
        "tint",
        "perspective_3d",
        "noise",
        "antialias",
        "bleed_edges",
        "blur",
        "box_blur",
        "motion_blur",
        "radial_blur",
        "zoom_blur",
        "clouds",
        "crystallize",
        "dents",
        "despeckle",
        "simplify_regions",
        "dither",
        "drop_shadow",
        "edge_detection",
        "emboss",
        "bevel",
        "extremes_gradient",
        "feather",
        "frame_gradient_map",
        "frame_hue_shift",
        "frame_jitter",
        "frosted_glass",
        "glow",
        "median",
        "local_contrast",
        "vignette",
        "seamless",
        "morphology",
        "oil_paint",
        "outline",
        "panel_shift",
        "pastel",
        "pixelate",
        "polar_coordinates",
        "quantize",
        "reduce_noise",
        "rgb_split",
        "scatter",
        "sharpen",
        "jitter",
        "kaleidoscope",
        "sine_wave",
        "skew",
        "smart_fill",
        "normal_map",
        "relight",
        "surface_blur",
        "swirl",
        "twist",
        "vanishing_point",
        "wobble",
        "grid",
        "checkerboard",
        "stripes",
        "maze",
    }


def test_an_operation_action_has_a_command_registry_row(window):
    """Every operation is keybindable: its action joins `_actions` (the
    keybind editor's complete table) under `<menu>-<name>`, generated by
    `command_registry._operation_commands` the same way a tool's row is."""
    from daubed.ops import OPERATIONS

    for name, action in window._operation_actions.items():
        command_id = f"{OPERATIONS[name].menu}-{name}"
        assert window._actions[command_id] is action


# ----------------------------------------------------------------------
# Availability gates the menu item
# ----------------------------------------------------------------------


def test_operations_are_disabled_with_no_document(window):
    for action in window._operation_actions.values():
        assert action.isEnabled() is False


def test_no_caller_asks_an_operation_availability_directly():
    """`can_run` is the gate; `availability` alone misses a locked or hidden
    layer, so a caller asking it would let an operation write a lock. A
    tool's `availability` is a different method, and a favourite slot's
    takes a slot rather than a document."""
    import re

    root = Path(__file__).resolve().parent.parent
    sources = sorted((root / "daubed" / "ui").rglob("*.py")) + [root / "daubed/ops/macro.py"]
    tools = {"tool_class", "TOOL_CLASSES[name]"}
    callers = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        for receiver in re.findall(r"([\w.\[\]()]+)\.availability\(document\b", text):
            if receiver not in tools:
                callers.append((path.name, receiver))
    assert callers == []


def _submenu_rows(window) -> list:
    """Every operation row reached by walking both menus' submenus, the way
    a user opens them, rather than through `_operation_actions`."""
    rows = []
    leading = {window._actions[command_id] for command_id in LEADING_ROWS}
    for menu in (_adjustments_menu(window), _effects_menu(window)):
        for submenu in _submenus(menu).values():
            rows += [a for a in submenu.actions() if not a.isSeparator()
                     and a not in leading and a.menu() is not window._recipes_menu]
    return rows


@pytest.mark.parametrize("make_document", [_indexed_document, _rgba_document])
def test_every_submenu_row_greys_and_tips_from_its_own_operation(window, make_document):
    """Opened through the window, so the refresh has to reach every row in
    every submenu of both menus. A refused row's status tip is its reason."""
    document = make_document()
    window._adopt_document(document, None)
    by_action = {action: name for name, action in window._operation_actions.items()}

    rows = _submenu_rows(window)
    assert {by_action[row] for row in rows} == set(window._operation_actions)
    refused = 0
    for row in rows:
        operation = window._operation(by_action[row])
        if operation.opens_new_image:
            assert row.isEnabled(), by_action[row]
            assert row.statusTip() == operation.status_tip, by_action[row]
            continue
        availability = operation.can_open(document)
        assert row.isEnabled() is availability.enabled, by_action[row]
        if availability.enabled:
            assert row.statusTip() == operation.status_tip, by_action[row]
        else:
            refused += 1
            assert row.statusTip() == availability.reason != "", by_action[row]
    assert 0 < refused < len(rows)


def _indexed_height():
    source = _indexed_document(transparent_index=5)
    source.active_layer.pixels[:] = np.arange(16).reshape(4, 4) % 6
    return source


@pytest.mark.parametrize("reopen", [False, True], ids=["repeat", "reopen"])
def test_normal_map_menu_and_repeat_create_a_map_even_from_a_locked_indexed_source(
    window, monkeypatch, reopen,
):
    source = _indexed_height()
    source.active_layer.locked = True
    source.offsets = Point(2, -3)
    source.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    window._adopt_document(source, None)
    before = source.active_layer.pixels.copy()
    palette = source.palette
    opened = []

    def accept(dialog):
        opened.append(window.document)
        depth, _smoothing = dialog.findChildren(QSlider)
        if len(opened) == 1:
            depth.setValue(23)
        else:
            assert depth.value() == 23
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    action = window._operation_actions["normal_map"]
    assert action in _submenus(_effects_menu(window))["Texture"].actions()
    assert action.isEnabled() and not action.icon().isNull()
    action.trigger()

    result = window.document
    assert opened == [result] and result is not source
    assert len(window._docset) == 2 and window._docset.active.path is None
    assert result.kind is PixelKind.RGBA8
    assert result.size == source.size
    assert result.selection is result.offsets is None
    assert len(result.layers) == 1 and result.active_layer.name == "Normal map"
    assert np.all(result.active_layer.pixels[..., 3] == 255)
    assert len(result.history.undo_items()) == 1
    assert "GZDoom also needs a specular map" in window.status_message
    np.testing.assert_array_equal(source.active_layer.pixels, before)
    assert source.palette is palette and not source.history.can_undo
    assert window._last_effect[1]["depth"] == 23
    # Repeat must read the last successful values, not the operation instance.
    window._operation("normal_map").set_option("depth", 2)

    window.activate_document(0)
    repeat = window._actions["effects-reopen-last" if reopen else "effects-repeat-last"]
    assert repeat.isEnabled()
    repeat.trigger()
    assert len(opened) == 1 + reopen
    assert len(window._docset) == 3 and window.document is not result
    np.testing.assert_array_equal(window.document.active_layer.pixels, result.active_layer.pixels)


@pytest.mark.parametrize(
    "exit_path", ["reject", "refuse", "unchanged", "exception", "cancel_progress"]
)
def test_normal_map_discards_unapplied_copy_and_returns_to_original_source(
    window,
    monkeypatch,
    exit_path,
):
    from PyQt5.QtCore import QCoreApplication, QEvent

    from daubed.ui import progress

    source = _indexed_height()
    window._adopt_document(source, None)
    secondary = _rgba_document()
    secondary.layers.append(Layer(secondary.active_layer.pixels.copy(), "Second layer"))
    window._adopt_document(secondary, None, append=True)
    other = window._docset.active
    window.activate_document(0)
    window._docset.select_range([other.uid], add=True)
    window._refresh_image_selection()
    assert window._actions["image-flatten"].isEnabled()
    operation = window._operation("normal_map")
    monkeypatch.setattr(
        OperationDialog,
        "exec_",
        lambda _: QDialog.Rejected if exit_path == "reject" else QDialog.Accepted,
    )

    def apply(*args, **kwargs):
        if exit_path == "exception":
            raise RuntimeError("while applying")
        assert exit_path == "unchanged"
        return False

    if exit_path == "refuse":
        monkeypatch.setattr(window, "_store_operation_values", lambda *_: False)
    if exit_path == "cancel_progress":
        reporter = CancelAfter(1)
        monkeypatch.setattr(progress, "open_progress", lambda *_: nullcontext(reporter))
    else:
        monkeypatch.setattr(operation, "apply", apply)
    if exit_path == "exception":
        with pytest.raises(RuntimeError, match="while applying"):
            window.run_operation("normal_map")
    else:
        window.run_operation("normal_map")

    assert len(window._docset) == 2 and window.document is source
    assert len(window._docset.selection()) == 2
    assert window._actions["file-close-selected"].isEnabled()
    assert window._actions["window-deselect-images"].isEnabled()
    assert window._actions["image-flatten"].isEnabled()
    if exit_path == "cancel_progress":
        assert len(reporter.calls) == 1
    assert not source.history.can_undo
    assert not window._operation_running
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not window.findChildren(OperationDialog)


def test_normal_map_cancel_restores_the_sources_current_view(window, qapp, monkeypatch):
    from daubed.ui.canvas_widget import ZOOM_STEPS

    source = Document(Size(128, 128), PixelKind.RGBA8, [
        Layer(np.full((128, 128, 4), 255, dtype=np.uint8)),
    ])
    window._adopt_document(source, None)
    window.show()
    qapp.processEvents()
    canvas = window.canvas
    index = ZOOM_STEPS.index(16.0)
    canvas.set_zoom_index(index)
    hbar, vbar = canvas.horizontalScrollBar(), canvas.verticalScrollBar()
    hbar.setValue(83)
    vbar.setValue(97)
    assert (hbar.value(), vbar.value()) == (83, 97)
    monkeypatch.setattr(OperationDialog, "exec_", lambda _: QDialog.Rejected)

    window.run_operation("normal_map")

    assert window.document is source
    assert (canvas.zoom_index, hbar.value(), vbar.value()) == (index, 83, 97)


def test_normal_map_menu_refuses_animation_before_opening_a_copy(window, monkeypatch):
    source = _rgba_document()
    source.active_layer.frame = FrameInfo(100)
    source.layers.append(Layer(source.active_layer.pixels.copy(), "Frame 2", frame=FrameInfo(100)))
    window._adopt_document(source, None)
    monkeypatch.setattr(OperationDialog, "exec_", lambda _: pytest.fail("opened a dialog"))
    window.run_operation("normal_map")
    assert len(window._docset) == 1 and window.document is source
    assert window.status_message == "Normal Map works on a still image, not an animation."


def test_normal_map_menu_accepts_a_still_image_with_several_visible_layers(window, monkeypatch):
    source = _rgba_document()
    pixels = source.active_layer.pixels.copy()
    pixels[:, 2:, :3] = 0
    source.layers.append(Layer(pixels, "Height", opacity=0.5))
    window._adopt_document(source, None)
    monkeypatch.setattr(OperationDialog, "exec_", lambda _: QDialog.Accepted)
    window.run_operation("normal_map")
    assert len(window._docset) == 2
    assert np.any(window.document.active_layer.pixels[..., 0] != 128)
    assert len(source.layers) == 2 and not source.history.can_undo


def test_normal_map_menu_uses_only_the_active_image_of_a_strip_selection(window, monkeypatch):
    window._adopt_document(_rgba_document(), None)
    first = window._docset.active
    window._adopt_document(_indexed_height(), None, append=True)
    window._docset.select_range([first.uid], add=True)
    assert len(window._docset.selection()) == 2
    monkeypatch.setattr(window, "_ask_selection_run", lambda *_: pytest.fail("asked about batch"))
    monkeypatch.setattr(OperationDialog, "exec_", lambda _: QDialog.Accepted)
    window.run_operation("normal_map")
    assert len(window._docset) == 3
    assert window.status_message.startswith("Active image only.")
    assert not first.document.history.can_undo


def test_normal_map_macro_applies_in_place_or_explains_why_it_refuses_indexed():
    from daubed.ops.macro import Macro, MacroStep, replay

    macro = Macro("normal-test", "Normal test", (MacroStep("normal_map", {}),))
    rgba = _rgba_document()
    assert replay(macro, rgba).applied == 1
    np.testing.assert_array_equal(rgba.active_layer.pixels[0, 0], (128, 128, 255, 255))
    indexed = _indexed_height()
    result = replay(macro, indexed)
    assert result.applied == 0
    assert "Convert to Truecolour" in result.reason
    assert "makes a new image" in result.reason


def test_invert_is_enabled_on_an_indexed_document_with_no_selection(window):
    window._document = _indexed_document()
    window._update_document_actions()
    assert window._operation_actions["invert"].isEnabled() is True


def test_invert_is_disabled_on_an_indexed_document_with_a_selection(window):
    doc = _indexed_document()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    window._update_document_actions()
    action = window._operation_actions["invert"]
    assert action.isEnabled() is False
    assert action.statusTip()  # names why


def test_invert_is_enabled_on_a_truecolour_document_with_a_selection(window):
    doc = _rgba_document()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    window._update_document_actions()
    assert window._operation_actions["invert"].isEnabled() is True


def test_threshold_is_enabled_on_an_indexed_document_with_a_selection(window):
    doc = _indexed_document()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    window._update_document_actions()
    assert window._operation_actions["threshold"].isEnabled()


def test_set_alpha_max_greys_on_an_indexed_document_with_a_selection(window):
    """Its refusal is a different sentence from Invert's, so it gets its own
    pair rather than riding the ones above: the palette's alpha column, not
    its colours, is what a selection cannot narrow."""
    doc = _indexed_document(transparent_index=3)
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    window._update_document_actions()
    action = window._operation_actions["set_alpha_max"]
    assert action.isEnabled() is False
    assert "transparency" in action.statusTip()


def test_set_alpha_max_is_enabled_on_a_truecolour_document_with_a_selection(window):
    doc = _rgba_document()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    window._update_document_actions()
    assert window._operation_actions["set_alpha_max"].isEnabled() is True


def test_alpha_threshold_greys_on_an_indexed_document_with_a_selection(window):
    doc = _indexed_document(transparent_index=3)
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    window._update_document_actions()
    action = window._operation_actions["alpha_threshold"]
    assert action.isEnabled() is False
    assert "transparency" in action.statusTip()


def test_alpha_threshold_is_enabled_on_a_truecolour_document_with_a_selection(window):
    doc = _rgba_document()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    window._update_document_actions()
    assert window._operation_actions["alpha_threshold"].isEnabled() is True


def test_colour_key_is_enabled_on_a_truecolour_document_with_a_selection(window):
    doc = _rgba_document()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    window._update_document_actions()
    assert window._operation_actions["colour_key"].isEnabled() is True


def test_colour_key_stays_enabled_under_a_selection_while_the_palette_has_a_transparent_entry(
    window,
):
    """Keying then rewrites pixels on the active layer, which a selection
    narrows, so there is nothing to refuse."""
    doc = _indexed_document(transparent_index=3)
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    window._update_document_actions()
    assert window._operation_actions["colour_key"].isEnabled() is True


def test_colour_key_greys_under_a_selection_when_the_palette_has_no_transparent_entry(window):
    """Keying then turns the key entry transparent on every layer, which a
    selection cannot narrow, and the row says so."""
    doc = _indexed_document(transparent_index=3)
    doc.palette = doc.palette.with_entry(3, (60, 60, 60, 255))
    assert doc.palette.transparent_index is None
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    window._update_document_actions()
    action = window._operation_actions["colour_key"]
    assert action.isEnabled() is False
    assert "no transparent entry" in action.statusTip()


def test_ctrl_l_on_a_truecolour_image_opens_levels_with_no_menu_open(
    window, monkeypatch
):
    """Through Qt's own shortcut dispatch, so the key has to be on the row
    that lives inside the Tone submenu, not merely in the command table."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    from daubed.ui.levels_dialog import LevelsDialog

    shown = []

    def reject(self):
        shown.append(self)
        return QDialog.Rejected

    monkeypatch.setattr(LevelsDialog, "exec_", reject)
    window._adopt_document(_rgba_document(), None)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_L, Qt.ControlModifier)

    assert len(shown) == 1
    assert len(window.document.history.undo_items()) == 0


# ----------------------------------------------------------------------
# run_operation: zero-parameter applies directly
# ----------------------------------------------------------------------


def test_running_invert_applies_directly_with_no_dialog(window, monkeypatch):
    def _boom(self):
        raise AssertionError("a zero-parameter operation must not open a dialog")

    monkeypatch.setattr(OperationDialog, "exec_", _boom)

    doc = _indexed_document(transparent_index=2)
    window._document = doc
    before = doc.palette
    window.run_operation("invert")
    assert doc.palette is not before
    assert len(doc.history.undo_items()) == 1


def test_invert_from_the_menu_on_a_loaded_sprite_saves_a_negated_palette_over_the_same_indices(
    window, tmp_path
):
    """Read back through Pillow rather than this program's own reader. The
    fixture's transparent index is 4 and its alpha column holds a ramp."""
    from PIL import Image

    from daubed.io import png_doc
    from tests.ops_fixtures import indexed_doc

    source = indexed_doc()
    path = tmp_path / "sprite.png"
    png_doc.save(source, path)
    entries = np.asarray(source.palette.entries)
    window.load_path(path)

    window._operation_actions["invert"].trigger()
    assert window.save_file() is True

    with Image.open(path) as image:
        assert image.mode == "P"
        indices = np.asarray(image)
        rgb = np.asarray(image.getpalette()[: 3 * len(entries)]).reshape(-1, 3)
        transparency = image.info["transparency"]
    np.testing.assert_array_equal(indices, source.layers[0].pixels)
    np.testing.assert_array_equal(rgb, 255 - entries[:, :3].astype(int))
    assert list(transparency) == entries[: len(transparency), 3].tolist()
    assert len(transparency) == source.palette.trns_length


def test_running_invert_with_nothing_open_does_nothing(window):
    window.run_operation("invert")  # must not raise


def test_running_invert_while_refused_does_nothing(window):
    doc = _indexed_document()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = doc
    before = doc.palette
    window.run_operation("invert")
    assert doc.palette is before
    assert doc.history.undo_items() == ()


# ----------------------------------------------------------------------
# run_operation: parameterised shows a dialog
# ----------------------------------------------------------------------


def test_running_brightness_contrast_shows_a_dialog_and_applies_on_accept(
    window, monkeypatch
):
    seen_operations = []

    def _accept(self):
        seen_operations.append(self)
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", _accept)
    monkeypatch.setattr(
        OperationDialog, "values", lambda self: {"brightness": 30, "contrast": 0}
    )

    doc = _indexed_document()
    window._document = doc
    before = doc.palette
    window.run_operation("brightness_contrast")

    assert len(seen_operations) == 1
    assert doc.palette is not before
    assert len(doc.history.undo_items()) == 1
    operation = window._operation("brightness_contrast")
    assert operation.option("brightness") == 30
    assert operation.option("contrast") == 0


def test_cancelling_the_dialog_applies_nothing(window, monkeypatch):
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: QDialog.Rejected)

    doc = _indexed_document()
    window._document = doc
    before = doc.palette
    window.run_operation("brightness_contrast")

    assert doc.palette is before
    assert doc.history.undo_items() == ()


def test_zero_and_zero_through_the_dialog_records_nothing(window, monkeypatch):
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(
        OperationDialog, "values", lambda self: {"brightness": 0, "contrast": 0}
    )

    doc = _indexed_document()
    window._document = doc
    before = doc.palette
    window.run_operation("brightness_contrast")

    assert doc.palette is before
    assert doc.history.undo_items() == ()


def test_a_brightness_contrast_preset_without_a_method_keeps_the_dialogs(window):
    """The app-wide partial-preset rule: a preset saved before Method existed
    leaves the combo where it is. Pinned so changing that is deliberate."""
    op = window._operation("brightness_contrast")
    op.set_option("method", "together")
    dialog = OperationDialog(op, _rgba_document(), preview=lambda _: None)
    try:
        assert dialog.values()["method"] == "together"
        dialog._apply_preset({"brightness": 10, "contrast": 20})
        values = dialog.values()
        assert (values["method"], values["brightness"], values["contrast"]) == (
            "together",
            10,
            20,
        )
    finally:
        dialog.deleteLater()


# ----------------------------------------------------------------------
# One instance per operation, sticky across reopenings
# ----------------------------------------------------------------------


def test_the_same_operation_instance_is_reused(window):
    first = window._operation("invert")
    second = window._operation("invert")
    assert first is second


# ----------------------------------------------------------------------
# run_operation: the custom-dialog seam
# ----------------------------------------------------------------------


class _FakeOperation(Operation):
    """A registered-looking operation whose dialog is hand-built.

    Local to this file on purpose: the seam has to be exercisable with no
    real custom dialog in the program, or the first operation to grow one
    would be carrying the seam's coverage as well as its own.
    """

    name = "fake"
    title = "Fake"
    menu = MENU_ADJUSTMENTS
    status_tip = "A fake operation."
    dialog = "fake"

    def __init__(self) -> None:
        super().__init__()
        self.applied: list[dict] = []

    def options_schema(self):
        return (IntOption("amount", "Amount", 0, 10, 0),)

    def apply(self, document, values):
        self.applied.append(dict(values))
        return False


class _StubDialog:
    """Meets `custom_dialogs`'s contract and nothing more."""

    instances: list = []
    result = QDialog.Accepted
    raises = False

    def __init__(self, operation, document=None, parent=None, *, preview=None):
        self.operation = operation
        self.document = document
        self.parent = parent
        self.preview = preview
        type(self).instances.append(self)

    def exec_(self) -> int:
        if type(self).raises:
            raise RuntimeError("boom inside exec_")
        return type(self).result

    def values(self) -> dict:
        return {"amount": 7}


@pytest.fixture
def fake_custom_operation(window, monkeypatch):
    """A window whose `fake` operation opens `_StubDialog`."""
    from daubed.ui import custom_dialogs

    _StubDialog.instances = []
    _StubDialog.result = QDialog.Accepted
    _StubDialog.raises = False
    operation = _FakeOperation()
    window._operations["fake"] = operation
    monkeypatch.setitem(custom_dialogs.CUSTOM_DIALOGS, "fake", _StubDialog)
    window._document = _indexed_document()
    return operation


def test_an_operation_naming_a_dialog_opens_that_one_not_the_generated_one(
    fake_custom_operation, window, monkeypatch
):
    def _boom(self):
        raise AssertionError("the generated dialog must not open")

    monkeypatch.setattr(OperationDialog, "exec_", _boom)

    window.run_operation("fake")

    assert len(_StubDialog.instances) == 1
    dialog = _StubDialog.instances[0]
    assert dialog.operation is fake_custom_operation
    assert dialog.document is window._document
    assert dialog.parent is window
    assert fake_custom_operation.option("amount") == 7


def test_an_unknown_dialog_key_raises_rather_than_falling_back(window, monkeypatch):
    """A silent fallback would open a form of plain spin boxes and read as
    the custom dialog not working, which is a much longer trip to the cause."""
    operation = _FakeOperation()
    operation.dialog = "no-such-dialog"
    window._operations["fake"] = operation
    window._document = _indexed_document()

    with pytest.raises(KeyError, match="no-such-dialog"):
        window.run_operation("fake")


def test_rejecting_a_custom_dialog_applies_nothing(fake_custom_operation, window):
    _StubDialog.result = QDialog.Rejected
    window.run_operation("fake")
    assert fake_custom_operation.applied == []
    assert fake_custom_operation.option("amount") == 0


def test_the_preview_is_cleared_when_a_custom_dialog_is_rejected(
    fake_custom_operation, window
):
    _StubDialog.result = QDialog.Rejected
    window.canvas.set_preview(object())
    window.run_operation("fake")
    assert window.canvas.preview is None


def test_the_preview_is_cleared_when_a_custom_dialog_is_accepted(
    fake_custom_operation, window
):
    window.canvas.set_preview(object())
    window.run_operation("fake")
    assert window.canvas.preview is None


def test_the_preview_is_cleared_when_exec_raises(fake_custom_operation, window):
    """The `finally` rather than a clear on each exit path: a crash inside a
    modal `exec_()` is exactly when a preview would otherwise be left on the
    canvas with nothing able to take it off."""
    _StubDialog.raises = True
    window.canvas.set_preview(object())
    with pytest.raises(RuntimeError, match="boom"):
        window.run_operation("fake")
    assert window.canvas.preview is None


def test_a_custom_dialog_is_handed_a_preview_callable_that_reaches_the_canvas(
    fake_custom_operation, window
):
    window.run_operation("fake")
    dialog = _StubDialog.instances[0]
    spec = object()
    dialog.preview(spec)
    assert window.canvas.preview is spec
    dialog.preview(None)
    assert window.canvas.preview is None


def test_every_registered_dialog_key_has_a_dialog_and_every_dialog_a_key():
    """Pinned as a pair, so neither side can gain an entry the other has
    never heard of."""
    from daubed.ui.custom_dialogs import CUSTOM_DIALOGS

    declared = {cls.dialog for cls in OPERATIONS.values() if cls.dialog}
    assert set(CUSTOM_DIALOGS) == declared


def test_every_custom_dialog_meets_the_contract():
    """Structural, so a second hand-built dialog inherits the contract rather
    than rediscovering it from whichever one was written first."""
    import inspect

    from daubed.ui.custom_dialogs import CUSTOM_DIALOGS
    from daubed.ui.operation_dialog import OperationDialog

    for key, cls in {**CUSTOM_DIALOGS, "generated": OperationDialog}.items():
        signature = inspect.signature(cls.__init__)
        parameters = signature.parameters
        assert "operation" in parameters, key
        assert parameters["document"].default is None, key
        assert parameters["parent"].default is None, key
        for keyword in ("preview", "layers"):
            assert parameters[keyword].kind is inspect.Parameter.KEYWORD_ONLY, (key, keyword)
            assert parameters[keyword].default is None, (key, keyword)
        assert callable(getattr(cls, "exec_", None)), key
        assert callable(getattr(cls, "values", None)), key


def test_dialog_for_names_the_key_it_could_not_find():
    from daubed.ui.custom_dialogs import dialog_for

    with pytest.raises(KeyError, match="mystery"):
        dialog_for("mystery")


def test_only_the_decided_operations_use_a_custom_dialog():
    assert {name: cls.dialog for name, cls in OPERATIONS.items() if cls.dialog} == {
        "apply_colormap": "apply_colormap",
        "apply_translation": "apply_translation",
        "dither": "dither",
        "edge_detection": "edge_detection",
        "hue_saturation": "hue_saturation",
        "levels": "levels",
        "threshold": "threshold",
        "channel_mixer": "channel_mixer",
        "match_colours": "match_colours",
        "shift_to_target": "shift_to_target",
        "white_balance": "white_balance",
    }


def test_dither_is_truecolour_only_and_reopens_on_layers_with_stale_former_target(
    window, monkeypatch
):
    from daubed.core.layer import Layer
    from daubed.core.preview import LayersPreview
    from daubed.ui.dither_dialog import DitherDialog

    action = window._actions["effects-dither"]
    assert action in _submenus(_effects_menu(window))["Stylize"].actions()
    window._adopt_document(_indexed_document(), None)
    assert not action.isEnabled() and "truecolour" in action.statusTip()

    doc = _rgba_document()
    doc.add_layer(Layer(doc.active_layer.pixels.copy(), name="Second"))
    window._adopt_document(doc, None)
    monkeypatch.setattr(window, "_operation_layer_members", lambda: [0, 1])
    operation = window._operation("dither")
    operation.set_option("target", "former")
    window._update_document_actions()
    assert action.isEnabled()
    before = [layer.pixels.copy() for layer in doc.layers]
    pushed = []
    monkeypatch.setattr(window, "_set_operation_preview", pushed.append)

    def reject(dialog):
        assert dialog.values()["target"] == "rgb"
        assert isinstance(pushed[-1], LayersPreview)
        return QDialog.Rejected

    monkeypatch.setattr(DitherDialog, "exec_", reject)
    action.trigger()
    assert pushed and pushed[-1] is None
    assert operation.option("target") == "former"
    assert not doc.history.can_undo
    for layer, old in zip(doc.layers, before, strict=True):
        np.testing.assert_array_equal(layer.pixels, old)


@pytest.mark.parametrize(
    "name, category", [("edge_detection", "Edges"), ("crystallize", "Stylize")]
)
@pytest.mark.parametrize("kind", ["rgba", "indexed"])
def test_an_effect_can_open_on_both_kinds_but_not_a_locked_or_hidden_layer(
    window, kind, name, category
):
    doc = _rgba_document() if kind == "rgba" else _indexed_document()
    window._document = doc
    action = window._operation_actions[name]
    submenu = _submenus(_effects_menu(window))[category]
    assert action in submenu.actions()
    if name == "crystallize":
        assert action.text() == "Crystallize..."
    window._update_document_actions()
    assert action.isEnabled()
    layer = doc.layers[0]
    layer.locked = True
    window._update_document_actions()
    assert not action.isEnabled() and "locked" in action.statusTip().lower()
    layer.locked = False
    layer.visible = False
    window._update_document_actions()
    assert not action.isEnabled() and "hidden" in action.statusTip().lower()


def test_edge_dialog_defaults_and_document_only_field_states(qapp):
    from daubed.ui.custom_dialogs import dialog_for

    operation = OPERATIONS["edge_detection"]()
    factory = dialog_for(operation.dialog)
    empty = factory(operation, primary=(1, 2, 3, 4))
    rgba = factory(operation, _rgba_document())
    indexed = factory(operation, _indexed_document(transparent_index=3))
    try:
        assert empty.values() == {
            "operator": "sobel", "source": "luma", "direction": "all", "angle": 0,
            "threshold": 15, "grow": 0, "rgba_output": "magnitude",
            "ink_colour": (0, 0, 0, 255), "edge_index": 0,
        }
        for dialog in (empty, rgba, indexed):
            assert not dialog.use_primary_button.isEnabled()
            assert dialog.preset_row is not None
            assert all(field.toolTip() for _, field in dialog._resettable.values())
        assert rgba.preview_box.isChecked()
        assert indexed.preview_box.isChecked()
        assert {name for name, (_, f) in rgba._resettable.items() if not f.isEnabled()} == {
            "edge_index"
        }
        assert {name for name, (_, f) in indexed._resettable.items() if not f.isEnabled()} == {
            "ink_colour", "rgba_output"
        }
        output = indexed._resettable["rgba_output"][1]
        assert output.statusTip() == "Indexed images paint edges with the chosen palette index."
        rgba._apply_preset({"operator": "laplacian", "direction": "angle"})
        assert rgba._resettable["angle"][1].isEnabled()
        assert rgba._resettable["ink_colour"][1].isEnabled()
    finally:
        for dialog in (empty, rgba, indexed):
            dialog.deleteLater()


def test_edge_dialog_shows_effective_index_for_preset_and_limits_user_edits(qapp):
    from daubed.ui.custom_dialogs import dialog_for

    doc = _indexed_document(transparent_index=3)
    doc.layers[0].pixels[:, 2:] = 5
    operation = OPERATIONS["edge_detection"]()
    operation.set_option("edge_index", 247)
    pushed = []
    dialog = dialog_for(operation.dialog)(operation, doc, preview=pushed.append)
    field = dialog._resettable["edge_index"][1]
    assert len(pushed) == 1
    assert (field.minimum(), field.maximum(), field.value()) == (0, 5, 5)
    assert dialog.values()["edge_index"] == 247
    field.setValue(2)
    dialog._apply_preset({"edge_index": 100})
    assert field.value() == 5
    assert len(pushed) == 3
    np.testing.assert_array_equal(pushed[-1].render(Rect(0, 0, 4, 4))[0], [0, 5, 5, 5])
    assert operation.option("edge_index") == 247
    dialog.deleteLater()


@pytest.mark.parametrize("kind", ["rgba", "indexed"])
def test_edge_use_primary_copies_snapshot_once_and_cancel_does_not_remember(
    window, monkeypatch, kind
):
    from daubed.ui.edge_detection_dialog import EdgeDetectionDialog

    doc = _rgba_document() if kind == "rgba" else _indexed_document(transparent_index=3)
    window._adopt_document(doc, None)
    if kind == "rgba":
        name, primary = "ink_colour", (13, 72, 95, 128)
        window.colours_panel.set_primary(primary)
    else:
        name, primary = "edge_index", 4
        window.palette_panel.strip.set_selected(primary)
    operation = window._operation("edge_detection")
    defaults = operation.options
    pushed = []
    monkeypatch.setattr(window, "_set_operation_preview", pushed.append)

    def reject(dialog):
        assert dialog.values() == defaults
        if kind == "rgba":
            window.colours_panel.set_primary((1, 2, 3, 4))
        else:
            window.palette_panel.strip.set_selected(2)
        dialog.use_primary_button.click()
        assert dialog.values() == {**defaults, name: primary}
        assert len(pushed) == 2 and all(value is not None for value in pushed)
        dialog.use_primary_button.click()
        assert len(pushed) == 2
        return QDialog.Rejected

    monkeypatch.setattr(EdgeDetectionDialog, "exec_", reject)
    window._operation_actions["edge_detection"].trigger()
    assert len(pushed) == 3 and pushed[-1] is None
    assert operation.options == defaults
    assert not doc.history.undo_items()


def test_edge_detection_batch_and_macro_use_each_targets_kind(window, tmp_path, monkeypatch):
    from daubed import macro_store
    from daubed.ops.macro import Macro, replay, step_from
    from daubed.ui.edge_detection_dialog import EdgeDetectionDialog

    indexed = _indexed_document(transparent_index=3)
    indexed.layers[0].pixels[:, 2:] = 5
    palette = indexed.palette
    rgba = _rgba_document()
    rgba.layers[0].pixels[:, 2:, :3] = 200
    rgba_before = rgba.layers[0].pixels.copy()
    window._adopt_document(indexed, None)
    window._adopt_document(rgba, None, append=True)
    window._operation("edge_detection").set_option("edge_index", 4)
    ink = (51, 61, 71, 255)
    window.colours_panel.set_primary(ink)

    def accept(dialog):
        dialog._apply_preset({"rgba_output": "ink"})
        dialog.use_primary_button.click()
        return QDialog.Accepted

    monkeypatch.setattr(EdgeDetectionDialog, "exec_", accept)
    window._operation_actions["edge_detection"].trigger()
    after = rgba_before.copy()
    after[:, 1:3] = ink
    np.testing.assert_array_equal(rgba.layers[0].pixels, after)
    assert [item.description for item in rgba.history.undo_items()] == ["Edge Detection"]
    assert rgba.history.undo(rgba)
    np.testing.assert_array_equal(rgba.layers[0].pixels, rgba_before)

    values = window._operation("edge_detection").options
    step = step_from("edge_detection", values, {})
    macro_store.save(Macro("edges", "Edges", (step,)), tmp_path)
    (macro,), errors = macro_store.load_all(tmp_path)
    assert not errors
    window.colours_panel.set_primary((0, 255, 0, 255))
    assert replay(macro, rgba).completed
    np.testing.assert_array_equal(rgba.layers[0].pixels, after)
    assert rgba.history.undo(rgba)
    window._apply_operation_to(list(window._docset), "edge_detection", values)
    np.testing.assert_array_equal(rgba.layers[0].pixels, after)
    np.testing.assert_array_equal(indexed.layers[0].pixels, [[0, 4, 4, 5]] * 4)
    assert indexed.palette is palette


@pytest.mark.parametrize("name", ["median", "despeckle", "simplify_regions", "surface_blur"])
def test_noise_reduction_dialog_availability_and_preview_controls(window, name):
    from daubed.ui.operation_dialog import OperationDialog

    rgba = _rgba_document()
    window._adopt_document(rgba, None)
    action = window._operation_actions[name]
    assert action.isEnabled()
    rgba.active_layer.locked = True
    window._update_operation_actions()
    assert not action.isEnabled()
    rgba.active_layer.locked = False
    rgba.active_layer.visible = False
    window._update_operation_actions()
    assert not action.isEnabled()

    indexed = _indexed_document(transparent_index=3)
    window._adopt_document(indexed, None)
    operation = window._operation(name)
    if name == "surface_blur":
        assert not action.isEnabled()
        assert "Convert to Truecolour" in operation.can_run(indexed).reason
    else:
        assert action.isEnabled()
    if name == "median":
        operation.set_option("percentile", 35)
    dialog = OperationDialog(
        operation, indexed if name == "median" else rgba, preview=lambda _: None
    )
    try:
        assert dialog.preset_row is not None
        assert 0 < dialog.sizeHint().width() <= 650
        assert 0 < dialog.sizeHint().height() <= 600
        if name == "median":
            field = dialog._resettable["percentile"][1]
            assert not field.isEnabled()
            assert dialog.values()["percentile"] == 35
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("name, title, radius, strength", [
    ("oil_paint", "Oil Paint...", (1, 12, 3), 100),
    ("pastel", "Pastel...", (2, 12, 4), 75),
])
def test_artistic_effect_dialog_and_indexed_refusal(window, name, title, radius, strength):
    rgba = _rgba_document()
    window._adopt_document(rgba, None)
    action = window._operation_actions[name]
    assert action.text() == title and action.isEnabled()
    assert action in _submenus(_effects_menu(window))["Stylize"].actions()
    for field, refused_value in (("locked", True), ("visible", False)):
        previous = getattr(rgba.active_layer, field)
        setattr(rgba.active_layer, field, refused_value)
        window._update_operation_actions()
        assert not action.isEnabled()
        setattr(rgba.active_layer, field, previous)

    op = window._operation(name)
    dialog = OperationDialog(op, rgba, preview=lambda _: None)
    try:
        assert dialog.preset_row is not None and dialog.preview_box is not None
        assert dialog.help_button is not None
        assert 0 < dialog.sizeHint().height() <= 600
        expected = {"radius": radius, "strength": (0, 100, strength)}
        if name == "pastel":
            expected.update(grain=(0, 100, 50), seed=(0, 99999, dialog.values()["seed"]))
        opening = dialog.values()
        for key, (lo, hi, default) in expected.items():
            spin = dialog._resettable[key][1].spin
            assert (spin.minimum(), spin.maximum(), opening[key]) == (lo, hi, default)
            spin.setValue(lo if default != lo else hi)
        dialog._restore_defaults()
        assert dialog.values() == opening
    finally:
        dialog.deleteLater()

    indexed = _indexed_document(transparent_index=3)
    window._adopt_document(indexed, None)
    assert not action.isEnabled()
    assert action.statusTip() == op.can_run(indexed).reason
    assert "Convert to Truecolour" in action.statusTip()


@pytest.mark.parametrize("name", ["oil_paint", "pastel"])
def test_artistic_effect_batch_changes_only_the_truecolour_target(window, name):
    indexed = _indexed_document(transparent_index=3)
    saved_indices = indexed.active_layer.pixels.copy()
    saved_palette = indexed.palette.entries.copy()
    rgba = _rgba_document()
    rgba.active_layer.pixels[:, 2, :3] = (240, 130, 25)
    original = rgba.active_layer.pixels.copy()
    window._adopt_document(indexed, None)
    window._adopt_document(rgba, None, append=True)

    window._apply_operation_to(list(window._docset), name, {"strength": 100})

    assert not np.array_equal(rgba.active_layer.pixels, original)
    assert len(rgba.history.undo_items()) == 1
    assert not indexed.history.can_undo
    np.testing.assert_array_equal(indexed.active_layer.pixels, saved_indices)
    np.testing.assert_array_equal(indexed.palette.entries, saved_palette)


def _bevel_indexed(length):
    entries = np.full((length, 4), 255, np.uint8)
    entries[:, :3] = np.arange(length, dtype=np.uint8)[:, None]
    entries[3, 3] = 0
    pixels = np.full((8, 8), 1, np.uint8)
    return Document(Size(8, 8), PixelKind.INDEX8, [Layer(pixels)], palette=Palette(entries))


def test_bevel_dialog_keeps_requested_endpoint_through_typing_and_preset(
    window, qapp, tmp_path, monkeypatch
):
    from PyQt5.QtTest import QTest

    from daubed import preset_store

    short = _bevel_indexed(6)
    window._adopt_document(short, None)
    operation = window._operation("bevel")
    preview = []
    dialog = OperationDialog(operation, short, preview=preview.append)
    dialog.show()
    try:
        assert dialog.preview_box.isChecked()
        np.testing.assert_array_equal(preview[-1].render(short.rect), short.active_layer.pixels)
        assert {
            name for name, (_, field) in dialog._resettable.items() if not field.isEnabled()
        } == {
            "highlight_colour",
            "shadow_colour",
        }
        assert "truecolour" in dialog._resettable["highlight_colour"][1].statusTip()
        field = dialog._resettable["highlight_index"][1]
        assert field.maximum() == 255 and "last entry" in field.toolTip()
        field.setFocus()
        field.selectAll()
        QTest.keyClicks(field, "9")
        dialog.preview_box.setFocus()
        qapp.processEvents()
        assert field.value() == dialog.values()["highlight_index"] == 9
        preset_store.save("My ramp", "bevel", dialog.values(), tmp_path)
        (saved,), errors = preset_store.load_all(tmp_path, "bevel")
        assert not errors and saved.values["highlight_index"] == 9
        field.setValue(0)
        dialog._apply_preset(saved.values)
        assert field.value() == 9
    finally:
        dialog.close()
        dialog.deleteLater()

    before = short.active_layer.pixels.copy()
    selection = Selection.from_rect(Rect(0, 1, 8, 6))
    short.selection = selection
    action = window._operation_actions["bevel"]
    assert action in _submenus(_effects_menu(window))["Stylize"].actions()
    assert action.isEnabled()
    for field, reason, value in [("locked", "locked", True), ("visible", "hidden", False)]:
        setattr(short.active_layer, field, value)
        window._update_operation_actions()
        assert not action.isEnabled() and reason in action.statusTip().lower()
        setattr(short.active_layer, field, not value)
    window._update_operation_actions()
    monkeypatch.setattr(window, "_set_operation_preview", preview.append)
    committed = []

    def edit(form):
        form._apply_preset({**saved.values, "angle": 0, "depth": 100, "width": 1})
        form.preview_box.setChecked(False)
        assert preview[-1] is None
        form.preview_box.setChecked(True)
        result = preview[-1].render(short.rect)
        assert result[3, -1] == 5 and result[0, -1] == 1
        np.testing.assert_array_equal(short.active_layer.pixels, before)
        assert not short.history.undo_items()
        committed.append(result)

    monkeypatch.setattr(OperationDialog, "exec_", lambda form: edit(form) or QDialog.Rejected)
    action.trigger()
    assert preview[-1] is None and not short.history.undo_items()
    assert operation.option("highlight_index") == 0
    np.testing.assert_array_equal(short.active_layer.pixels, before)

    monkeypatch.setattr(OperationDialog, "exec_", lambda form: edit(form) or QDialog.Accepted)
    action.trigger()
    assert preview[-1] is None and operation.option("highlight_index") == 9
    np.testing.assert_array_equal(short.active_layer.pixels, committed[-1])
    assert [item.description for item in short.history.undo_items()] == ["Bevel"]
    assert short.history.undo(short) and short.selection is selection
    np.testing.assert_array_equal(short.active_layer.pixels, before)
    assert short.history.redo(short) and short.selection is selection
    np.testing.assert_array_equal(short.active_layer.pixels, committed[-1])


def test_bevel_multi_image_batch_macro_and_script_keep_requested_ramp(window, tmp_path):
    from daubed import macro_store
    from daubed.ops.macro import Macro, MacroStep, replay
    from daubed.scripting import ScriptContext, execute

    short = _bevel_indexed(6)
    long = _bevel_indexed(12)
    palettes = (short.palette, long.palette)
    window._adopt_document(short, None)
    window._adopt_document(long, None, append=True)
    values = {"highlight_index": 9, "angle": 0, "depth": 100}
    window._apply_operation_to(list(window._docset), "bevel", values)
    assert (short.active_layer.pixels[4, -1], long.active_layer.pixels[4, -1]) == (5, 9)
    for doc, palette in zip((short, long), palettes, strict=True):
        assert doc.palette is palette and len(doc.history.undo_items()) == 1
        assert doc.history.undo(doc)
    macro_store.save(Macro("ramp", "Ramp", (MacroStep("bevel", values),)), tmp_path)
    (macro,), errors = macro_store.load_all(tmp_path)
    assert not errors and macro.steps[0].values["highlight_index"] == 9
    assert replay(macro, long).completed
    expected = long.active_layer.pixels.copy()
    assert long.history.undo(long)
    context = ScriptContext([long], long)
    execute('assert daub.run_operation("bevel", highlight_index=9, angle=0, depth=100)',
            {"daub": context}, context, filename="<test>", title="Ramp", entry_label="Ramp")
    np.testing.assert_array_equal(long.active_layer.pixels, expected)


def _threshold_indexed(tones):
    entries = np.full((len(tones), 4), 255, dtype=np.uint8)
    entries[:, :3] = np.asarray(tones)[:, None]
    return Document(
        size=Size(2, 1), kind=PixelKind.INDEX8, palette=Palette(entries),
        layers=[Layer(pixels=np.array([[1, 3]], dtype=np.uint8), name="Layer")],
    )


@pytest.mark.parametrize("indexed", [False, True], ids=["truecolour", "indexed"])
def test_threshold_uses_both_drawing_swatch_snapshots(window, indexed):
    operation = window._operation("threshold")
    if indexed:
        document = _threshold_indexed([220, 80, 20, 180, 170])
        window._adopt_document(document, None)
        choose = (window.palette_panel.strip.set_selected, window.palette_panel.strip.set_secondary)
        starting = 2, 4
        latest = 1, 3
        names = "low_index", "high_index"
        outputs = starting
    else:
        document = _rgba_document()
        window._adopt_document(document, None)
        choose = window.colours_panel.set_primary, window.colours_panel.set_secondary
        starting = (11, 71, 23, 80), (179, 93, 207, 150)
        latest = (10, 20, 30, 255), (40, 50, 60, 255)
        names = "low_colour", "high_colour"
        outputs = (11, 71, 23, 255), (179, 93, 207, 255)
    for setter, value in zip(choose, starting, strict=True):
        setter(value)
    pushed = []
    dialog = window.operation_dialog(operation, document, window, preview=pushed.append)
    for setter, value in zip(choose, latest, strict=True):
        setter(value)
    pushed.clear()
    dialog.use_drawing_button.click()
    assert tuple(dialog.values()[name] for name in names) == outputs
    assert len(pushed) == 1 and pushed[0] is not None
    assert not document.history.undo_items()
    if indexed:
        shorter = _threshold_indexed([40, 90, 230, 175])
        choose[1](4)  # valid in the live palette, invalid in this stand-in
        stand_in = window.operation_dialog(operation, shorter, window, preview=None)
        assert not stand_in.use_drawing_button.isEnabled()


@pytest.mark.parametrize("low_index", [-1, 4], ids=["auto", "explicit-missing-on-short"])
def test_threshold_selected_images_resolve_their_own_outputs(
    window, tmp_path, monkeypatch, selection_run_prompt, low_index,
):
    from daubed.ui.threshold_dialog import ThresholdDialog

    rgba = Document(
        size=Size(2, 1), kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.array([[[42, 42, 42, 64], [200, 200, 200, 255]]],
                                       dtype=np.uint8), name="Layer")],
    )
    long = _threshold_indexed([220, 80, 20, 180, 170])
    short = _threshold_indexed([40, 90, 230, 175])
    for index, (doc, name) in enumerate(((rgba, "rgba"), (long, "long"), (short, "short"))):
        window._adopt_document(doc, tmp_path / f"{name}.png", append=bool(index))
    entries = list(window._docset)
    window.activate_document(window._docset.index_of(entries[1]))
    window._on_strip_select_requested([entry.uid for entry in entries], "range")
    selection_run_prompt.answer = "all"
    palette_long, palette_short = long.palette, short.palette
    saved_redo = ()
    if low_index != -1:
        assert window._operation("threshold").apply(short, {"cutoff": 0})
        short.history.mark_clean()
        assert short.history.undo(short)
        saved_redo = short.history.redo_items()

    def accept(dialog):
        dialog._apply_preset({"low_colour": (5, 7, 9, 255), "low_index": low_index})
        assert dialog._document is long
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(ThresholdDialog, "exec_", accept)
    window._operation_actions["threshold"].trigger()
    np.testing.assert_array_equal(rgba.active_layer.pixels, [[[5, 7, 9, 64], [255] * 4]])
    np.testing.assert_array_equal(long.active_layer.pixels, [[2 if low_index == -1 else 4, 0]])
    np.testing.assert_array_equal(
        short.active_layer.pixels, [[0, 2] if low_index == -1 else [1, 3]]
    )
    assert long.palette is palette_long and short.palette is palette_short
    assert len(rgba.history.undo_items()) == len(long.history.undo_items()) == 1
    assert len(short.history.undo_items()) == (1 if low_index == -1 else 0)
    assert window._operation("threshold").option("low_index") == low_index
    assert window._operation("threshold").option("high_index") == -1
    if low_index != -1:
        assert any("short.png" in line and "index 4" in line.lower()
                   for line in window.last_macro_summary)
        assert short.history.redo_items() == saved_redo and saved_redo
        assert short.history.redo(short) is saved_redo[0] and short.history.is_clean


def test_threshold_macro_refuses_a_missing_explicit_endpoint_without_writing():
    from daubed.ops.macro import Macro, MacroStep, replay

    document = _threshold_indexed([40, 90, 230, 175])
    palette = document.palette
    assert OPERATIONS["threshold"]().apply(document, {"cutoff": 0})
    document.history.mark_clean()
    assert document.history.undo(document)
    saved_redo = document.history.redo_items()
    macro = Macro("threshold", "Threshold", (MacroStep("threshold", {"high_index": 4}),))
    outcome = replay(macro, document)
    assert not outcome.completed
    assert "at or above" in outcome.reason.lower() and "index 4" in outcome.reason.lower()
    assert document.palette is palette and not document.history.undo_items()
    np.testing.assert_array_equal(document.active_layer.pixels, [[1, 3]])
    assert document.history.redo_items() == saved_redo and saved_redo
    assert document.history.redo(document) is saved_redo[0] and document.history.is_clean


def test_the_preview_is_cleared_when_a_generated_dialog_is_rejected(window):
    """The generated path gained the same `finally` the custom one had, and
    the two are now one branch. Without it a rejected Curves dialog would
    leave its preview painted over a document it never edited."""
    import daubed.ui.operation_dialog as operation_dialog

    window._document = _rgba_document()
    window.canvas.set_preview(object())
    original = operation_dialog.OperationDialog.exec_
    operation_dialog.OperationDialog.exec_ = lambda self: QDialog.Rejected
    try:
        window.run_operation("curves")
    finally:
        operation_dialog.OperationDialog.exec_ = original
    assert window.canvas.preview is None


def test_the_preview_is_cleared_when_a_generated_dialog_raises(window):
    import daubed.ui.operation_dialog as operation_dialog

    window._document = _rgba_document()
    window.canvas.set_preview(object())
    original = operation_dialog.OperationDialog.exec_

    def boom(self):
        raise RuntimeError("boom inside exec_")

    operation_dialog.OperationDialog.exec_ = boom
    try:
        with pytest.raises(RuntimeError):
            window.run_operation("curves")
    finally:
        operation_dialog.OperationDialog.exec_ = original
    assert window.canvas.preview is None


# ----------------------------------------------------------------------
# run_operation: long-running operations report, and can be cancelled
# ----------------------------------------------------------------------


class _Counter:
    def __init__(self):
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1


@pytest.fixture
def row_fill(window, monkeypatch):
    """A window holding `RowFillOperation` under its own name, with an RGBA
    document six rows tall and `_after_history_change` counted."""
    operation = RowFillOperation()
    window._operations[operation.name] = operation
    window._document = _rgba_document_rows(6)
    counter = _Counter()
    monkeypatch.setattr(window, "_after_history_change", counter)
    return operation, counter


def _rgba_document_rows(rows: int) -> Document:
    pixels = np.zeros((rows, 4, 4), dtype=np.uint8)
    pixels[:, :, :3] = 100
    pixels[:, :, 3] = 255
    return Document(
        size=Size(4, rows),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="L0")],
    )


def test_a_long_running_operation_reports_through_a_progress_dialog(
    window, row_fill, progress_dialog
):
    operation, counter = row_fill
    window.run_operation(operation.name)

    doc = window._document
    assert (doc.layers[0].pixels == RowFillOperation.VALUE).all()
    assert len(doc.history.undo_items()) == 1
    assert counter.calls == 1
    assert progress_dialog.opened == [(window, operation.title)]
    assert progress_dialog.progress.calls[-1] == (6, 6, "")


def test_a_cancelled_long_running_operation_changes_nothing(
    window, row_fill, progress_dialog
):
    """Cancelled on the third of six rows, so a partial fill exists in the
    operation's working copy when `Cancelled` is raised. The window must
    swallow it as "nothing changed": no pixel, no history item, and no
    `_after_history_change`, which is the path an `apply` returning False
    takes."""
    operation, counter = row_fill
    progress_dialog.progress = CancelAfter(3)
    before = window._document.layers[0].pixels.copy()

    window.run_operation(operation.name)

    doc = window._document
    assert len(progress_dialog.progress.calls) == 3
    assert np.array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()
    assert counter.calls == 0


def test_an_ordinary_operation_opens_no_progress_dialog(window, progress_dialog):
    window._document = _rgba_document()
    window.run_operation("invert")
    assert len(window._document.history.undo_items()) == 1
    assert progress_dialog.opened == []


class _ReentrantRowFill(RowFillOperation):
    """Asks the window to run Invert from inside its own loop, the way an
    event delivered while the progress dialog pumps the queue could."""

    def __init__(self, window) -> None:
        super().__init__()
        self.window = window

    def apply(self, document, values, progress) -> bool:
        self.window.run_operation("invert")
        return super().apply(document, values, progress)


def test_an_operation_cannot_start_while_another_is_running(window):
    operation = _ReentrantRowFill(window)
    window._operations[operation.name] = operation
    window._document = _rgba_document_rows(6)

    window.run_operation(operation.name)

    items = window._document.history.undo_items()
    assert len(items) == 1
    assert (window._document.layers[0].pixels == RowFillOperation.VALUE).all()


def test_the_running_guard_is_released_after_a_cancel(window, row_fill, progress_dialog):
    operation, _ = row_fill
    progress_dialog.progress = CancelAfter(1)
    window.run_operation(operation.name)
    progress_dialog.progress = RecordingProgress()
    window.run_operation(operation.name)
    assert len(window._document.history.undo_items()) == 1


def test_the_running_guard_is_released_after_an_error(window):
    class _Broken(RowFillOperation):
        def apply(self, document, values, progress):
            raise RuntimeError("boom inside apply")

    window._operations[_Broken.name] = _Broken()
    window._document = _rgba_document()
    with pytest.raises(RuntimeError, match="boom"):
        window.run_operation(_Broken.name)
    window.run_operation("invert")
    assert len(window._document.history.undo_items()) == 1


def test_the_generated_gradient_dialog_is_handed_the_windows_pick(window, monkeypatch):
    """Generated dialogs hand the sampler on to their stops editor."""
    from daubed.ui import modal_pick
    from daubed.ui.gradient_stops_field import OptionGradientField

    monkeypatch.setattr(modal_pick, "picking_supported", lambda: True)
    opened: list = []

    def _reject(self):
        opened.append(self)
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", _reject)
    window._document = _rgba_document()
    window.run_operation("gradient_map")
    (dialog,) = opened
    field = dialog.findChildren(OptionGradientField)[0]
    assert field._pick_grab._pick == window._pick_document_colour
    assert field.picking is False


def test_colour_to_alpha_sits_in_alpha_and_greys_on_indexed_with_its_reason(window):
    action = window._operation_actions["colour_to_alpha"]
    assert action in _submenus(_adjustments_menu(window))["Alpha"].actions()
    window._document = _indexed_document(transparent_index=3)
    window._update_document_actions()
    assert action.isEnabled() is False
    assert "indexed image cannot hold" in action.statusTip()
    window._document = _rgba_document()
    window._update_document_actions()
    assert action.isEnabled() is True
