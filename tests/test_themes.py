"""The theme registry: invariants over every entry, not the look of any one
of them: appearance is unverifiable from a headless test run.
"""

import dataclasses
import json
from pathlib import Path

import pytest
from PIL import Image, ImageColor
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QPushButton, QTabBar, QTabWidget, QWidget

from daubed import theme_store
from daubed.ui import themes
from daubed.ui.theme import apply_theme

#: The exact sentinel `tests/test_canvas_widget.py` relies on appearing in no
#: fixture and no chrome, to tell a moved piece's pixels from the canvas
#: around it. Pinning the premise here, rather than assuming it, is what
#: makes that sentinel test honestly true.
MAGENTA_SENTINEL = (255, 0, 255)

#: Every role `_dark_palette` and `_light_palette` set explicitly, for the
#: "all-group" pass. An explicit list rather than introspecting `QPalette`
#: with `dir()`: `QPalette` also exposes its `ColorGroup` members (`Active`,
#: `Disabled`, ...) as plain ints alongside the roles, so a generic scan
#: cannot tell a group from a role without already knowing which is which.
PALETTE_ROLES = (
    QPalette.Window,
    QPalette.WindowText,
    QPalette.Base,
    QPalette.AlternateBase,
    QPalette.ToolTipBase,
    QPalette.ToolTipText,
    QPalette.Text,
    QPalette.Button,
    QPalette.ButtonText,
    QPalette.BrightText,
    QPalette.Link,
    QPalette.LinkVisited,
    QPalette.Highlight,
    QPalette.HighlightedText,
    QPalette.Light,
    QPalette.Midlight,
    QPalette.Mid,
    QPalette.Dark,
    QPalette.Shadow,
)

#: The subset `_dark_palette` overrides for `QPalette.Disabled`: the roles
#: a disabled control's own readability depends on.
DARK_DISABLED_ROLES = (
    QPalette.Text,
    QPalette.WindowText,
    QPalette.ButtonText,
    QPalette.HighlightedText,
    QPalette.Highlight,
    QPalette.Base,
    QPalette.Button,
    QPalette.Link,
    QPalette.LinkVisited,
)


def test_system_is_first_and_is_the_default():
    assert themes.THEMES[0] is themes.SYSTEM
    assert themes.DEFAULT is themes.SYSTEM


def test_system_sets_no_palette():
    """System's whole contract: `None` means "the desktop's own", never a
    QPalette this module built."""
    assert themes.SYSTEM.palette is None


def test_by_name_falls_back_to_the_default_rather_than_raising():
    """A hand-edited or future-version config naming an unknown theme must
    not stop the window building."""
    assert themes.by_name("nonsense") is themes.DEFAULT
    assert themes.by_name("dark") is themes.DARK


def test_names_matches_the_registry_order():
    assert themes.NAMES == tuple(theme.name for theme in themes.THEMES)
    assert themes.BY_NAME == {theme.name: theme for theme in themes.THEMES}


def _user_theme(stem, label):
    return themes.Theme(
        f"{themes.USER_PREFIX}{stem}", label, themes.DARK_CANVAS, themes.DARK.palette
    )


def test_imported_themes_list_after_the_built_ins_sorted_case_folded():
    zebra, apple = _user_theme("z", "zebra"), _user_theme("a", "Apple")
    themes.set_user_themes([zebra, apple])
    assert themes.all_themes() == (*themes.THEMES, apple, zebra)
    assert themes.NAMES == tuple(theme.name for theme in themes.THEMES)
    assert themes.is_known(apple.name) and themes.is_known("dark")
    assert themes.by_name(zebra.name) is zebra


def test_an_imported_theme_replaced_or_gone_stops_being_known():
    first = _user_theme("a", "A")
    themes.set_user_themes([first])
    themes.set_user_themes([])
    assert not themes.is_known(first.name)
    assert themes.by_name(first.name) is themes.DEFAULT


@pytest.mark.parametrize("theme", themes.THEMES)
def test_no_canvas_colour_is_the_magenta_sentinel(theme):
    canvas = theme.canvas
    for field in ("backdrop", "checker_light", "checker_dark", "pixel_grid",
                  "extent_outline", "selection_wash"):
        colour = getattr(canvas, field)
        assert colour.getRgb()[:3] != MAGENTA_SENTINEL, field


@pytest.mark.parametrize("theme", themes.THEMES[1:], ids=lambda theme: theme.name)
def test_no_set_palette_role_is_the_magenta_sentinel(theme, qapp):
    palette = theme.palette()
    for group in (QPalette.Active, QPalette.Inactive, QPalette.Disabled):
        for role in PALETTE_ROLES:
            colour = palette.color(group, role)
            assert colour.getRgb()[:3] != MAGENTA_SENTINEL, (group, role)


@pytest.mark.parametrize("theme", themes.THEMES)
def test_checker_contrast_stays_inside_the_readable_band(theme):
    """The bound `test_canvas_widget.py` already pins for the Light checker,
    ported to every theme: too high reads as content, too low is invisible."""
    light = theme.canvas.checker_light.lightness()
    dark = theme.canvas.checker_dark.lightness()
    assert 0 < light - dark <= 32


def test_every_dark_disabled_role_differs_from_its_active_counterpart(qapp):
    """The classic invisible-control bug: a Disabled entry that was never set
    silently falls back to Active, and a disabled control becomes
    indistinguishable from an enabled one."""
    palette = themes.DARK.palette()
    for role in DARK_DISABLED_ROLES:
        active = palette.color(QPalette.Active, role)
        disabled = palette.color(QPalette.Disabled, role)
        assert active != disabled, role


def test_light_palette_overrides_fusions_sentinel_link_visited(qapp):
    """Fusion's own `standardPalette()` carries `LinkVisited = #ff00ff`,
    exactly the sentinel this module exists to keep out of the chrome."""
    colour = themes.LIGHT.palette().color(QPalette.LinkVisited)
    assert colour.getRgb()[:3] != MAGENTA_SENTINEL


#: The presets built from authored colours, as opposed to Light's and Dark's
#: hand-written palettes.
BUILT_THEMES = (
    themes.SILVER,
    themes.ASH,
    themes.GRAPHITE,
    themes.DIM,
    themes.CHARCOAL,
    themes.FROST,
    themes.MIST,
    themes.HAZE,
    themes.SLATE,
    themes.STEEL,
    themes.HIGH_CONTRAST_DARK,
    themes.HIGH_CONTRAST_LIGHT,
    themes.SOLARIZED_LIGHT,
    themes.SOLARIZED_DARK,
    themes.DAUBED,
)

#: The hue families' themes the generator makes, Dark blue included: every
#: member of a hue row that is not one of the four blue literals above.
GENERATED_THEMES = tuple(
    theme
    for family in themes.FAMILIES[1:-1]
    for theme, _ in family.members
    if theme not in (themes.FROST, themes.MIST, themes.SLATE, themes.STEEL)
)
BUILT_THEMES += GENERATED_THEMES

#: Every row of the picker, written out: a table read from `FAMILIES` and
#: compared with `FAMILIES` would prove only that the registry equals itself.
EXPECTED_ROWS = {
    "neutral": ("light", "silver", "ash", "graphite", "dim", "dark", "charcoal"),
    "blue": ("frost", "mist", "slate", "steel", "dark_blue"),
    **{
        hue: tuple(f"{step}_{hue}" for step in ("pale", "light", "mid", "dim", "dark"))
        for hue in ("green", "teal", "orange", "rose", "violet")
    },
    "special": (
        "system",
        "haze",
        "high_contrast_dark",
        "high_contrast_light",
        "solarized_light",
        "solarized_dark",
        "daubed",
    ),
}

#: Every ladder theme's 13 authored colours, from an independent
#: implementation of the same OKLCH maths, not this module's output. A
#: one-step mismatch is a defect in the generator, never a reason to edit this.
GOLDEN_KEYS = (
    "window",
    "window_text",
    "base",
    "alternate_base",
    "text",
    "button",
    "button_text",
    "highlight",
    "highlighted_text",
    "tooltip_base",
    "tooltip_text",
    "link",
    "link_visited",
)
GENERATED_COLOURS = {
    "pale_blue": (
        "#edf1f6", "#101418", "#fafcfe", "#e9eef4", "#101418", "#e4eaf1",
        "#101418", "#3a72b0", "#ffffff", "#f6f8fb", "#101418", "#0b4ea2", "#6a2a90",
    ),
    "light_blue": (
        "#cfd7e1", "#0e1218", "#e7ecf2", "#dbe2ea", "#0e1218", "#d6dde6",
        "#0e1218", "#3567a0", "#ffffff", "#eef2f7", "#0e1218", "#0b4ea2", "#6a2a90",
    ),
    "mid_blue": (
        "#a4aebb", "#080b10", "#bac3ce", "#afb9c5", "#080b10", "#acb6c2",
        "#080b10", "#345f8f", "#ffffff", "#cdd4dd", "#080b10", "#0b3d91", "#5a1f80",
    ),
    "dim_blue": (
        "#4f5864", "#f2f4f7", "#424a55", "#48505b", "#f2f4f7", "#47505b",
        "#f2f4f7", "#4f7fae", "#ffffff", "#363d46", "#f2f4f7", "#a8c8f0", "#d0b8f0",
    ),
    "dark_blue": (
        "#2d3641", "#f2f4f7", "#242c36", "#2a323c", "#f2f4f7", "#2d3640",
        "#f2f4f7", "#2588da", "#ffffff", "#252c34", "#f2f4f7", "#a8c8f0", "#d0b8f0",
    ),
    "pale_green": (
        "#edf2ed", "#111511", "#fafcfa", "#eaefea", "#111511", "#e5ebe5",
        "#111511", "#408144", "#ffffff", "#f6f9f6", "#111511", "#0b4ea2", "#6a2a90",
    ),
    "light_green": (
        "#d0d9d0", "#0e130e", "#e8ede8", "#dce4dc", "#0e130e", "#d7dfd7",
        "#0e130e", "#39753d", "#ffffff", "#eef3ee", "#0e130e", "#0b4ea2", "#6a2a90",
    ),
    "mid_green": (
        "#a5b1a5", "#080c08", "#bbc5bb", "#b0bcb0", "#080c08", "#adb9ad",
        "#080c08", "#396a3b", "#ffffff", "#ced6ce", "#080c08", "#0b3d91", "#5a1f80",
    ),
    "dim_green": (
        "#505b50", "#f2f5f2", "#424d42", "#485348", "#f2f5f2", "#485248",
        "#f2f5f2", "#588959", "#ffffff", "#373f37", "#f2f5f2", "#a8c8f0", "#d0b8f0",
    ),
    "dark_green": (
        "#2e382e", "#f2f5f2", "#252e25", "#2b342b", "#f2f5f2", "#2e382e",
        "#f2f5f2", "#3d9a44", "#ffffff", "#262e26", "#f2f5f2", "#a8c8f0", "#d0b8f0",
    ),
    "pale_teal": (
        "#ebf2f2", "#0e1515", "#f9fdfc", "#e7f0ef", "#0e1515", "#e1ecec",
        "#0e1515", "#008080", "#ffffff", "#f5f9f9", "#0e1515", "#0b4ea2", "#6a2a90",
    ),
    "light_teal": (
        "#cbdad9", "#0a1414", "#e5eeed", "#d8e4e4", "#0a1414", "#d2dfdf",
        "#0a1414", "#007474", "#ffffff", "#ecf3f3", "#0a1414", "#0b4ea2", "#6a2a90",
    ),
    "mid_teal": (
        "#9eb2b1", "#060c0c", "#b5c6c6", "#aabcbc", "#060c0c", "#a7b9b9",
        "#060c0c", "#006b6b", "#ffffff", "#c9d6d6", "#060c0c", "#0b3d91", "#5a1f80",
    ),
    "dim_teal": (
        "#495b5b", "#f1f5f5", "#3c4d4d", "#425353", "#f1f5f5", "#425353",
        "#f1f5f5", "#258b8b", "#ffffff", "#313f3f", "#f1f5f5", "#a8c8f0", "#d0b8f0",
    ),
    "dark_teal": (
        "#273939", "#f1f5f5", "#1f2f2f", "#253535", "#f1f5f5", "#283938",
        "#f1f5f5", "#009797", "#ffffff", "#212e2e", "#f1f5f5", "#a8c8f0", "#d0b8f0",
    ),
    "pale_orange": (
        "#f6efed", "#181210", "#fefbfa", "#f4ebe9", "#181210", "#f1e7e4",
        "#181210", "#a7553e", "#ffffff", "#fbf7f6", "#181210", "#0b4ea2", "#6a2a90",
    ),
    "light_orange": (
        "#e1d3cf", "#17100d", "#f2e9e7", "#eadedb", "#17100d", "#e6d9d6",
        "#17100d", "#984c38", "#ffffff", "#f7f0ee", "#17100d", "#0b4ea2", "#6a2a90",
    ),
    "mid_orange": (
        "#baa9a4", "#0f0908", "#cdbeba", "#c4b4af", "#0f0908", "#c1b1ac",
        "#0f0908", "#884837", "#ffffff", "#ddd0cd", "#0f0908", "#0b3d91", "#5a1f80",
    ),
    "dim_orange": (
        "#63534e", "#f7f3f2", "#544641", "#5a4c47", "#f7f3f2", "#5a4b47",
        "#f7f3f2", "#a96755", "#ffffff", "#453936", "#f7f3f2", "#a8c8f0", "#d0b8f0",
    ),
    "dark_orange": (
        "#40312d", "#f7f3f2", "#352824", "#3b2e2a", "#f7f3f2", "#3f312d",
        "#f7f3f2", "#ce5c3d", "#ffffff", "#332825", "#f7f3f2", "#a8c8f0", "#d0b8f0",
    ),
    "pale_rose": (
        "#f6eeef", "#181212", "#fefbfb", "#f4ebec", "#181212", "#f1e6e7",
        "#181212", "#a75060", "#ffffff", "#fbf7f7", "#181212", "#0b4ea2", "#6a2a90",
    ),
    "light_rose": (
        "#e1d2d4", "#170f10", "#f2e9ea", "#eadedf", "#170f10", "#e6d9da",
        "#170f10", "#974957", "#ffffff", "#f7eff0", "#170f10", "#0b4ea2", "#6a2a90",
    ),
    "mid_rose": (
        "#baa8aa", "#0f090a", "#cebdbf", "#c4b3b5", "#0f090a", "#c1b0b2",
        "#0f090a", "#884551", "#ffffff", "#ddd0d1", "#0f090a", "#0b3d91", "#5a1f80",
    ),
    "dim_rose": (
        "#635254", "#f7f3f3", "#544547", "#5a4b4d", "#f7f3f3", "#5a4a4c",
        "#f7f3f3", "#a9646f", "#ffffff", "#45393a", "#f7f3f3", "#a8c8f0", "#d0b8f0",
    ),
    "dark_rose": (
        "#403032", "#f7f3f3", "#352729", "#3b2d2f", "#f7f3f3", "#3f3132",
        "#f7f3f3", "#cd566f", "#ffffff", "#332829", "#f7f3f3", "#a8c8f0", "#d0b8f0",
    ),
    "pale_violet": (
        "#f1eff5", "#141318", "#fcfbfe", "#eeecf3", "#141318", "#eae8f0",
        "#141318", "#7a5fa8", "#ffffff", "#f8f7fb", "#141318", "#0b4ea2", "#6a2a90",
    ),
    "light_violet": (
        "#d8d4e0", "#131017", "#eceaf1", "#e2dfe9", "#131017", "#dddae5",
        "#131017", "#6f5698", "#ffffff", "#f2f0f6", "#131017", "#0b4ea2", "#6a2a90",
    ),
    "mid_violet": (
        "#afaab9", "#0c0a0f", "#c4c0cc", "#bab5c3", "#0c0a0f", "#b7b2c0",
        "#0c0a0f", "#655089", "#ffffff", "#d4d1dc", "#0c0a0f", "#0b3d91", "#5a1f80",
    ),
    "dim_violet": (
        "#595562", "#f4f3f7", "#4b4753", "#514d59", "#f4f3f7", "#514d59",
        "#f4f3f7", "#836fa8", "#ffffff", "#3e3a45", "#f4f3f7", "#a8c8f0", "#d0b8f0",
    ),
    "dark_violet": (
        "#37333f", "#f4f3f7", "#2d2935", "#332f3b", "#f4f3f7", "#37333f",
        "#f4f3f7", "#926bd1", "#ffffff", "#2c2933", "#f4f3f7", "#a8c8f0", "#d0b8f0",
    ),
}


def _authored(theme) -> dict[str, str]:
    return themes.colours_of(theme.palette())


def test_the_picker_rows_are_the_decided_ones():
    assert {
        family.key: tuple(theme.name for theme, _ in family.members) for family in themes.FAMILIES
    } == EXPECTED_ROWS
    assert [family.key for family in themes.FAMILIES] == list(EXPECTED_ROWS)


def test_every_built_in_is_in_exactly_one_row():
    placed = [theme.name for family in themes.FAMILIES for theme, _ in family.members]
    assert sorted(placed) == sorted(themes.NAMES)
    assert len(placed) == len(set(placed)) == 44


@pytest.mark.parametrize("name", GENERATED_COLOURS)
def test_a_ladder_theme_has_its_golden_colours(qapp, name):
    """The four blue literals are checked too: they are the golden source's
    own templates, so a mismatch there means the table, not the generator."""
    by_ladder = {
        "pale_blue": themes.FROST,
        "light_blue": themes.MIST,
        "mid_blue": themes.SLATE,
        "dim_blue": themes.STEEL,
    }
    theme = by_ladder.get(name) or themes.BY_NAME[name]
    assert _authored(theme) == dict(zip(GOLDEN_KEYS, GENERATED_COLOURS[name]))


def test_a_generated_theme_takes_its_steps_canvas():
    canvases = {
        "pale": themes.LIGHT_CANVAS,
        "light": themes.LIGHT_CANVAS,
        "mid": themes.ASH_CANVAS,
        "dim": themes.GRAPHITE_CANVAS,
        "dark": themes.DARK_CANVAS,
    }
    for theme in GENERATED_THEMES:
        assert theme.canvas == canvases[theme.name.split("_")[0]], theme.name


def test_the_blue_family_is_labelled_by_step_under_its_old_names():
    assert [(theme.name, theme.label) for theme, _ in themes.FAMILIES[1].members] == [
        ("frost", "Pale blue"),
        ("mist", "Light blue"),
        ("slate", "Mid blue"),
        ("steel", "Dim blue"),
        ("dark_blue", "Dark blue"),
    ]


def test_the_dark_surfaces_are_the_dark_themes(qapp):
    palette = themes.DARK.palette()
    roles = dict(themes._AUTHORED_ROLES)
    assert themes._DARK_SURFACES == {
        key: palette.color(roles[key]).name() for key in themes._DARK_SURFACES
    }


def test_the_app_icon_wears_the_themes_colours():
    """Shading is fine, but each theme anchor must occupy a visible area."""
    path = Path(__file__).resolve().parent.parent / "daubed" / "app_icon.png"
    with Image.open(path) as image:
        area = image.width * image.height
        pixels = {colour: count for count, colour in image.getcolors(area)}

    for role in ("window", "highlight", "window_text"):
        colour = themes._DAUBED_COLOURS[role]
        rgba = ImageColor.getcolor(colour, "RGBA")
        assert pixels.get(rgba, 0) * 100 >= area, f"too little opaque {role} ({colour})"


#: What `palette_from_colours` dims for `QPalette.Disabled`.
BUILT_DISABLED_ROLES = (
    QPalette.WindowText,
    QPalette.Text,
    QPalette.ButtonText,
    QPalette.Highlight,
    QPalette.HighlightedText,
)

HIGH_CONTRAST = (themes.HIGH_CONTRAST_DARK, themes.HIGH_CONTRAST_LIGHT)

TEXT_FLOOR = 4.5
HIGH_CONTRAST_TEXT_FLOOR = 7.0
SELECTION_FLOOR = 3.0

ALL_GROUPS = (QPalette.Active, QPalette.Inactive, QPalette.Disabled)


def _text_floor(theme) -> float:
    return HIGH_CONTRAST_TEXT_FLOOR if theme in HIGH_CONTRAST else TEXT_FLOOR


def _wcag_contrast(c1, c2) -> float:
    """The standard WCAG 2 contrast ratio, from two `QColor`s: pure colour
    arithmetic, unlike this module's other tests it needs no rendered pixel
    and no `qapp`."""

    def relative_luminance(colour) -> float:
        def channel(v: int) -> float:
            c = v / 255
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        r, g, b, _ = colour.getRgb()
        return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)

    l1, l2 = relative_luminance(c1), relative_luminance(c2)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def test_dark_theme_link_and_body_text_clear_wcag_aa_against_base(qapp):
    """The eyes-on ask: is Dark's link colour
    legible against the page background it is read on? `QTextBrowser`'s
    background comes from `QPalette.Base`, not `Window`, so that is the
    right role to check against. WCAG AA for normal text is 4.5:1; measured
    here at 5.18:1 for `Link` and 11.56:1 for `Text`, so both clear it with
    room to spare. Verified red-then-green: `Link` set to `#3a3a3a` (close
    to `Base`'s `#2b2b2b`) fails this assertion at 1.24:1."""
    palette = themes.DARK.palette()
    base = palette.color(QPalette.Base)
    for role in (QPalette.Link, QPalette.Text):
        assert _wcag_contrast(palette.color(role), base) >= 4.5, role


@pytest.mark.parametrize("theme", BUILT_THEMES, ids=lambda theme: theme.name)
def test_every_built_palette_clears_its_text_floors(qapp, theme):
    """Read from the palette, not painted: the pairs a role names outright.
    Links are read on `Base` because that is where Help shows them."""
    palette = theme.palette()
    floor = _text_floor(theme)
    for text, behind in (
        (QPalette.WindowText, QPalette.Window),
        (QPalette.Text, QPalette.Base),
        (QPalette.ButtonText, QPalette.Window),
        (QPalette.Link, QPalette.Base),
        (QPalette.LinkVisited, QPalette.Base),
        (QPalette.ToolTipText, QPalette.ToolTipBase),
    ):
        ratio = _wcag_contrast(palette.color(text), palette.color(behind))
        assert ratio >= floor, (theme.name, text, ratio)
    selection = _wcag_contrast(
        palette.color(QPalette.HighlightedText), palette.color(QPalette.Highlight)
    )
    assert selection >= SELECTION_FLOOR


def _painted_tab_page(qapp) -> QColor:
    tabs = QTabWidget()
    tabs.addTab(QWidget(), "x")
    tabs.resize(200, 120)
    tabs.show()
    qapp.processEvents()
    colour = QColor(tabs.grab().toImage().pixel(100, 70))
    tabs.close()
    return colour


def _painted_tabs(qapp) -> list[QColor]:
    bar = QTabBar()
    bar.addTab("a" * 20)
    bar.addTab("b" * 24)
    bar.resize(400, 30)
    bar.show()
    qapp.processEvents()
    image = bar.grab().toImage()
    colours = [
        QColor(image.pixel(bar.tabRect(tab).left() + 5, bar.tabRect(tab).center().y()))
        for tab in range(2)
    ]
    bar.close()
    return colours


def _painted_button_lightest(qapp) -> QColor:
    button = QPushButton("")
    button.setFixedSize(160, 28)
    button.show()
    qapp.processEvents()
    image = button.grab().toImage()
    colours = [QColor(image.pixel(3, y)) for y in range(3, 25)]
    button.close()
    return max(colours, key=QColor.lightness)


@pytest.mark.parametrize("theme", BUILT_THEMES, ids=lambda theme: theme.name)
def test_text_clears_its_floor_on_what_fusion_actually_paints(qapp, theme):
    """Fusion draws a tab page and a button in shades of its own, derived from
    the palette, so the role pairs above pass on colours no pixel has. A
    dark `Button` is lightened: `#53575c` as Dim's measured 4.06:1 here."""
    apply_theme(qapp, theme.name)
    palette = qapp.palette()
    window_text = palette.color(QPalette.WindowText)
    for behind in (_painted_tab_page(qapp), *_painted_tabs(qapp)):
        ratio = _wcag_contrast(window_text, behind)
        assert ratio >= TEXT_FLOOR, (behind.name(), ratio)
    behind = _painted_button_lightest(qapp)
    ratio = _wcag_contrast(palette.color(QPalette.ButtonText), behind)
    assert ratio >= TEXT_FLOOR, (behind.name(), ratio)


@pytest.mark.parametrize("theme", BUILT_THEMES, ids=lambda theme: theme.name)
def test_a_built_palette_dims_its_disabled_text(qapp, theme):
    """The role left unset falls back to Active, and a disabled control then
    reads as an enabled one."""
    palette = theme.palette()
    for role in BUILT_DISABLED_ROLES:
        active = palette.color(QPalette.Active, role)
        assert palette.color(QPalette.Disabled, role).rgb() != active.rgb(), role


def test_a_built_palettes_bevels_follow_its_button(qapp):
    """Derived, so a new `button` cannot leave a stale bevel behind."""
    for theme in BUILT_THEMES:
        palette = theme.palette()
        button = palette.color(QPalette.Button)
        assert palette.color(QPalette.Dark).lightness() < button.lightness(), theme.name


def test_every_built_in_surround_is_neutral():
    """A tinted surround biases the colours being judged, and it matters most
    under a tinted theme."""
    for theme in themes.THEMES:
        for field in ("backdrop", "checker_light", "checker_dark"):
            red, green, blue, _ = getattr(theme.canvas, field).getRgb()
            assert red == green == blue, (theme.name, field)


def test_a_palette_is_the_same_whichever_theme_was_live_when_it_was_built(qapp):
    """`QPalette()` starts from the application palette, so a builder using it
    would carry the previous theme's leftovers into every role it left alone."""
    roles = (*PALETTE_ROLES, QPalette.PlaceholderText)

    def snapshot(theme):
        palette = theme.palette()
        return [palette.color(g, r).rgba() for g in ALL_GROUPS for r in roles]

    for theme in themes.THEMES[1:]:
        clean = snapshot(theme)
        apply_theme(qapp, themes.SOLARIZED_DARK.name)
        assert snapshot(theme) == clean, theme.name
        apply_theme(qapp, themes.SYSTEM.name)


def _built_snapshot(theme):
    palette = theme.palette()
    roles = (*PALETTE_ROLES, QPalette.PlaceholderText)
    return [palette.color(g, r).rgba() for g in ALL_GROUPS for r in roles]


@pytest.mark.parametrize("theme", BUILT_THEMES, ids=lambda theme: theme.name)
def test_a_built_preset_survives_an_export_and_import_exactly(qapp, theme, tmp_path):
    path = tmp_path / "theme.json"
    theme_store.write_export(
        path,
        theme.label,
        themes.colours_of(theme.palette()),
        themes.canvas_colours_of(theme.canvas),
    )
    back = themes.theme_from_file(theme_store.read(path))
    assert _built_snapshot(back) == _built_snapshot(theme)
    for field in dataclasses.fields(theme.canvas):
        name = field.name
        assert getattr(back.canvas, name).rgba() == getattr(theme.canvas, name).rgba(), name


@pytest.mark.parametrize(
    ("window", "expected"),
    (("#000000", themes.DARK), ("#ffffff", themes.LIGHT), ("#00e000", themes.LIGHT)),
)
def test_gaps_fill_from_whichever_of_light_and_dark_contrast_says(qapp, window, expected):
    """By contrast, not HSL lightness: `#00e000` has lightness 112, and Dark's
    pale text on it would be unreadable."""
    file = theme_store.ThemeFile("X", "x", None, {"window": window}, {})
    theme = themes.theme_from_file(file)
    assert themes.fallback_theme(window) is expected
    assert (
        theme.palette().color(QPalette.Text).rgb()
        == expected.palette().color(QPalette.Text).rgb()
    )
    assert theme.canvas.backdrop.rgb() == expected.canvas.backdrop.rgb()
    assert len(themes.filled_keys(file)) == (
        len(theme_store.COLOUR_KEYS) - 1 + len(theme_store.CANVAS_KEYS)
    )


def test_a_file_cannot_change_an_alpha(qapp):
    colours = {"window": "#000000"}
    canvas = {"pixel_grid": "#102030", "extent_outline": "#102030", "backdrop": "#102030"}
    theme = themes.theme_from_file(theme_store.ThemeFile("X", "x", None, colours, canvas))
    assert theme.canvas.pixel_grid.alpha() == themes.PIXEL_GRID_ALPHA
    assert theme.canvas.extent_outline.alpha() == themes.EXTENT_OUTLINE_ALPHA
    assert theme.canvas.backdrop.alpha() == 255
    assert theme.canvas.selection_wash.alpha() == themes.SELECTION_SHADE_ALPHA


def test_a_built_in_label_gets_the_imported_suffix_compared_case_folded():
    assert themes.display_name("DARK") == "DARK (imported)"
    assert themes.display_name("High Contrast Dark") == "High Contrast Dark (imported)"
    assert themes.display_name("Blue Fire") == "Blue Fire"
    assert themes.display_name("Dark (imported)") == "Dark (imported)"


def test_a_copy_of_a_dark_export_in_the_folder_is_not_a_second_dark(qapp, theme_dir):
    """The folder is documented, so this is reachable without any import."""
    theme_store.write_export(
        theme_dir.parent / "dark.json", "Dark", {"window": "#000000"}, {}
    )
    theme_dir.mkdir()
    (theme_dir.parent / "dark.json").rename(theme_dir / "dark.json")
    assert themes.load_user_themes() == []
    assert [theme.label for theme in themes.user_themes()] == ["Dark (imported)"]
    assert themes.user_themes()[0].name == "user:dark"


def _with_window_text(grey):
    colours = {key: "#ffffff" for key in theme_store.COLOUR_KEYS}
    for key in ("window", "base", "button", "highlight", "tooltip_base"):
        colours[key] = "#000000"
    colours["window_text"] = grey
    return themes.theme_from_file(theme_store.ThemeFile("X", "x", None, colours, {}))


def test_a_note_appears_under_three_to_one_and_not_over_it(qapp):
    assert 2.9 < _wcag_contrast(QColor("#575757"), QColor("#000000")) < 3.0
    assert 3.0 < _wcag_contrast(QColor("#5b5b5b"), QColor("#000000")) < 3.2
    notes = themes.low_contrast_notes(_with_window_text("#575757"))
    assert len(notes) == 1 and notes[0].startswith("Window text")
    assert themes.low_contrast_notes(_with_window_text("#5b5b5b")) == []


def test_a_reload_keeps_the_active_theme_when_its_file_has_gone(qapp):
    active = _user_theme("gone", "Gone")
    themes.set_user_themes([active, _user_theme("other", "Other")])
    apply_theme(qapp, active.name)
    assert themes.load_user_themes() == []
    assert themes.user_themes() == (active,)


def test_a_load_says_what_it_skipped_in_a_folder_file_capped(qapp, theme_dir):
    """A file edited in the folder has no import summary to report in."""
    theme_dir.mkdir()
    colours = {"window": "#000000", **{f"key{n}": "#000000" for n in range(50)}}
    data = {"format": theme_store.FORMAT, "version": 1, "name": "X", "colours": colours}
    (theme_dir / "x.json").write_text(json.dumps(data), encoding="utf-8")
    (theme_dir / "bad.json").write_text("{", encoding="utf-8")
    lines = themes.load_user_themes()
    assert len(lines) == themes.MAX_LOGGED_PROBLEMS + 1
    assert "bad.json not loaded" in lines[0]
    assert "'key0'" in lines[1]
