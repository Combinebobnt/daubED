"""The Tools dock.

The panel offers tools; the window owns them. So what is asserted here is that
the offer is honest - exactly the built tools are selectable, every other row
says what it is waiting for, and choosing one asks rather than acts.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QIcon, QPalette
from PyQt5.QtWidgets import QScrollArea

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.tools import TOOL_CLASSES
from daubed.ui import icon_art, icons, themes
from daubed.ui.settings import TOOL_ICON_SIZES
from daubed.ui.theme import apply_theme
from daubed.ui.tools_panel import (
    TOOL_ROWS,
    ToolsPanel,
    built_tools,
    builtin_tools,
    rows,
)

#: The tip the stub addon below declares on its class. Distinct wording, so an
#: assertion about it cannot pass on a shipped row's tip by accident.
TIP = "Draw the thing this addon draws."


@pytest.fixture
def panel(qapp):
    widget = ToolsPanel()
    yield widget
    widget.deleteLater()


@pytest.fixture
def addon_panel(qapp, register_addon_tool):
    """A panel built with one stub addon tool already in the registry.

    Built after the registration rather than before, which is the real order:
    addons load before the window, so the panel has never seen a registry
    without them.
    """
    register_addon_tool(status_tip=TIP)
    widget = ToolsPanel()
    yield widget
    widget.deleteLater()


def _document() -> Document:
    entries = np.array([[0, 0, 0, 0], [255, 0, 0, 255]], dtype=np.uint8)
    return Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((4, 4), np.uint8), name="Background")],
        palette=Palette(entries=entries, trns_length=2),
    )


def _document_with_no_transparent_index() -> Document:
    entries = np.array([[0, 0, 0, 255], [255, 0, 0, 255]], dtype=np.uint8)
    return Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((4, 4), np.uint8), name="Background")],
        palette=Palette(entries=entries, trns_length=2),
    )


def test_a_tool_availability_refusal_greys_the_row_with_its_own_reason(panel):
    """The Eraser is the first tool a document can refuse outright. Its row
    has to grey and carry the reason, not just the blanket "nothing open"
    disablement every other refused-for-no-document row shares."""
    from daubed.tools.eraser import NO_EMPTY_TO_ERASE_TO

    doc = _document_with_no_transparent_index()
    panel.set_document(doc)

    button = panel.buttons["eraser"]
    assert button.isEnabled() is False
    assert button.statusTip() == NO_EMPTY_TO_ERASE_TO
    # The tooltip keeps the tool's name in front of the reason: an icon-only
    # row that is greyed out would otherwise say why without saying what.
    assert button.toolTip() == f"Eraser. {NO_EMPTY_TO_ERASE_TO}"
    # Every other built tool is unaffected: the refusal is specific to the
    # Eraser's own `availability`, not a second "nothing open" sweep.
    assert panel.buttons["pencil"].isEnabled() is True


def test_recolouring_a_transparent_entry_in_un_greys_the_row_without_reopening(panel):
    """`ToolsPanel.set_document` is the single fan-out `_hand_out_document`
    already reaches after a palette edit (`_after_palette_change`), so
    calling it again with the same document, now carrying a transparent
    entry, is what a Recolour Entry edit looks like from here."""
    doc = _document_with_no_transparent_index()
    panel.set_document(doc)
    assert panel.buttons["eraser"].isEnabled() is False

    # A fresh `Palette`, same as `commands.set_palette` assigns in place: the
    # entries array is frozen, so a real edit always replaces the object
    # rather than mutating it. Index 0 becomes fully transparent.
    entries = doc.palette.entries.copy()
    entries[0, 3] = 0
    doc.palette = Palette(entries=entries, trns_length=doc.palette.trns_length)
    panel.set_document(doc)

    eraser_tip = next(tip for name, _icon, _label, tip in TOOL_ROWS if name == "eraser")
    button = panel.buttons["eraser"]
    assert button.isEnabled() is True
    assert button.statusTip() == eraser_tip
    assert button.toolTip() == f"Eraser. {eraser_tip}"


def test_an_un_refused_row_gets_its_key_suffix_back(panel):
    """The window hands the panel each row's key once per rebinding, so a tip
    `set_document` rewrites has to keep it: the Eraser used to come back from
    a refusal reading its base tip with no `(E)`."""
    from daubed.tools.eraser import NO_EMPTY_TO_ERASE_TO

    panel.set_key_suffix("eraser", "  (E)")
    panel.set_document(_document_with_no_transparent_index())
    # Refused, the key is disabled with the row, so the tip does not name it.
    assert panel.buttons["eraser"].toolTip() == f"Eraser. {NO_EMPTY_TO_ERASE_TO}"
    panel.set_document(_document())

    eraser_tip = next(tip for name, _icon, _label, tip in TOOL_ROWS if name == "eraser")
    assert panel.buttons["eraser"].toolTip() == f"Eraser. {eraser_tip}  (E)"
    assert panel.buttons["eraser"].statusTip() == eraser_tip


def test_every_row_names_an_icon_the_vocabulary_knows(panel):
    """`ICON_NAMES` is the whole icon vocabulary, and a name that is not in it
    raises rather than rendering blank, so this is what keeps the deferred
    icon set a set rather than a list of surprises.

    **Over the written rows on purpose, not over `rows()`.** A generated row
    names no icon at all, because the vocabulary is closed and a tool that
    arrived at runtime cannot be in one fixed at build time. Rebinding this to
    the whole list would hand `None` to a lookup that raises on an unknown
    name, so it would fail on the addon rather than on the defect it is here
    to catch.
    """
    for _name, icon_name, _label, _tip in TOOL_ROWS:
        assert icons.provider().icon(icon_name) is not None


def test_every_written_row_is_an_icon_only_button(panel):
    """The dock is the block the drawn set was asked for: twenty-four squares
    rather than twenty-four one-word labels. A row that kept its text would sit
    a different width from its neighbours and break the grid."""
    for name, icon_name, _label, _tip in TOOL_ROWS:
        button = panel.buttons[name]
        assert icon_name is not None
        assert button.toolButtonStyle() == Qt.ToolButtonIconOnly
        assert not button.icon().isNull(), name


def test_an_icon_only_row_names_its_tool_in_the_tooltip(panel):
    """With no label on the button face the tooltip is the only place the
    tool's name appears, so a user who cannot place a glyph has no way to
    look it up without this."""
    pencil_tip = next(tip for name, _i, _l, tip in TOOL_ROWS if name == "pencil")
    assert panel.buttons["pencil"].toolTip() == f"Pencil. {pencil_tip}"


def test_the_fill_wand_and_recolour_tips_say_what_shift_does(panel):
    """A press-time modifier has no control of its own, so the tool's tip is
    where it is found; the Fill's and Wand's Match and Recolour's Flood say
    it too."""
    from daubed.tools.fill import FILL_MATCH_TIP
    from daubed.tools.recolour import FLOOD_TIP
    from daubed.tools.select import MATCH_TIP

    expected = {
        "fill": "Hold Shift as you click to fill every matching pixel instead.",
        "wand": "Hold Shift as you click to select every match in the layer.",
        "recolour": "Hold Shift as you start a stroke to recolour every match it "
        "crosses, not only the clicked patch.",
    }
    for name, sentence in expected.items():
        assert panel.buttons[name].toolTip().endswith(sentence), name
        assert panel.buttons[name].statusTip().endswith(sentence), name
    for tip in (MATCH_TIP, FILL_MATCH_TIP):
        assert tip.endswith("Hold Shift as you click for Global on that click only.")
    assert FLOOD_TIP.endswith(
        "Hold Shift as you start a stroke for Global on that stroke only."
    )


def test_the_icon_size_is_applied_to_the_rows_that_have_icons(panel):
    from daubed.ui.settings import DEFAULT_TOOL_ICON_SIZE, TOOL_ICON_SIZES

    assert panel.icon_size() == DEFAULT_TOOL_ICON_SIZE
    for size in TOOL_ICON_SIZES:
        panel.set_icon_size(size)
        assert panel.icon_size() == size
        assert panel.buttons["pencil"].iconSize().width() == size


@pytest.mark.parametrize("size", TOOL_ICON_SIZES)
def test_an_iconed_button_is_square_at_every_icon_size(panel, qapp, size):
    """Laid out in a dock as wide as the real one (267px), where an Expanding
    button stretched to fill a third of it and read as a wide bar."""
    panel.resize(267, 400)
    panel.show()
    panel.set_icon_size(size)
    qapp.processEvents()
    for name, button in panel.buttons.items():
        assert button.width() == button.height(), (name, button.size())
        # Still big enough to hold the icon it was sized for.
        assert button.height() > size


def test_a_text_row_keeps_its_width_to_fit(addon_panel, qapp):
    """A text row is never squared: forcing one square would elide its label."""
    addon_panel.resize(267, 400)
    addon_panel.show()
    qapp.processEvents()
    button = addon_panel.buttons["demo_addon"]
    assert button.width() > button.height()
    assert button.width() >= button.sizeHint().width()
    # The wide text cell widens column 0; its squares still sit flush left
    # with the grid's, rather than centring in the wider column.
    pencil = addon_panel.buttons["pencil"]
    assert pencil.x() == button.x()
    assert addon_panel.buttons["brush"].x() - pencil.x() < 2 * pencil.width()


def test_reload_icons_repaints_a_row_after_the_palette_moves(panel, qapp):
    """The re-issue path the theme switch and the size change share. Compared
    on pixels: the QIcon object is replaced either way."""
    from daubed.ui.theme import apply_palette

    def pixels():
        image = panel.buttons["pencil"].icon().pixmap(24, 24).toImage()
        return bytes(image.bits().asstring(image.byteCount()))

    apply_palette(qapp, "light")
    panel.reload_icons()
    light = pixels()

    apply_palette(qapp, "dark")
    panel.reload_icons()
    assert pixels() != light


@pytest.mark.parametrize("checked", [False, True], ids=["off", "on"])
def test_installed_ellipse_tracks_button_face_with_unchanged_ink(panel, checked):
    panel.set_document(_document())
    button = panel.buttons["ellipse"]
    button.setChecked(checked)
    palette = button.palette()
    palette.setColor(QPalette.ButtonText, QColor("#777777"))
    palette.setColor(QPalette.Highlight, QColor("white"))
    keys = []
    for face in map(QColor, ("#999999", "#555555", "#999999")):
        palette.setColor(QPalette.Button, face)
        button.setPalette(palette)  # No explicit icon reload on a System palette change.
        assert button.isChecked() == checked
        state = QIcon.On if button.isChecked() else QIcon.Off
        icon = button.icon()
        image = icon.pixmap(24, 24, QIcon.Normal, state).toImage()
        # Opaque opposing edges of the ring, not its translucent interior.
        for x, y in ((4, 12), (19, 12), (12, 6), (12, 17)):
            edge = image.pixelColor(x, y)
            assert edge.alpha() == 255
            assert themes.contrast_ratio(edge, face) >= 3, (edge.name(), face.name())
        assert icon.pixmap(24, 24, QIcon.Disabled, state).toImage() != image
        keys.append(icon.cacheKey())
    assert keys[0] == keys[2] != keys[1]


@pytest.mark.parametrize("theme", ["light", "ash", "high_contrast_dark"])
def test_normal_stock_tool_buttons_keep_the_pilot_art(panel, theme):
    palette = themes.by_name(theme).palette()
    ink = palette.color(QPalette.Active, QPalette.ButtonText)
    for name in ("pencil", "fill", "wand", "gradient", "select"):
        button = panel.buttons[name]
        button.setPalette(palette)  # Installed before a document enables the button.
        for size in (16, 24):
            expected = icon_art.paint_icon(f"tool-{name}", size, ink).toImage()
            assert button.icon().pixmap(size, size).toImage() == expected, (name, size)


def test_checked_ellipse_contrasts_with_painted_fusion_face(panel):
    panel.set_document(_document())
    button = panel.buttons['ellipse']
    palette = button.palette()
    ink = QColor('#585858')
    face = QColor('#b0b0b0')
    palette.setColor(QPalette.ButtonText, ink)
    palette.setColor(QPalette.Button, face)
    button.setPalette(palette)
    button.setChecked(True)
    button.resize(button.sizeHint())
    icon = button.icon()
    # An icon-less button paints its label, and where a glyph lands depends on the font.
    button.setIcon(QIcon())
    button.setText("")
    blank = button.grab().toImage()
    backdrop = blank.pixelColor(blank.rect().center())
    assert (
        themes.contrast_ratio(ink, face) >= 3 > themes.contrast_ratio(ink, backdrop)
    ), backdrop.name()
    edge = icon.pixmap(24, 24, QIcon.Normal, QIcon.On).toImage().pixelColor(4, 12)
    assert themes.contrast_ratio(edge, backdrop) >= 3, (edge.name(), backdrop.name())


def test_checked_ink_tracks_window_activation(panel, qapp):
    panel.show()
    panel.set_document(_document())
    button = panel.buttons['ellipse']
    palette = button.palette()
    palette.setColor(QPalette.ButtonText, QColor('#555555'))
    palette.setColor(QPalette.Active, QPalette.Button, QColor('#202020'))
    palette.setColor(QPalette.Inactive, QPalette.Button, QColor('white'))
    button.setPalette(palette)
    button.setChecked(True)
    for window, expected in ((panel, 'white'), (None, '#555555'), (panel, 'white')):
        qapp.setActiveWindow(window)
        image = button.icon().pixmap(24, 24, QIcon.Normal, QIcon.On).toImage()
        assert image.pixelColor(4, 12).rgb() == QColor(expected).rgb()


def test_every_row_carries_a_status_tip(panel):
    """Including - especially - the disabled ones. A greyed control that
    cannot say why it is greyed is the defect this convention exists for."""
    assert all(button.statusTip() for button in panel.buttons.values())


def test_exactly_the_built_tools_are_selectable(panel):
    panel.set_document(_document())
    enabled = {name for name, b in panel.buttons.items() if b.isEnabled()}
    assert enabled == set(built_tools())


def test_the_unbuilt_rows_say_what_they_are_waiting_for(panel):
    """**There are no unbuilt rows left, and this says so rather than looping
    over nothing.** Every tool the panel lists now ships, so the loop below
    runs zero times and the test passes without checking anything; stated as
    an assertion, that fact is visible instead of being mistaken for live
    coverage. The loop stays as the guard for the next tool added ahead of its
    implementation."""
    panel.set_document(_document())
    assert set(panel.buttons) == set(built_tools()), "an unbuilt row is back"
    for name, button in panel.buttons.items():
        if name in built_tools():
            continue
        assert not button.isEnabled()
        assert button.statusTip() != ""


def test_choosing_a_tool_asks_rather_than_acts(panel, qapp):
    chosen = []
    panel.tool_chosen.connect(chosen.append)
    panel.set_document(_document())
    panel.buttons["pencil"].click()
    assert chosen == ["pencil"]


def test_showing_a_selection_the_panel_did_not_make_does_not_echo(panel):
    """The window sets the tool at startup, so the panel has to follow a
    choice it did not make, and echoing it back would run the selection
    twice."""
    chosen = []
    panel.tool_chosen.connect(chosen.append)
    panel.set_selected("pencil")
    assert panel.selected_tool == "pencil"
    assert chosen == []


def test_only_built_tools_join_the_exclusive_group(panel):
    """The group is what makes "one tool is active" true of the widgets
    rather than merely intended."""
    in_group = {button for button in panel.group.buttons()}
    assert in_group == {panel.buttons[name] for name in built_tools()}


def test_tools_are_disabled_until_something_is_open(panel):
    assert panel.buttons["pencil"].isEnabled() is False
    panel.set_document(_document())
    assert panel.buttons["pencil"].isEnabled() is True
    panel.set_document(None)
    assert panel.buttons["pencil"].isEnabled() is False


def test_the_panel_and_the_window_read_the_same_tool_list():
    """These were two lists claiming to be one, and they agreed only while
    there was a single tool in them. The failure mode of drift is a row the
    user can click that installs nothing, because the window's lookup returns
    early on a name it does not know."""
    assert built_tools() == tuple(TOOL_CLASSES)


def test_every_built_tool_has_a_row_to_appear_in():
    """A tool in the registry with no row is unreachable; the panel is the only
    way to choose one.

    Over the whole registry rather than the shipped tier, because that is what
    it is about: a tool with no row is unreachable however it arrived, and an
    addon is the case where the row has to be generated rather than written.
    """
    named = {name for name, _icon, _label, _tip in rows()}
    assert set(built_tools()) <= named


def test_every_row_name_matches_its_tool_class_name():
    """`Tool.name` is the settings key as well as the panel's identifier, so a
    row naming a tool differently would persist its options under a key nothing
    reads back."""
    for name in built_tools():
        assert TOOL_CLASSES[name].name == name


def test_every_row_is_built():
    """Pan and Zoom were the last unbuilt rows. Both worked already, as
    gestures rather than a mode to select, so the rows were dropped rather
    than left disabled once that stopped being worth explaining in the panel
    itself.

    **The written rows against the shipped tools**, an exact equality on both
    sides of a decision this repo owns. Over the whole registry it would fail
    the moment an addon is loaded, since an addon has no written row by
    design.
    """
    written = {name for name, _icon, _label, _tip in TOOL_ROWS}
    assert written == set(builtin_tools())


# ----------------------------------------------------------------------
# Addon rows
# ----------------------------------------------------------------------


def test_each_text_row_takes_a_line_of_its_own(qapp, register_addon_tool):
    """A text row among the squares would push the ones after it out of step,
    so each sits on its own line below them, flush left."""
    register_addon_tool(name="zulu", title="Zulu")
    register_addon_tool(name="aardvark", title="Aardvark")
    widget = ToolsPanel()
    try:
        _lay_out(widget, qapp, 267)
        lowest_square = max(button.y() for button in _squares(widget))
        zulu, aardvark = widget.buttons["zulu"], widget.buttons["aardvark"]
        assert lowest_square < zulu.y() < aardvark.y()
        assert zulu.x() == aardvark.x() == widget.buttons["pencil"].x()
    finally:
        widget.deleteLater()


def test_a_panel_can_be_built_at_all_with_an_addon_tool_registered(
    qapp, register_addon_tool
):
    """The crash the generated rows exist to remove, pinned on its own.

    A panel whose buttons came from the hand-written row list while
    `set_document` walked the registry raised `KeyError` on the addon's name,
    in the constructor (which ends in `set_document(None)`) and so before any
    window existed. That is a startup that dies with a traceback and no
    window, which is the worst shape a failure can take here.
    """
    register_addon_tool()
    widget = ToolsPanel()
    try:
        assert "demo_addon" in widget.buttons
        widget.set_document(_document())
    finally:
        widget.deleteLater()


def test_an_addon_tool_gets_the_last_button_carrying_its_own_tip(addon_panel, qapp):
    """**Asserted through the buttons, not through `rows()`.**

    The generated list being right is not the claim worth making: a `rows()`
    that returns twenty-five rows while the panel still builds its buttons
    from the written twenty-four is exactly the state that crashed, and it satisfies
    every assertion made about `rows()` alone. So this walks the widgets: the
    addon is the twenty-fifth button, and it starts a line alone below the
    squares.

    **It stays a text button**, because a generated row names no icon and the
    vocabulary is closed. One wide text cell in a grid of squares is the
    accepted cost of that; the alternative is a blank square, which is what
    the closed list exists to prevent. Its tooltip is therefore the bare tip,
    with no name prefix: the label is already on its face.
    """
    _lay_out(addon_panel, qapp, 267)
    button = addon_panel.buttons["demo_addon"]

    assert list(addon_panel.buttons)[-1] == "demo_addon"
    assert len(addon_panel.buttons) == len(TOOL_ROWS) + 1 == 25
    assert button.y() > max(square.y() for square in _squares(addon_panel))
    assert button.x() == addon_panel.buttons["pencil"].x()
    assert button.text() == "Demo"
    assert button.toolButtonStyle() == Qt.ToolButtonTextOnly
    assert button.icon().isNull()
    assert button.statusTip() == TIP
    assert button.toolTip() == TIP


def test_every_row_carries_a_status_tip_including_a_generated_one(addon_panel):
    """The shipped convention, applied to the row nobody here wrote.

    This is what the registry's refusal is *for*: a tool with no tip reaches
    this panel as a button that says nothing, and the panel's whole convention
    is that a control explains itself. Refusing the registration is what keeps
    that convention true of rows this repo did not write, and a placeholder
    would satisfy the assertion below while defeating the point of it.
    """
    assert all(button.statusTip() for button in addon_panel.buttons.values())


def test_the_written_rows_keep_their_place_and_their_prose(register_addon_tool):
    """Order and wording of the shipped rows are decisions made in this repo,
    so a generated row is appended and never interleaved, sorted or
    rewritten."""
    register_addon_tool(status_tip=TIP)

    assert rows()[: len(TOOL_ROWS)] == TOOL_ROWS
    assert rows()[-1] == ("demo_addon", None, "Demo", TIP)


def test_two_addon_rows_keep_the_order_they_arrived_in(register_addon_tool):
    """Registration order, which is filesystem order made deterministic. The
    catch here is a `rows()` that sorts or groups: with one addon that is
    invisible, and the names below are chosen so an alphabetical answer
    differs from the right one."""
    register_addon_tool(name="zulu", title="Zulu")
    register_addon_tool(name="aardvark", title="Aardvark")

    assert [name for name, _icon, _label, _tip in rows()[-2:]] == ["zulu", "aardvark"]


def test_a_tool_that_already_has_a_written_row_does_not_get_a_second_one(
    register_addon_tool,
):
    """The generated half walks the addon tier alone. Walking every registered
    name instead would give each shipped tool a second row, and the duplicate
    would replace the written one's label and tip with the class defaults."""
    register_addon_tool()

    named = [name for name, _icon, _label, _tip in rows()]
    assert len(named) == len(set(named)) == len(TOOL_ROWS) + 1


def test_a_generated_row_names_no_icon(register_addon_tool):
    """The icon vocabulary is closed, and a tool that arrived at runtime
    cannot be in one fixed at build time. `None` is the row saying so, rather
    than a name the provider would raise on."""
    register_addon_tool()

    assert rows()[-1][1] is None


def test_an_addon_button_is_selectable_exactly_like_a_shipped_one(addon_panel):
    """A row that cannot be chosen is the panel advertising a tool the user
    cannot reach, which is the same defect as a menu item that does nothing."""
    chosen = []
    addon_panel.tool_chosen.connect(chosen.append)

    assert addon_panel.buttons["demo_addon"].isEnabled() is False
    addon_panel.set_document(_document())
    assert addon_panel.buttons["demo_addon"].isEnabled() is True
    assert addon_panel.buttons["demo_addon"] in addon_panel.group.buttons()

    addon_panel.buttons["demo_addon"].click()
    assert chosen == ["demo_addon"]


def test_the_panel_scrolls_instead_of_growing_with_the_tool_list(panel):
    """`widget()` is the scroll area itself now, not the button grid, which is
    what makes the window's minimum height independent of the tool count."""
    assert isinstance(panel.widget(), QScrollArea)
    assert panel.widget().widgetResizable() is True


# ----------------------------------------------------------------------
# Flowing to the dock's width
# ----------------------------------------------------------------------

#: Square side plus spacing at each icon size under the default theme,
#: measured on the three-column grid this layout replaced.
GRID_PITCH = {16: 29, 24: 37, 32: 45}


def _lay_out(panel, qapp, width, height=900, icon_size=None):
    if icon_size is not None:
        panel.set_icon_size(icon_size)
    panel.resize(width, height)
    panel.show()
    qapp.processEvents()


def _squares(panel):
    """The icon buttons, in `rows()` order."""
    return [panel.buttons[name] for name, icon, _l, _t in rows() if icon]


def _first_line(panel):
    squares = _squares(panel)
    return sum(1 for button in squares if button.y() == squares[0].y())


def _flow(panel):
    return panel.widget().widget().layout().itemAt(0).layout()


def _expected_per_line(panel):
    contents = panel.widget().widget()
    margins = contents.layout().contentsMargins()
    usable = contents.width() - margins.left() - margins.right()
    pencil, brush = panel.buttons["pencil"], panel.buttons["brush"]
    side, spacing = pencil.width(), brush.x() - pencil.x() - pencil.width()
    return (usable + spacing) // (side + spacing)


def test_the_squares_fill_the_dock_width(panel, qapp):
    """At the dock's real width a line holds every square that fits, not
    three with the rest of the width left empty."""
    _lay_out(panel, qapp, 267, icon_size=16)
    assert _first_line(panel) > 3
    assert _first_line(panel) == _expected_per_line(panel)


def test_a_narrow_dock_puts_fewer_squares_on_a_line(panel, qapp):
    _lay_out(panel, qapp, 267, icon_size=16)
    side = panel.buttons["pencil"].width()
    pitch = panel.buttons["brush"].x() - panel.buttons["pencil"].x()
    margins = panel.widget().widget().layout().contentsMargins()
    # Room for two squares and most of a third.
    _lay_out(panel, qapp, margins.left() + margins.right() + pitch + side + side // 2)
    assert _expected_per_line(panel) == 2
    tops = [button.y() for button in _squares(panel)]
    assert max(tops.count(top) for top in tops) == 2
    assert _first_line(panel) == 2


def test_the_squares_run_row_major(panel, qapp):
    """Reading order is `rows()` order: left to right, then down a line, with
    every line starting at the same left edge."""
    _lay_out(panel, qapp, 200, icon_size=16)
    squares = _squares(panel)
    left = squares[0].x()
    for before, after in zip(squares, squares[1:]):
        assert after.y() >= before.y()
        if after.y() > before.y():
            assert after.x() == left
        else:
            assert after.x() > before.x()


def test_a_larger_icon_size_puts_fewer_squares_on_a_line(panel, qapp):
    _lay_out(panel, qapp, 267, icon_size=16)
    small = _first_line(panel)
    _lay_out(panel, qapp, 267, icon_size=32)
    assert _first_line(panel) < small


@pytest.mark.parametrize("size", TOOL_ICON_SIZES)
def test_the_square_pitch_is_the_grid_s_at_every_icon_size(panel, qapp, size):
    """More squares to a line, but each one spaced exactly as before."""
    apply_theme(qapp)
    _lay_out(panel, qapp, 267, icon_size=size)
    squares = _squares(panel)
    per_line = _first_line(panel)
    assert squares[1].x() - squares[0].x() == GRID_PITCH[size]
    assert squares[per_line].y() - squares[0].y() == GRID_PITCH[size]


def test_widening_the_dock_does_not_raise_its_floor(panel, qapp):
    """A hint read back from the width it produced only ever grows, so a dock
    widened once could never be narrowed again. Neither hint moves with the
    width, even mid-excursion, and the narrow width is honoured after.

    Read off the flow itself as well as the contents: the body layout caches
    its children's hints until something invalidates it, so a self-reading
    hint would sit latent in the contents' answer until the next icon change.
    """
    _lay_out(panel, qapp, 150, icon_size=16)
    contents, flow = panel.widget().widget(), _flow(panel)
    hints = lambda: (  # noqa: E731
        contents.minimumSizeHint(),
        contents.sizeHint(),
        flow.minimumSize(),
        flow.sizeHint(),
    )
    before = hints()
    narrow = _first_line(panel)
    _lay_out(panel, qapp, 600)
    assert _first_line(panel) > narrow
    assert hints() == before
    _lay_out(panel, qapp, 150)
    assert hints() == before
    assert contents.width() <= panel.widget().viewport().width()
    assert _first_line(panel) == narrow


@pytest.mark.parametrize("width", [90, 150, 267, 400])
def test_the_height_the_flow_claims_is_the_height_it_fills(panel, qapp, width):
    _lay_out(panel, qapp, width, icon_size=16)
    flow = _flow(panel)
    area = flow.geometry()
    claimed = flow.heightForWidth(area.width())
    assert area.height() == claimed
    bottom = max(button.geometry().bottom() + 1 for button in _squares(panel))
    assert bottom == area.y() + claimed


def test_the_contents_keep_no_bottom_margin(panel):
    """Under a real X server the dock is narrower than offscreen, and at the
    800px default window Large icons scrolled by 1px with the 9px margin
    here. Offscreen cannot reproduce that, so the margin itself is pinned."""
    body = panel.widget().widget().layout()
    assert body.contentsMargins().bottom() == 0
    assert body.contentsMargins().top() > 0


def _settle(qapp):
    for _ in range(3):
        qapp.processEvents()


def _resize_scroll(panel, qapp, width, height):
    """Resize the dock so its scroll area is exactly `width` x `height`."""
    scroll = panel.widget()
    panel.resize(
        width + panel.width() - scroll.width(),
        height + panel.height() - scroll.height(),
    )
    _settle(qapp)
    assert (scroll.width(), scroll.height()) == (width, height)


def _between_wraps(panel, qapp):
    """A scroll width at icon 32 whose bar-showing wrap is taller than its
    bar-free one, and both wraps there. Derived, not hard-coded, so a theme or
    tool-count change moves the numbers without retiring the test."""
    _lay_out(panel, qapp, 100, icon_size=32)
    contents = panel.widget().widget()
    bar = panel.widget().verticalScrollBar().sizeHint().width()
    for width in range(100, 400):
        free = contents.heightForWidth(width)
        barred = contents.heightForWidth(width - bar)
        if barred - free >= 2:
            return width, free, barred
    raise AssertionError("no width at icon 32 where the bar changes the wrap")


def _bar_state(panel):
    bar = panel.widget().verticalScrollBar()
    return bar.isVisible(), bar.maximum()


def test_the_scroll_bar_follows_the_bar_free_fit_both_ways(panel, qapp):
    """Between the two wraps a shown bar used to keep itself: it narrowed the
    grid to the taller wrap, which then needed it. Revert: make
    `_update_bar_policy` a no-op and the between-after-short step scrolls."""
    width, free, barred = _between_wraps(panel, qapp)
    between = (free + barred) // 2
    steps = (
        ("short", free - 40),
        ("between", between),
        ("tall", barred + 20),
        ("between", between),
        ("short", free - 40),
        ("between", between),
    )
    for index, (label, height) in enumerate(steps):
        _resize_scroll(panel, qapp, width, height)
        visible, maximum = _bar_state(panel)
        if label == "short":
            assert visible and maximum > 0, (index, label)
        else:
            assert (visible, maximum) == (False, 0), (index, label)
    _resize_scroll(panel, qapp, width, free)
    assert _bar_state(panel) == (False, 0), "exact fit"
    _resize_scroll(panel, qapp, width, free - 1)
    visible, maximum = _bar_state(panel)
    assert visible and maximum > 0, "one pixel short"


def test_an_icon_size_change_re_decides_the_bar_at_a_fixed_size(panel, qapp):
    """Nothing resizes the scroll area when only its contents' wrap moves.
    Revert: drop the `LayoutRequest` branch and Large icons never get a bar."""
    _lay_out(panel, qapp, 200, icon_size=24)
    scroll = panel.widget()
    contents = scroll.widget()
    width = scroll.width()
    small = contents.heightForWidth(width)
    panel.set_icon_size(32)
    large = contents.heightForWidth(width)
    panel.set_icon_size(24)
    assert large - small >= 2
    _resize_scroll(panel, qapp, width, (small + large) // 2)
    assert _bar_state(panel) == (False, 0)
    panel.set_icon_size(32)
    _settle(qapp)
    visible, maximum = _bar_state(panel)
    assert visible and maximum > 0
    panel.set_icon_size(24)
    _settle(qapp)
    assert _bar_state(panel) == (False, 0)


@pytest.mark.parametrize("width", [150, 200, 267])
def test_the_height_to_fit_another_icon_size_is_the_one_it_then_needs(
    panel, qapp, width
):
    """The window reserves this at the largest size before it is chosen, so
    a prediction off by a pixel is a bar at the default window. Revert: drop
    the `side` override and every prediction is the current size's height."""
    for current in TOOL_ICON_SIZES:
        for target in TOOL_ICON_SIZES:
            _lay_out(panel, qapp, width, icon_size=current)
            predicted = panel.height_to_fit(target)
            panel.set_icon_size(target)
            _settle(qapp)
            scroll = panel.widget()
            needed = (
                panel.height() - scroll.height()
                + scroll.widget().heightForWidth(scroll.width())
            )
            assert predicted == needed, (width, current, target)


def test_the_bar_free_width_is_the_scroll_area_s_own(panel, qapp):
    """The bar is decided from `width()` and `height()`, which only holds
    while the area has no frame, horizontal bar or viewport margins."""
    _lay_out(panel, qapp, 267, icon_size=16)
    scroll = panel.widget()
    assert _bar_state(panel) == (False, 0)
    assert scroll.viewport().width() == scroll.width()
    assert scroll.viewport().height() == scroll.height()


def test_a_squeezed_dock_scrolls_down_never_sideways(panel, qapp):
    """The horizontal bar is off, so contents wider than the viewport would
    be clipped with no way to reach them."""
    _lay_out(panel, qapp, 120, height=150, icon_size=16)
    scroll = panel.widget()
    assert scroll.verticalScrollBar().maximum() > 0
    assert scroll.widget().width() <= scroll.viewport().width()
    for button in _squares(panel):
        assert button.geometry().right() < scroll.viewport().width()


@pytest.mark.parametrize("size", TOOL_ICON_SIZES)
def test_a_column_floor_keeps_four_squares_beside_the_bar(panel, qapp, size):
    """Large icons with Pan and Zoom shown scroll at the default height, and
    the bar used to reflow 4 columns to 3. Squeezed to the floor and short
    enough to scroll, a line still holds 4. Revert: make
    `_apply_minimum_columns` a no-op and one square fits per line."""
    panel.set_minimum_columns(4)
    panel.set_view_tools_visible(True)
    _lay_out(panel, qapp, 10, height=150, icon_size=size)
    _settle(qapp)
    visible, maximum = _bar_state(panel)
    assert visible and maximum > 0
    assert _first_line(panel) == 4


def test_an_icon_size_change_moves_the_column_floor(panel, qapp):
    panel.set_minimum_columns(4)
    panel.set_icon_size(16)
    small = panel.widget().minimumWidth()
    panel.set_icon_size(32)
    assert panel.widget().minimumWidth() > small
    panel.set_minimum_columns(None)
    assert panel.widget().minimumWidth() == 0


def test_the_window_sets_the_column_floor(qapp, window):
    from daubed.ui.tools_panel import WINDOW_MINIMUM_COLUMNS

    assert window.tools_panel._minimum_columns == WINDOW_MINIMUM_COLUMNS
    assert window.tools_panel.widget().minimumWidth() > 0


def test_every_row_of_a_squeezed_dock_scrolls_fully_into_view(panel, qapp):
    """The scroll range has to cover the whole flowed grid, or the last rows
    sit below the reach of the bar. Revert: halve `heightForWidth`."""
    _lay_out(panel, qapp, 120, height=150, icon_size=16)
    scroll = panel.widget()
    viewport = scroll.viewport()
    contents = scroll.widget()
    for name, button in panel.buttons.items():
        # Past the contents' own bottom a button is clipped whatever the scroll.
        assert contents.rect().contains(button.geometry().translated(
            button.parentWidget().mapTo(contents, button.parentWidget().rect().topLeft())
        )), name
        scroll.ensureWidgetVisible(button, 0, 0)
        qapp.processEvents()
        top = button.mapTo(viewport, button.rect().topLeft()).y()
        bottom = button.mapTo(viewport, button.rect().bottomLeft()).y()
        assert 0 <= top and bottom < viewport.height(), name
    assert scroll.verticalScrollBar().maximum() > 0, "squeezed enough to scroll"
