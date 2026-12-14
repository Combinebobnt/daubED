"""The tool-options strip.

The strip owns no values, so most of these assert the same thing from two
sides: an edit reaches the tool, and a rebuild reads back from it. A strip that
cached its own copy would pass the first half and fail the second, which is
exactly the drift the arrangement exists to prevent.
"""

from __future__ import annotations

import sys

import pytest

from daubed.tools.base import IntOption, Tool
from daubed.tools.fill import FillTool
from daubed.tools.pencil import PencilTool
from daubed.tools.recolour import RecolourTool
from daubed.ui.option_fields import OptionSliderField, OptionSpinBox
from daubed.ui.toolbars import (
    NO_OPTIONS_TEXT,
    NO_TOOL_TEXT,
    OPTIONS_STRIP_OBJECT_NAME,
    STRIP_SLIDER_WIDTH,
    ToolOptionsStrip,
)


class Bare(Tool):
    """A tool with no options, which is every tool but the pencil today."""

    name = "bare"
    title = "Bare"


class Two(Tool):
    name = "two"
    title = "Two"

    def options_schema(self):
        return (
            IntOption("width", "Width", 1, 9, 3, tip="how wide"),
            IntOption("depth", "Depth", 0, 4, 2, unbuilt_reason="not built: no reason"),
        )


class Slid(Tool):
    name = "slid"
    title = "Slid"

    def options_schema(self):
        return (
            IntOption("width", "Width", 1, 9, 3, tip="how wide"),
            IntOption("hardness", "Hardness", 0, 100, 50, tip="how hard", slider=True),
        )


@pytest.fixture
def strip(qapp):
    widget = ToolOptionsStrip()
    yield widget
    widget.deleteLater()


def labels(strip) -> list[str]:
    from PyQt5.QtWidgets import QLabel

    return [label.text() for label in strip.findChildren(QLabel)]


def test_the_strip_has_an_object_name(strip):
    """`saveState` skips a toolbar without one, warning to stderr where nobody
    reads it, so the layout would silently fail to persist. The density
    harness also finds this band by name rather than by position."""
    assert strip.objectName() == OPTIONS_STRIP_OBJECT_NAME


def test_with_no_tool_the_strip_still_paints_something(strip):
    """A band Qt reports and nothing paints reads to the density harness as
    geometry that is a fiction, and it says so."""
    assert strip.tool is None
    assert NO_TOOL_TEXT in labels(strip)


def test_a_tool_with_no_options_says_so_rather_than_going_blank(strip):
    strip.set_tool(Bare())
    assert "Bare" in labels(strip)
    assert NO_OPTIONS_TEXT in labels(strip)
    assert strip.fields == {}


def test_a_built_option_gets_a_field_carrying_the_tool_value(strip):
    tool = Two()
    tool.set_option("width", 7)
    strip.set_tool(tool)
    assert set(strip.fields) == {"width"}
    assert strip.fields["width"].value() == 7
    assert strip.fields["width"].minimum() == 1
    assert strip.fields["width"].maximum() == 9


def test_the_options_strip_builds_a_slider_only_where_the_schema_asks(strip):
    """The strip passes `allow_slider=True`, so the schema flag decides:
    `hardness` gets a slider and `width` stays a plain spin box."""
    tool = Slid()
    strip.set_tool(tool)
    assert isinstance(strip.fields["hardness"], OptionSliderField)
    assert isinstance(strip.fields["width"], OptionSpinBox)
    strip.fields["hardness"].slider.setValue(80)
    assert tool.option("hardness") == 80


def test_the_brushs_hardness_slider_moves_the_number_and_the_next_stroke(window, qapp):
    """On the window's own Brush rather than a stand-in tool: the slider's
    value reaches the spin box beside it and the tool the canvas strokes
    with, so a stroke dragged afterwards is a hardness-40 stroke."""
    import numpy as np
    from PyQt5.QtCore import Qt

    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind
    from daubed.tools.base import ToolContext
    from daubed.tools.brush import BrushTool
    from tests.test_main_window import _drag_on_canvas

    def blank():
        pixels = np.zeros((24, 24, 4), dtype=np.uint8)
        return Document(
            size=Size(24, 24), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L")]
        )

    window._adopt_document(blank(), None)
    window.select_tool("brush")
    tool = window.canvas.tool
    assert tool.option("hardness") != 40
    field = window.options_strip.fields["hardness"]

    field.slider.setValue(40)

    assert field.spin.value() == 40
    assert tool.option("hardness") == 40
    colour = window.canvas.tool_context().primary_color
    _drag_on_canvas(window, qapp, Qt.LeftButton, (12, 12), (12, 12))

    reference = BrushTool()
    for option in reference.options_schema():
        reference.set_option(option.name, tool.option(option.name))
    expected = blank()
    ctx = ToolContext(document=expected, invalidate=lambda *a, **k: None, primary_color=colour)
    reference.on_press(ctx, 12, 12)
    reference.on_release(ctx, 12, 12)
    painted = window.document.layers[0].pixels
    assert ((painted[:, :, 3] > 0) & (painted[:, :, 3] < 255)).any()
    np.testing.assert_array_equal(painted, expected.layers[0].pixels)


def test_hardness_is_a_slider_on_every_tool_that_has_it(strip):
    from daubed.tools.brush import BrushTool
    from daubed.tools.eraser import EraserTool
    from daubed.tools.spray import SprayTool

    for tool in (BrushTool(), EraserTool(), SprayTool(), RecolourTool()):
        strip.set_tool(tool)
        assert isinstance(strip.fields["hardness"], OptionSliderField), tool.name


@pytest.mark.parametrize("tool_name", ["brush", "eraser", "spray"])
def test_the_hardness_slider_sits_beside_its_number_box(strip, qapp, tool_name):
    """On one line with the box, centres level, no wider apart than the gap
    between two options. Revert: stack the field's halves vertically."""
    from PyQt5.QtCore import QPoint

    from daubed.tools.brush import BrushTool
    from daubed.tools.eraser import EraserTool
    from daubed.tools.spray import SprayTool
    from daubed.ui.toolbars import OPTION_GAP

    tool = {"brush": BrushTool, "eraser": EraserTool, "spray": SprayTool}[tool_name]()
    strip.set_tool(tool)
    strip.resize(2400, strip.sizeHint().height())
    strip.show()
    qapp.processEvents()

    field = strip.fields["hardness"]
    slider, spin = field.slider, field.spin
    assert slider.isVisible() and spin.isVisible()
    slider_box = slider.geometry().translated(slider.parentWidget().mapTo(strip, QPoint()))
    spin_box = spin.geometry().translated(spin.parentWidget().mapTo(strip, QPoint()))
    assert abs(slider_box.center().y() - spin_box.center().y()) <= 1
    assert 0 <= spin_box.left() - slider_box.right() - 1 <= OPTION_GAP


def test_a_strip_slider_keeps_its_width_when_the_strip_has_room_to_spare(strip, qapp):
    """Shown wide, where an expanding slider would take all the spare width."""
    strip.set_tool(Slid())
    strip.resize(1400, strip.sizeHint().height())
    strip.show()
    qapp.processEvents()
    assert strip.fields["hardness"].slider.width() == STRIP_SLIDER_WIDTH
    field = strip.fields["hardness"]
    assert field.width() == field.sizeHint().width()


@pytest.mark.parametrize("tool_name", ["brush", "eraser", "recolour"])
def test_options_are_ten_pixels_apart(strip, qapp, tool_name):
    """From one option's field to where the next option's label starts. The
    toolbar's own spacing alone (3px themed, 1px unthemed) ran the options
    together; the gap holds under either, so theme order cannot flip it.
    Measured in strip coordinates, since label and field sit in a container.
    Wide enough that Recolour, the longest strip, folds nothing away. Over
    the options the strip itself shows: a group's popup members have no
    neighbour in it."""
    from PyQt5.QtCore import QPoint
    from PyQt5.QtWidgets import QLabel, QWidget

    from daubed.tools.brush import BrushTool
    from daubed.tools.eraser import EraserTool
    from daubed.ui.toolbars import OPTION_GAP, OPTION_PAIR_OBJECT_NAME_PREFIX

    tool = {"brush": BrushTool, "eraser": EraserTool, "recolour": RecolourTool}[tool_name]()
    strip.set_tool(tool)
    strip.resize(2400, strip.sizeHint().height())
    strip.show()
    qapp.processEvents()

    schema = _strip_faces(tool)
    assert len(schema) >= 2
    gaps = []
    for before, after in zip(schema, schema[1:]):
        # Through the option's own item: an unbuilt option never joins `fields`.
        pair = strip.findChild(QWidget, OPTION_PAIR_OBJECT_NAME_PREFIX + before.name)
        field = pair.layout().itemAt(1).widget()
        label = next(lab for lab in strip.findChildren(QLabel) if lab.text() == after.label)
        assert label.isVisible() and field.isVisible(), after.label
        text_left = label.mapTo(strip, label.contentsRect().topLeft()).x()
        field_right = field.mapTo(strip, QPoint(field.width(), 0)).x()
        gaps.append(text_left - field_right)
    assert OPTION_GAP == 10
    assert gaps == [OPTION_GAP] * len(gaps)


def test_editing_a_field_writes_through_to_the_tool(strip):
    tool = Two()
    strip.set_tool(tool)
    strip.fields["width"].setValue(6)
    assert tool.option("width") == 6


def test_a_field_edit_and_set_option_are_one_write_and_one_signal(strip):
    """The size keys write through `set_option`, so it has to be the same
    path a field takes: one write, one `option_changed`, and the widget
    left for the window's refresh rather than set directly."""
    tool = Two()
    strip.set_tool(tool)
    emitted: list[int] = []
    strip.option_changed.connect(lambda: emitted.append(1))

    strip.fields["width"].setValue(6)
    assert (tool.option("width"), emitted) == (6, [1])

    strip.set_option("width", 7)
    assert (tool.option("width"), emitted) == (7, [1, 1])
    assert strip.fields["width"].value() == 6, "a view, not a second copy"
    strip.refresh()
    assert strip.fields["width"].value() == 7


@pytest.mark.parametrize("switch", ["key", "panel"])
def test_a_pending_spin_edit_stays_with_its_tool_when_switching(
    themed_window, qapp, monkeypatch, switch
):
    """Hiding a focused field commits its text during the strip rebuild.
    Control: remove the callback's owner branch and Eraser becomes 33."""
    import sys

    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    window = themed_window
    window._adopt_document(_rgba_doc(), None)
    window.select_tool("eraser")
    eraser = window.canvas.tool
    eraser.set_option("hardness", 80)
    window.select_tool("brush")
    brush = window.canvas.tool
    window.resize(2600, 800)
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    qapp.processEvents()
    spin = window.options_strip.fields["hardness"].spin
    QTest.mouseClick(spin.lineEdit(), Qt.LeftButton)
    assert QApplication.focusWidget() is spin
    QTest.keyClick(spin, Qt.Key_A, Qt.ControlModifier)
    QTest.keyClicks(spin, "33")
    assert spin.cleanText() == "33"
    assert spin.value() == brush.option("hardness") == 75
    emitted = []
    window.options_strip.option_changed.connect(lambda: emitted.append(1))
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))

    if switch == "key":
        QTest.keyClick(spin, Qt.Key_E)
    else:
        QTest.mouseClick(window.tools_panel.buttons["eraser"], Qt.LeftButton)
    qapp.processEvents()

    assert window.canvas.tool is eraser
    assert eraser.option("hardness") == 80
    assert brush.option("hardness") == 33
    assert window.options_strip.fields["hardness"].value() == 80
    assert emitted == []
    assert errors == []


def test_an_unbuilt_option_is_shown_disabled_and_never_connected(strip):
    """Shown rather than hidden, so a deliberate refusal does not read as an
    oversight, and unconnected, so it cannot store a value nothing reads."""
    from PyQt5.QtWidgets import QSpinBox

    strip.set_tool(Two())
    assert "Depth" in labels(strip)
    assert "depth" not in strip.fields
    disabled = [box for box in strip.findChildren(QSpinBox) if not box.isEnabled()]
    assert len(disabled) == 1
    assert disabled[0].toolTip() == "not built: no reason"


def test_refresh_reads_the_values_back_from_the_tool(strip):
    """The direction that catches a strip which cached its own copy: nothing
    here touches the widget, and the widget must still follow."""
    tool = Two()
    strip.set_tool(tool)
    tool.set_option("width", 9)
    assert strip.fields["width"].value() == 3
    strip.refresh()
    assert strip.fields["width"].value() == 9


def test_swapping_tools_rebuilds_the_fields(strip):
    strip.set_tool(Two())
    assert set(strip.fields) == {"width"}
    strip.set_tool(Bare())
    assert strip.fields == {}
    assert NO_OPTIONS_TEXT in labels(strip)


def test_the_alpha_mode_option_renders_as_a_two_item_combo_on_all_three_tools(strip):
    """`ALPHA_MODE_SCHEMA`/`ALPHA_MODE_TIP` (`tools/fill.py`) appeared in no
    test file before this: nothing asserted the option actually reaches the
    UI as a combo on any of its tools' option strips."""
    from daubed.tools.fill import ALPHA_MODE_OPTION, FillTool
    from daubed.tools.select import WandSelectTool
    from daubed.ui.option_fields import OptionComboBox

    for tool in (FillTool(), WandSelectTool(), RecolourTool()):
        strip.set_tool(tool)
        field = strip.fields[ALPHA_MODE_OPTION]
        assert isinstance(field, OptionComboBox), tool.name
        assert field.count() == 2, tool.name


def test_the_pencils_options_reach_the_pencil(strip):
    """End to end on the real tool: the strip's size is the size the
    stroke paints with, not a second copy of it."""
    pencil = PencilTool()
    strip.set_tool(pencil)
    assert set(strip.fields) == {"size", "tip", "spacing", "pixel_perfect"}
    strip.fields["size"].setValue(9)
    tip = strip.fields["tip"]
    tip.setCurrentIndex(tip.findData("square"))
    strip.fields["spacing"].setValue(3)
    assert pencil.option("size") == 1
    assert strip.fields["size"].value() == 1
    assert not strip.fields["size"].isEnabled()
    assert strip.fields["size"].toolTip() == (
        "Pencil is always 1 px. Use Brush for larger strokes."
    )
    assert tip.isEnabled()
    assert pencil.option("tip") == "square"
    assert pencil.option("spacing") == 3


def test_exactly_the_unbuilt_options_are_shown_disabled(strip):
    """The exact-equality counterpart to the menu bar's disabled-set test.

    That test walks the menu bar, so it cannot see the strip, and the strip
    is a second surface carrying an unbuilt affordance. Asserted as a set so a
    live option cannot silently become a dead one, which is the failure a
    greyed control is best at hiding.

    **Static seams only.** This set is exact because it is document-
    independent: an option with an `unbuilt_reason` is unbuilt whatever is
    open. An option that is merely unavailable *right now*, such as the
    Brush's edge on an indexed document, is a different question with a
    different answer per document, and folding it in here would make the equality
    depend on which fixture happened to be loaded.
    """
    # The Fill's Tolerance is built now, the wand's group, and its popup's
    # fields join `fields` like the strip's own.
    fill = FillTool()
    strip.set_tool(fill)
    declared = {option.name for option in fill.options_schema()}
    assert declared - set(strip.fields) == set()

    # The Recolour's Tolerance is built now too, the same group, and its
    # popup's fields join `fields` like the strip's own.
    recolour = RecolourTool()
    strip.set_tool(recolour)
    declared = {option.name for option in recolour.options_schema()}
    assert declared - set(strip.fields) == set()

    # The Pencil, which used to carry this seam, now declares nothing unbuilt.
    pencil = PencilTool()
    strip.set_tool(pencil)
    declared = {option.name for option in pencil.options_schema()}
    assert declared - set(strip.fields) == set()

    # The wand's Tolerance is built, not a reuse of the refusing option, and
    # its popup's fields join `fields` like the strip's own.
    from daubed.tools.select import WandSelectTool

    wand = WandSelectTool()
    strip.set_tool(wand)
    declared = {option.name for option in wand.options_schema()}
    assert declared - set(strip.fields) == set()


# ----------------------------------------------------------------------
# Option groups: one strip item, the rest in a popup
# ----------------------------------------------------------------------


class Grouped(Tool):
    name = "grouped"
    title = "Grouped"

    def options_schema(self):
        from daubed.tools.base import BoolOption

        return (
            IntOption("near", "Near", 0, 9, 1, group="g"),
            IntOption("plain", "Plain", 0, 9, 2),
            BoolOption("switch", "Switch", False, tip="the switch", group="g"),
            IntOption("far", "Far", 0, 9, 3, group="g"),
        )


def test_strip_items_put_a_group_behind_its_first_option():
    """Members need not be adjacent; the first one met is the face."""
    from daubed.ui.toolbars import strip_items

    items = [
        (face.name, [member.name for member in popup])
        for face, popup in strip_items(Grouped().options_schema())
    ]
    assert items == [("near", ["switch", "far"]), ("plain", [])]


def test_the_lines_caps_show_start_cap_with_end_cap_and_cap_size_behind_it(strip):
    """One strip item for three options: Start cap on the strip, End cap and
    Cap size in its popup, each writing through to the tool."""
    from daubed.tools.line import LineTool
    from daubed.ui.toolbars import strip_items

    tool = LineTool()
    face, popup = strip_items(tool.options_schema())[-1]
    assert (face.name, [member.name for member in popup]) == (
        "start_cap", ["end_cap", "cap_size"],
    )
    strip.set_tool(tool)
    button = strip.group_buttons["caps"]
    assert strip.fields["start_cap"].window() is not button.menu()
    assert strip.fields["end_cap"].window() is button.menu()
    assert strip.fields["cap_size"].window() is button.menu()

    combo = strip.fields["end_cap"]
    combo.setCurrentIndex(combo.findData("arrow"))
    strip.fields["cap_size"].setValue(6)
    assert (tool.option("end_cap"), tool.option("cap_size")) == ("arrow", 6)


def test_a_group_button_with_no_switch_names_what_its_popup_holds(strip):
    """A bare "…" button says nothing on its own, so its tooltip lists the
    popup's options."""
    from daubed.tools.line import LineTool

    strip.set_tool(LineTool())
    tip = strip.group_buttons["caps"].toolTip()
    assert "End cap" in tip and "Cap size" in tip


def _close_menu_soon(menu):
    from PyQt5.QtCore import QTimer

    QTimer.singleShot(50, menu.close)


def test_a_group_renders_one_button_and_its_popup_fields_write_through(strip, qapp):
    tool = Grouped()
    strip.set_tool(tool)
    assert set(strip.group_buttons) == {"g"}
    button = strip.group_buttons["g"]
    assert set(strip.fields) == {"near", "plain", "switch", "far"}
    assert button.text() == "Switch", "the popup's switch names the button"
    assert button.toolTip() == "the switch"

    strip.fields["far"].setValue(7)
    strip.fields["switch"].setChecked(True)
    assert tool.option("far") == 7
    assert tool.option("switch") is True

    # The popup's own widgets sit under the button's menu, not in the strip.
    assert strip.fields["far"].window() is button.menu()
    assert strip.fields["near"].window() is not button.menu()


def test_the_group_button_shows_the_switch_and_a_click_does_not_toggle_it(strip, qapp):
    """Checked is a display of the tool's value, set on refresh. Revert the
    `nextCheckState` override and a click flips it with the value unchanged."""
    tool = Grouped()
    strip.set_tool(tool)
    button = strip.group_buttons["g"]
    assert button.isCheckable() and not button.isChecked()

    tool.set_option("switch", True)
    strip.refresh()
    assert button.isChecked()

    _close_menu_soon(button.menu())
    button.click()
    qapp.processEvents()
    assert button.isChecked() and tool.option("switch") is True

    tool.set_option("switch", False)
    strip.refresh()
    _close_menu_soon(button.menu())
    button.click()
    qapp.processEvents()
    assert not button.isChecked() and tool.option("switch") is False


def _open_popup(strip, qapp, group="g"):
    from PyQt5.QtCore import QPoint

    strip.resize(1200, strip.sizeHint().height())
    strip.show()
    menu = strip.group_buttons[group].menu()
    menu.popup(QPoint(0, 0))
    qapp.processEvents()
    assert menu.isVisible()
    return menu


def test_a_click_on_a_popup_label_or_gap_leaves_the_popup_open(strip, qapp):
    """Revert `_GroupPanel` to a plain QWidget and the menu takes the click as
    choosing its action and closes under the pointer."""
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QLabel

    strip.set_tool(Grouped())
    menu = _open_popup(strip, qapp)
    try:
        label = next(lab for lab in menu.findChildren(QLabel) if lab.text() == "Far")
        QTest.mouseClick(label, Qt.LeftButton)
        qapp.processEvents()
        assert menu.isVisible()
        panel = label.parentWidget()
        QTest.mouseClick(panel, Qt.LeftButton, Qt.NoModifier, QPoint(1, 1))
        qapp.processEvents()
        assert menu.isVisible()
    finally:
        menu.close()


def test_tab_moves_through_the_popup_fields_and_stays_in_the_popup(strip, qapp):
    """QMenu's own Tab handling hands focus to the menu after the first field.
    Revert the `focusNextPrevChild` override and the second Tab leaves."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    tool = Grouped()
    strip.set_tool(tool)
    menu = _open_popup(strip, qapp)
    try:
        switch, far = strip.fields["switch"], strip.fields["far"]
        switch.setFocus()
        qapp.processEvents()
        assert QApplication.focusWidget() is switch
        QTest.keyClick(switch, Qt.Key_Tab)
        assert QApplication.focusWidget() is far
        QTest.keyClick(far, Qt.Key_Tab)
        assert QApplication.focusWidget() is switch, "wraps within the popup"
        QTest.keyClick(switch, Qt.Key_Backtab)
        assert QApplication.focusWidget() is far
    finally:
        menu.close()


def test_a_popup_with_no_switch_gets_a_plain_button(strip):
    """A group whose popup does not lead with a checkbox has no state for the
    button to show, so it is a plain "more" button."""

    class Unswitched(Tool):
        name = "unswitched"
        title = "Unswitched"

        def options_schema(self):
            return (
                IntOption("near", "Near", 0, 9, 1, group="g"),
                IntOption("far", "Far", 0, 9, 3, group="g"),
            )

    strip.set_tool(Unswitched())
    button = strip.group_buttons["g"]
    assert button.text() == "…"
    assert not button.isCheckable()
    strip.fields["far"].setValue(5)
    assert strip.tool.option("far") == 5


class Tinted(Tool):
    """A switch heading a colour and a palette index, and a colour heading a
    group of its own: the shapes a styling group takes."""

    name = "tinted"
    title = "Tinted"

    def options_schema(self):
        from daubed.core.options import BoolOption, ColourOption, IndexOption

        return (
            BoolOption("glow", "Glow", False, group="glow"),
            ColourOption("glow_colour", "Glow colour", (0, 0, 0, 255), group="glow"),
            IndexOption("glow_index", "Glow index", 0, 255, 0, group="glow"),
            ColourOption("ink", "Ink", (255, 255, 255, 255), group="ink"),
            IndexOption("ink_index", "Ink index", 0, 255, 15, group="ink"),
        )


def _fake_picker(monkeypatch, colour):
    """Stand in for the modal picker, recording what it was parented to."""
    from PyQt5.QtGui import QColor

    parents = []

    def get_colour(initial, parent, title, options):
        parents.append(parent)
        return QColor(*colour)

    monkeypatch.setattr(
        "daubed.ui.option_fields.QColorDialog.getColor", staticmethod(get_colour)
    )
    return parents


def test_a_colour_in_a_group_popup_reaches_the_tool(strip, qapp, monkeypatch):
    """Through the open popup: the picker returns a colour, and it lands in
    the tool through `set_option` with one `option_changed`, as any field
    edit does. The picker belongs to the strip's window, not to the menu."""
    from daubed.ui.option_fields import OptionColourButton

    tool = Tinted()
    strip.set_tool(tool)
    writes = []
    real_set_option = tool.set_option

    def spy(name, value):
        writes.append((name, value))
        real_set_option(name, value)

    monkeypatch.setattr(tool, "set_option", spy)
    signals = []
    strip.option_changed.connect(lambda: signals.append(True))
    parents = _fake_picker(monkeypatch, (12, 34, 56, 78))
    button = strip.group_buttons["glow"]
    assert button.text() == "…", "the switch is the face; the popup leads with the colour"

    menu = _open_popup(strip, qapp, "glow")
    try:
        field = strip.fields["glow_colour"]
        assert isinstance(field, OptionColourButton)
        assert field.window() is menu
        field.click()
        qapp.processEvents()
    finally:
        menu.close()

    assert writes == [("glow_colour", (12, 34, 56, 78))]
    assert tool.option("glow_colour") == (12, 34, 56, 78)
    assert signals == [True]
    assert parents == [strip.window()]
    assert parents[0] is not menu


def test_a_palette_index_in_a_group_popup_reaches_the_tool(strip):
    tool = Tinted()
    strip.set_tool(tool)
    field = strip.fields["glow_index"]
    assert field.window() is strip.group_buttons["glow"].menu()
    field.setValue(37)
    assert tool.option("glow_index") == 37
    tool.set_option("glow_index", 5)
    strip.refresh()
    assert field.value() == 5


def test_a_colour_can_head_a_group_with_its_index_behind_it(strip, monkeypatch):
    """The face sits in the strip itself, and its index member makes the
    button a plain opener, not a switch."""
    from daubed.ui.toolbars import strip_items

    tool = Tinted()
    assert [(face.name, [m.name for m in popup]) for face, popup in strip_items(
        tool.options_schema()
    )] == [("glow", ["glow_colour", "glow_index"]), ("ink", ["ink_index"])]
    strip.set_tool(tool)
    button = strip.group_buttons["ink"]
    assert button.text() == "…" and not button.isCheckable()
    face = strip.fields["ink"]
    assert face.window() is not button.menu()
    assert strip.fields["ink_index"].window() is button.menu()

    _fake_picker(monkeypatch, (1, 2, 3, 255))
    face.click()
    assert tool.option("ink") == (1, 2, 3, 255)
    tool.set_option("ink", (9, 9, 9, 255))
    strip.refresh()
    assert face._value == (9, 9, 9, 255)


@pytest.mark.parametrize("tool_name", ["wand", "fill", "recolour"])
def test_the_strip_keeps_tolerance_and_the_limits_live_either_way(window, qapp, tool_name):
    """Through the window; the popup's fields are reached the same way. The
    Fill and Recolour share the wand's group, so they get the same strip.
    Each field keeps its own tooltip whichever half Per channel reads."""
    window.select_tool(tool_name)
    strip = window.options_strip
    fields = strip.fields
    button = strip.group_buttons["tolerance"]
    tool = window.canvas.tool
    tip = tool.find_option("tolerance").tip
    hue_tip = tool.find_option("hue_tolerance").tip
    assert fields["tolerance"].spin.toolTip() == tip
    assert fields["tolerance"].isEnabled() and fields["hue_tolerance"].isEnabled()
    assert fields["hue_tolerance"].spin.toolTip() == hue_tip
    assert not button.isChecked()

    fields["per_channel"].setChecked(True)
    assert fields["tolerance"].isEnabled()
    assert fields["tolerance"].spin.toolTip() == tip
    assert fields["hue_tolerance"].isEnabled()
    assert button.isChecked()
    fields["tolerance"].setValue(41)
    assert tool.option("tolerance") == 41
    assert fields["tolerance"].value() == 41

    fields["hue_tolerance"].setValue(33)
    assert window.canvas.tool.option("hue_tolerance") == 33


# ----------------------------------------------------------------------
# The strip and the open document
# ----------------------------------------------------------------------


def _indexed_doc():
    import numpy as np

    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind
    from daubed.core.palette import Palette

    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0, 3] = 0
    return Document(
        size=Size(8, 8),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((8, 8), np.uint8), name="L")],
        palette=Palette(entries=entries, trns_length=1),
    )


def _rgba_doc():
    import numpy as np

    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    return Document(
        size=Size(8, 8),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((8, 8, 4), np.uint8), name="L")],
    )


def test_an_option_the_document_forces_is_greyed_and_shows_the_forced_value(strip):
    """Dynamic unavailability, which is a different question from
    `unbuilt_reason` and has a different answer per document, so it is
    asserted here per document kind rather than folded into the exact-set test
    above, whose equality is meaningful precisely because it is static.
    """
    from daubed.tools.brush import INDEXED_FORCES_STIPPLE, BrushTool

    brush = BrushTool()
    strip.set_tool(brush)
    strip.set_document(_indexed_doc())
    edge = strip.fields["edge"]
    assert edge.isEnabled() is False
    assert edge.itemData(edge.currentIndex()) == "stipple"
    assert edge.toolTip() == INDEXED_FORCES_STIPPLE
    # Forced for display only: the user's own choice is not overwritten.
    assert brush.option("edge") == "smooth"

    strip.set_document(_rgba_doc())
    assert edge.isEnabled() is True
    assert edge.itemData(edge.currentIndex()) == "smooth"


def test_refresh_does_not_put_the_stored_value_back_into_a_forced_control(strip):
    """The seam this was built around. `refresh()` used to show
    `tool.option(name)`, the stored value, so with an indexed document open
    the startup restore would have put `Smooth` back into a greyed combo while
    the paint path went on stippling. The widget would lie and nothing would
    raise.
    """
    from daubed.tools.brush import BrushTool

    strip.set_tool(BrushTool())
    strip.set_document(_indexed_doc())
    strip.refresh()
    edge = strip.fields["edge"]
    assert edge.itemData(edge.currentIndex()) == "stipple"
    assert edge.isEnabled() is False


def test_setting_a_document_does_not_replace_the_strips_widgets(strip):
    """Not a rebuild, deliberately. Re-adding widgets to an already-visible
    toolbar leaves them unlaid-out until something forces a layout pass, and
    the measured symptom was the strip painting no ink at all while Qt went on
    reporting its geometry.
    """
    from daubed.tools.brush import BrushTool

    strip.set_tool(BrushTool())
    before = dict(strip.fields)
    strip.set_document(_indexed_doc())
    assert {name: id(field) for name, field in strip.fields.items()} == {
        name: id(field) for name, field in before.items()
    }


class Greyed(Tool):
    """Refuses two of its three choices on an indexed document only."""

    name = "greyed"
    title = "Greyed"

    REFUSED = (("bilinear", "Blends indices."), ("bicubic", "Also blends indices."))

    def options_schema(self):
        from daubed.core.options import ChoiceOption

        return (
            ChoiceOption(
                "sampling",
                "Sampling",
                (("nearest", "Nearest"), ("bilinear", "Bilinear"), ("bicubic", "Bicubic")),
                "nearest",
            ),
        )

    def option_state(self, name, document=None):
        from daubed.core.layer import PixelKind
        from daubed.core.options import OptionState

        state = super().option_state(name, document)
        if document is not None and document.kind is PixelKind.INDEX8:
            return OptionState(True, state.value, disabled_choices=self.REFUSED)
        return state


def test_the_strip_greys_a_tools_disabled_choices_and_restores_them_per_document(strip):
    """The strip keeps its widgets across a document switch, so the greying
    has to come off again on a document that refuses nothing."""
    strip.set_tool(Greyed())
    combo = strip.fields["sampling"]
    model = combo.model()

    strip.set_document(_indexed_doc())
    assert combo.isEnabled()
    assert model.item(combo.findData("nearest")).isEnabled()
    assert not model.item(combo.findData("bilinear")).isEnabled()
    assert model.item(combo.findData("bilinear")).toolTip() == "Blends indices."
    assert not model.item(combo.findData("bicubic")).isEnabled()

    strip.set_document(_rgba_doc())
    for index in range(combo.count()):
        assert model.item(index).isEnabled()
        assert model.item(index).toolTip() == ""

    strip.set_document(_indexed_doc())
    assert not model.item(combo.findData("bicubic")).isEnabled()


def test_the_move_tools_sampling_combo_is_on_the_windows_strip_with_all_six_live(window):
    """The real Move tool, not a stand-in, on a truecolour document: the combo
    sits inside the options strip, is not hidden, and offers every mode."""
    from daubed.core.transform import Resample

    window.new_file()
    window.select_tool("move")
    combo = window.options_strip.fields.get("sampling")

    assert combo is not None
    assert window.options_strip.isAncestorOf(combo)
    assert not combo.isHidden() and combo.isEnabled()
    assert [combo.itemData(i) for i in range(combo.count())] == [m.value for m in Resample]
    model = combo.model()
    assert all(model.item(i).isEnabled() for i in range(combo.count()))


def test_pencil_size_stays_fixed_with_or_without_a_document(strip):
    pencil = PencilTool()
    strip.set_tool(pencil)
    for document in (None, _indexed_doc()):
        strip.set_document(document)
        assert not strip.fields["size"].isEnabled()
        assert strip.fields["size"].value() == pencil.option("size") == 1
        assert strip.fields["tip"].isEnabled()
        assert strip.fields["spacing"].isEnabled()


def test_recolours_flood_stays_live_as_the_reference_changes(window):
    """Secondary colour makes the paint path flood globally, but the strip
    keeps Flood live showing the stored value and its own tooltip."""
    from daubed.tools.recolour import FLOOD_TIP, SAMPLING_SECONDARY
    from daubed.tools.select import MATCH_CONTIGUOUS, MATCH_GLOBAL

    window.select_tool("recolour")
    fields = window.options_strip.fields
    flood, sampling = fields["flood"], fields["sampling"]
    flood.setCurrentIndex(flood.findData(MATCH_CONTIGUOUS))
    assert window.canvas.tool.option("flood") == MATCH_CONTIGUOUS
    stored = sampling.currentIndex()

    sampling.setCurrentIndex(sampling.findData(SAMPLING_SECONDARY))
    assert flood.isEnabled() is True
    assert flood.currentData() == MATCH_CONTIGUOUS
    assert flood.toolTip() == FLOOD_TIP
    flood.setCurrentIndex(flood.findData(MATCH_GLOBAL))
    assert window.canvas.tool.option("flood") == MATCH_GLOBAL
    flood.setCurrentIndex(flood.findData(MATCH_CONTIGUOUS))

    sampling.setCurrentIndex(stored)
    assert flood.isEnabled() is True
    assert flood.currentData() == MATCH_CONTIGUOUS
    assert flood.toolTip() == FLOOD_TIP


@pytest.mark.parametrize("size", [1, 2, 7])
def test_recolours_hardness_greys_reading_100_on_an_indexed_document(strip, size):
    """Only the document greys Hardness, at every size. Both halves are
    checked, since the container's own flag is not what a user hovering
    either one meets."""
    from daubed.tools.brush import INDEXED_FORCES_STIPPLE

    recolour = RecolourTool()
    recolour.set_option("size", size)
    recolour.set_option("hardness", 40)
    strip.set_tool(recolour)
    field = strip.fields["hardness"]

    strip.set_document(_indexed_doc())
    assert field.isEnabled() is False
    assert field.spin.isEnabled() is False and field.slider.isEnabled() is False
    assert (field.spin.value(), field.slider.value()) == (100, 100)
    assert field.spin.toolTip() == INDEXED_FORCES_STIPPLE
    assert field.slider.toolTip() == INDEXED_FORCES_STIPPLE
    assert recolour.option("hardness") == 40
    assert strip.fields["tip"].isEnabled()
    assert strip.fields["tip"].currentData() == recolour.option("tip")

    strip.set_document(_rgba_doc())
    assert field.spin.isEnabled() is True and field.slider.isEnabled() is True
    assert (field.spin.value(), field.slider.value()) == (40, 40)


@pytest.mark.parametrize("size", [1, 7])
def test_recolours_antialias_greys_reading_unchecked_on_an_indexed_document(strip, size):
    """Only the document greys Anti-alias; the stored tick is kept for the
    next truecolour image, and the tip there is Recolour's own."""
    from daubed.tools.brush import INDEXED_FORCES_STIPPLE
    from daubed.tools.recolour import RECOLOUR_ANTIALIAS_TIP

    recolour = RecolourTool()
    recolour.set_option("size", size)
    recolour.set_option("antialias", True)
    strip.set_tool(recolour)
    field = strip.fields["antialias"]

    strip.set_document(_indexed_doc())
    assert field.isEnabled() is False
    assert field.isChecked() is False
    assert field.toolTip() == INDEXED_FORCES_STIPPLE
    assert recolour.option("antialias") is True

    strip.set_document(_rgba_doc())
    assert field.isEnabled() is True
    assert field.isChecked() is True
    assert field.toolTip() == RECOLOUR_ANTIALIAS_TIP
    field.setChecked(False)
    assert recolour.option("antialias") is False


def test_recolours_hardness_stays_editable_at_sizes_one_and_two(window):
    """A small-dab edit stays stored when the size goes up."""
    window.select_tool("recolour")
    fields = window.options_strip.fields
    hardness, size = fields["hardness"], fields["size"]
    tooltip = window.canvas.tool.find_option("hardness").tip
    assert window.canvas.tool.option("size") == 1
    assert hardness.isEnabled() is True
    assert hardness.spin.toolTip() == hardness.slider.toolTip() == tooltip

    hardness.setValue(30)
    assert window.canvas.tool.option("hardness") == 30

    for small in (2, 1):
        size.setValue(small)
        assert hardness.isEnabled() is True, small
        assert hardness.spin.isEnabled() and hardness.slider.isEnabled()
        assert hardness.value() == 30
        assert hardness.spin.toolTip() == hardness.slider.toolTip() == tooltip
    size.setValue(5)
    assert hardness.value() == window.canvas.tool.option("hardness") == 30


@pytest.mark.parametrize("tool_name", ["brush", "eraser"])
@pytest.mark.parametrize("small", [1, 2])
def test_the_brushes_small_sizes_keep_hardness_antialias_and_tip_live(window, small, tool_name):
    """Small sizes show stored values and keep each option's own tooltip.
    Anti-alias stays live on a Square tip too. The Eraser shares the Brush's
    Anti-alias. Control: restore Hardness's size greying (disabled and
    reading 100, red)."""
    from daubed.core.stamp import TIP_ROUND, TIP_SQUARE

    window.select_tool(tool_name)
    fields = window.options_strip.fields
    size, hardness = fields["size"], fields["hardness"]
    antialias, tip = fields["antialias"], fields["tip"]
    tool = window.canvas.tool
    stored_hardness = tool.find_option("hardness").default
    assert antialias.isChecked() is False
    antialias.setChecked(True)
    assert all(field.isEnabled() for field in (hardness, antialias, tip))

    size.setValue(small)
    assert all(field.isEnabled() for field in (hardness, antialias, tip))
    assert hardness.spin.isEnabled() and hardness.slider.isEnabled()
    assert hardness.spin.toolTip() == tool.find_option("hardness").tip
    assert hardness.slider.toolTip() == tool.find_option("hardness").tip
    assert hardness.value() == tool.option("hardness") == stored_hardness
    assert antialias.toolTip() == tool.find_option("antialias").tip
    assert antialias.isChecked() is True
    assert tip.toolTip() == tool.find_option("tip").tip
    assert tip.currentData() == TIP_ROUND

    tip.setCurrentIndex(tip.findData(TIP_SQUARE))
    assert tip.isEnabled() and tip.currentData() == tool.option("tip") == TIP_SQUARE
    assert antialias.isEnabled() and antialias.isChecked()
    assert antialias.toolTip() == tool.find_option("antialias").tip
    assert tool.option("antialias") is True
    antialias.setChecked(False)
    assert tool.option("antialias") is False
    antialias.setChecked(True)
    tip.setCurrentIndex(tip.findData(TIP_ROUND))
    assert antialias.isEnabled() and antialias.isChecked()

    hardness.setValue(30)
    assert tool.option("hardness") == 30

    size.setValue(3)
    assert all(field.isEnabled() for field in (hardness, antialias, tip))
    assert hardness.value() == tool.option("hardness") == 30
    assert antialias.isChecked() is True
    assert tip.currentData() == TIP_ROUND


# ----------------------------------------------------------------------
# Overflow: what the chevron folds at the default window
# ----------------------------------------------------------------------

#: Tools whose strip is wider than the default window, each with the exact
#: tail of options that folds there; their Finish button folds first. Named
#: exactly, so a further option turns this red, not one more fold. Recolour
#: is wider by design. Under the offscreen platform the suite runs on, the
#: Brush (1396px) folds Spacing, its least touched option, and Smoothing, the
#: Eraser (1210px, with Anti-alias) its Spacing, and the Spray (with
#: Anti-alias) its Blend; xcb measures narrower. The Effect Brush (1656px) is
#: the Brush with Effect and Strength ahead of the edge options, so it folds
#: those four.
FOLDED_AT_DEFAULT = {
    "recolour": ("tip", "hardness", "antialias", "spacing", "alpha_mode", "tolerance"),
    "brush": ("spacing", "smoothing"),
    "eraser": ("spacing",),
    "spray": ("blend",),
    "effect_brush": ("antialias", "edge", "spacing", "smoothing"),
    # Smart Fill's sliders after Size, Tip and the two sampling options.
    "smart_fill_brush": ("fill_direction", "patch_size", "variation", "seed"),
}

#: Live tools whose tail and Finish fold on this folded strip, accepted
#: because Wrap Tool Options is on by default and turning it off is the
#: user's choice; Enter still lands the content. Named exactly, as above.
LIVE_FOLDED_AT_DEFAULT = {
    "line": ("style", "nodes", "start_cap"),
    "text": ("align", "fill", "outline", "shadow", "glow", "underline"),
    # Mode, Size and two sliders fill the row; Sampling is greyed on indexed,
    # and Edge on a palette with no transparent index.
    "liquify": ("sampling", "outside"),
}

#: How much wider than the strip a fully shown tool's row may ask to be on
#: Windows before its Finish button's fold counts. Windows offscreen draws
#: the same DejaVu labels a little wider: Smudge's row asks 1102px there
#: against 1089px on Linux, every label 2 to 4px wider and the fixed-width
#: fields equal (measured 2026-12-14). Linux keeps the exact check.
WINDOWS_TEXT_MARGIN = 1.02


@pytest.fixture
def themed_window(qapp, prompt):
    """A shown, themed `MainWindow` at the default 1100x800. Themed before
    construction, since an unthemed window is a point larger in every font."""
    from daubed.ui import prompts
    from daubed.ui.main_window import MainWindow
    from daubed.ui.theme import apply_theme
    from tests.qt_teardown import dispose

    apply_theme(qapp)
    win = MainWindow()
    win.resize(1100, 800)
    win.show()
    qapp.processEvents()
    yield win
    prompt.answer = prompts.Decision.DISCARD
    win.close()
    dispose(qapp, win)


@pytest.fixture
def folded_window(themed_window, qapp):
    """`themed_window` with wrap off: the chevron tests below guard fold
    mode, which the wrap default would otherwise make vacuous or red."""
    themed_window.set_wrap_tool_options(False)
    qapp.processEvents()
    return themed_window


def _settle(strip, qapp) -> None:
    """A toolbar lays out lazily; force the pass before reading visibility."""
    strip.layout().invalidate()
    strip.layout().activate()
    qapp.processEvents()


def _option_halves(strip, option):
    """An option's label and every widget carrying its field, found by what
    the user sees rather than by the strip's containers, so this still
    answers against a strip that adds label and field as separate items."""
    from PyQt5.QtWidgets import QLabel, QWidget

    labels = [lab for lab in strip.findChildren(QLabel) if lab.text() == option.label]
    assert len(labels) == 1, option.name
    if option.is_built:
        fields = [strip.fields[option.name]]
    else:
        fields = [
            widget
            for widget in strip.findChildren(QWidget)
            if widget.toolTip() == option.unbuilt_reason and not isinstance(widget, QLabel)
        ]
    assert fields, option.name
    return labels[0], fields


def _strip_faces(tool) -> list:
    """The options shown in the strip itself: a group's popup members are
    behind its button by design, never folded by the chevron."""
    from daubed.ui.toolbars import strip_items

    return [face for face, _popup in strip_items(tool.options_schema())]


def _strip_widths(strip) -> str:
    """The strip's width against what its layout asks for, and each shown
    item's width, so a fold on another platform says which item grew."""
    from PyQt5.QtWidgets import QLabel

    layout = strip.layout()
    shown = []
    for index in range(layout.count()):
        widget = layout.itemAt(index).widget()
        if widget is not None and widget.isVisibleTo(strip):
            text = widget.text() if hasattr(widget, "text") else ""
            label = widget.findChild(QLabel)
            text = text or (label.text() if label is not None else "")
            shown.append(f"{type(widget).__name__}{f' {text!r}' if text else ''} {widget.width()}")
    return f"strip {strip.width()}, layout asks {layout.sizeHint().width()}: " + ", ".join(shown)


def _shown_options(window, qapp, name) -> list[str]:
    window.select_tool(name)
    strip = window.options_strip
    _settle(strip, qapp)
    return [
        option.name
        for option in _strip_faces(window.canvas.tool)
        if _option_halves(strip, option)[0].isVisibleTo(strip)
    ]


def _live_tools() -> set[str]:
    """Every tool whose class overrides `Tool.is_live`, so a new live tool
    joins without editing a list."""
    import inspect

    from daubed.tools import TOOL_CLASSES

    base = inspect.getattr_static(Tool, "is_live")
    return {
        name
        for name, cls in TOOL_CLASSES.items()
        if inspect.getattr_static(cls, "is_live") is not base
    }


def test_no_option_is_ever_split_from_its_label(folded_window, qapp):
    """The chevron folds whole toolbar items, so a label and field added as
    two items could fold apart, leaving a bare label. Swept over widths,
    since at exactly 1100 Recolour's fold happens to land between options."""
    from daubed.tools import TOOL_CLASSES

    strip = folded_window.options_strip
    split = []
    grouped = 0
    for name in TOOL_CLASSES:
        folded_window.select_tool(name)
        faces = _strip_faces(folded_window.canvas.tool)
        buttons = {
            option.name: strip.group_buttons[option.group]
            for option in faces
            if getattr(option, "group", "") in strip.group_buttons
        }
        grouped += len(buttons)
        for width in range(700, 1610, 10):
            folded_window.resize(width, 800)
            _settle(strip, qapp)
            for option in faces:
                label, fields = _option_halves(strip, option)
                shown = label.isVisibleTo(strip)
                if option.name in buttons:
                    fields = [*fields, buttons[option.name]]
                if any(field.isVisibleTo(strip) != shown for field in fields):
                    split.append((name, width, option.name))
    assert split == []
    assert grouped, "the wand's group button was swept with its face"


def test_every_option_shows_at_the_default_window_but_the_declared_tails(
    folded_window, qapp
):
    """A tool in `FOLDED_AT_DEFAULT` folds only a tail of its schema, never a
    middle option, and exactly the tail named there; every other tool shows
    every option and its Finish button."""
    from daubed.tools import TOOL_CLASSES

    for name in TOOL_CLASSES:
        shown = _shown_options(folded_window, qapp, name)
        schema = [option.name for option in _strip_faces(folded_window.canvas.tool)]
        folded = {**FOLDED_AT_DEFAULT, **LIVE_FOLDED_AT_DEFAULT}
        if name in folded:
            assert shown == schema[: len(shown)], name
            assert tuple(schema[len(shown):]) == folded[name], name
            if not folded[name]:
                # Only the Finish button folds, so it must actually fold, or
                # the allowance has gone stale.
                assert not folded_window.options_strip.finish_button.isVisibleTo(
                    folded_window.options_strip
                ), name
        else:
            assert shown == schema, name
            strip = folded_window.options_strip
            if not strip.finish_button.isVisibleTo(strip):
                within_margin = (
                    sys.platform == "win32"
                    and strip.layout().sizeHint().width() <= strip.width() * WINDOWS_TEXT_MARGIN
                )
                assert within_margin, f"{name}: {_strip_widths(strip)}"


def test_finish_shows_at_the_default_window_for_every_live_tool(folded_window, qapp):
    """A live tool's Finish folded behind the chevron hides the one button
    that lands its content. A tool in `FOLDED_AT_DEFAULT` may fold its tail
    only because it is never live; one in `LIVE_FOLDED_AT_DEFAULT` is
    accepted only on this folded strip, so it must still fit when wrapped."""
    live = _live_tools()
    assert {"text", "shapes", "line", "gradient", "move", "bounds"} <= live
    assert not live & set(FOLDED_AT_DEFAULT)
    assert set(LIVE_FOLDED_AT_DEFAULT) <= live
    strip = folded_window.options_strip
    for name in sorted(live):
        folded_window.select_tool(name)
        _settle(strip, qapp)
        if name in LIVE_FOLDED_AT_DEFAULT:
            # Folds rather than shows, or the allowance has gone stale.
            assert not strip.finish_button.isVisibleTo(strip), name
        else:
            assert strip.finish_button.isVisibleTo(strip), name


# ----------------------------------------------------------------------
# Wrap: the strip takes more rows instead of folding
# ----------------------------------------------------------------------

#: Wider than any tool's one-row strip under offscreen (Recolour, 2358).
ONE_ROW_WIDTH = 2600


def _at_width(window, qapp, width) -> int:
    """Resize, let the strip settle, return its height."""
    window.resize(width, 800)
    for _ in range(4):
        qapp.processEvents()
    return window.options_strip.height()


def _flow_widgets(strip) -> list:
    from daubed.ui.toolbars import _WrapBox

    flow = strip.findChild(_WrapBox).flow
    return [flow.itemAt(i).widget() for i in range(flow.count())]


def test_wrap_mode_hides_nothing_at_any_window_width(themed_window, qapp):
    """Every option, group button and Finish shows, inside the strip and
    clear of one another, from the window's minimum width up. Control: make
    `_OptionFlowLayout._rows` never break a row."""
    from PyQt5.QtCore import QRect
    from PyQt5.QtWidgets import QWidget

    from daubed.tools import TOOL_CLASSES
    from daubed.ui.toolbars import OPTION_PAIR_OBJECT_NAME_PREFIX

    window = themed_window
    strip = window.options_strip
    assert strip.wrapping
    minimum = window.minimumSizeHint().width()
    problems = []
    for name in TOOL_CLASSES:
        window.select_tool(name)
        faces = _strip_faces(window.canvas.tool)
        for width in range(minimum, 1710, 10):
            _at_width(window, qapp, width)
            chevron = strip.findChild(QWidget, "qt_toolbar_ext_button")
            if chevron is not None and chevron.isVisible():
                problems.append((name, width, "chevron"))
            shown = [
                strip.findChild(QWidget, OPTION_PAIR_OBJECT_NAME_PREFIX + o.name)
                for o in faces
            ]
            shown += [*strip.group_buttons.values(), strip.finish_button]
            inside = strip.rect()
            for widget in shown:
                rect = QRect(widget.mapTo(strip, widget.rect().topLeft()), widget.size())
                if not widget.isVisible() or not inside.contains(rect):
                    problems.append((name, width, widget.objectName()))
            rects = [
                QRect(w.mapTo(strip, w.rect().topLeft()), w.size())
                for w in _flow_widgets(strip)
                if w.width() > 0
            ]
            for i, one in enumerate(rects):
                if any(one.intersects(other) for other in rects[i + 1 :]):
                    problems.append((name, width, "overlap"))
    assert problems == []


def test_a_wrapped_strip_pushes_the_document_strip_down(themed_window, qapp):
    """The chevron's own expanded state draws over the band below; wrapping
    must move that band instead. Qt puts no gap between the two toolbar rows."""
    window = themed_window
    window.select_tool("recolour")
    one_row = _at_width(window, qapp, ONE_ROW_WIDTH)
    wrapped = _at_width(window, qapp, 1100)
    strip = window.options_strip
    assert wrapped > one_row
    assert window.document_strip.geometry().top() == strip.geometry().bottom() + 1


def test_the_wrapped_height_follows_the_width_and_never_ratchets(themed_window, qapp):
    """Each width gives the same height every time it is visited, and the
    order is what gives a stale height something to fail: a fresh box's
    first hint is already several rows tall. Control: drop the
    `updateGeometry()` in `_WrapBox.resizeEvent`."""
    window = themed_window
    window.select_tool("recolour")
    minimum = window.minimumSizeHint().width()
    widths = (ONE_ROW_WIDTH, 1100, minimum, 1100, ONE_ROW_WIDTH, minimum)
    heights = [_at_width(window, qapp, width) for width in widths]
    first = dict(zip(widths, heights))
    assert heights == [first[w] for w in widths]
    assert first[ONE_ROW_WIDTH] < first[1100] <= first[minimum]
    window.set_wrap_tool_options(False)
    assert first[ONE_ROW_WIDTH] == _at_width(window, qapp, ONE_ROW_WIDTH)


def test_one_row_of_wrap_mode_looks_like_fold_mode(themed_window, qapp):
    """Where a tool fits, wrap mode puts every label and field where fold
    mode does, at the same strip height. Pair containers differ by design:
    wrap moves `OPTION_GAP` out of the pair's margin into the flow."""
    from PyQt5.QtWidgets import QLabel

    from daubed.tools import TOOL_CLASSES

    window = themed_window
    strip = window.options_strip

    def measure() -> tuple[int, dict]:
        height = _at_width(window, qapp, ONE_ROW_WIDTH)
        xs = {}
        for option in _strip_faces(window.canvas.tool):
            label = next(
                lab for lab in strip.findChildren(QLabel) if lab.text() == option.label
            )
            xs[option.name] = label.mapTo(strip, label.rect().topLeft()).x()
            if option.is_built:
                field = strip.fields[option.name]
                xs[option.name + ":field"] = field.mapTo(strip, field.rect().topLeft()).x()
        finish = strip.finish_button
        xs["finish"] = finish.mapTo(strip, finish.rect().topLeft()).x()
        return height, xs

    compared = 0
    for name in TOOL_CLASSES:
        window.select_tool(name)
        window.set_wrap_tool_options(True)
        wrap = measure()
        window.set_wrap_tool_options(False)
        fold = measure()
        assert wrap[0] == fold[0], name
        assert wrap[1].keys() == fold[1].keys(), name
        off = {k: (wrap[1][k], fold[1][k]) for k in wrap[1] if abs(wrap[1][k] - fold[1][k]) > 1}
        assert off == {}, name
        compared += 1
    assert compared == len(TOOL_CLASSES)


def test_wrap_mode_leaves_the_window_minimum_alone(themed_window, qapp):
    """Control: give the flow's `minimumSize` the one-row width."""
    window = themed_window
    window.select_tool("recolour")
    _at_width(window, qapp, 1100)
    wrapped = window.minimumSizeHint().width()
    window.set_wrap_tool_options(False)
    _at_width(window, qapp, 1100)
    assert window.minimumSizeHint().width() == wrapped


def test_switching_modes_keeps_values_tips_and_a_live_tool(themed_window, qapp):
    from PyQt5.QtCore import Qt

    from tests.test_main_window import _drag_on_canvas

    window = themed_window
    window._adopt_document(_rgba_doc(), None)
    window.select_tool("brush")
    brush = window.canvas.tool
    window.options_strip.fields["hardness"].setValue(40)
    tip = window.options_strip.fields["hardness"].toolTip()
    for wrap in (False, True):
        window.set_wrap_tool_options(wrap)
        qapp.processEvents()
        assert window.options_strip.wrapping is wrap
        field = window.options_strip.fields["hardness"]
        assert field.value() == brush.option("hardness") == 40
        assert field.toolTip() == tip and field.isEnabled()

    window.select_tool("shapes")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 1), (5, 5))
    assert window.canvas.tool_is_live
    for wrap in (False, True):
        window.set_wrap_tool_options(wrap)
        qapp.processEvents()
        assert window.canvas.tool_is_live
        assert window.options_strip.finish_button.isEnabled()


@pytest.mark.parametrize("wrap", [True, False])
def test_a_pending_spin_edit_lands_when_the_mode_switches(
    themed_window, qapp, monkeypatch, wrap
):
    """A rebuild of the same tool hides a focused field, which commits its
    text and makes the window refresh the strip mid-rebuild. The edit must
    land on the tool, and nothing may raise."""
    import sys

    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    window = themed_window
    window._adopt_document(_rgba_doc(), None)
    window.set_wrap_tool_options(wrap)
    window.select_tool("brush")
    brush = window.canvas.tool
    window.resize(2600, 800)
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    qapp.processEvents()
    spin = window.options_strip.fields["hardness"].spin
    QTest.mouseClick(spin.lineEdit(), Qt.LeftButton)
    assert QApplication.focusWidget() is spin
    QTest.keyClick(spin, Qt.Key_A, Qt.ControlModifier)
    QTest.keyClicks(spin, "33")
    assert spin.cleanText() == "33" and brush.option("hardness") != 33
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))

    window.set_wrap_tool_options(not wrap)
    qapp.processEvents()

    assert errors == []
    assert brush.option("hardness") == 33
    assert window.options_strip.fields["hardness"].value() == 33


def test_a_strip_docked_at_the_side_folds_and_wraps_again_at_the_top(
    themed_window, qapp
):
    """Docked vertically there is no row to wrap. Floating cannot be driven
    offscreen; that case is a check on the running app."""
    from PyQt5.QtCore import Qt

    from daubed.ui.toolbars import _WrapBox

    window = themed_window
    strip = window.options_strip
    window.select_tool("recolour")
    window.addToolBar(Qt.LeftToolBarArea, strip)
    qapp.processEvents()
    assert not strip.wrapping
    assert strip.findChildren(_WrapBox) == []
    window.addToolBar(Qt.TopToolBarArea, strip)
    qapp.processEvents()
    assert strip.wrapping
    assert len(strip.findChildren(_WrapBox)) == 1


def test_a_toolbar_sharing_the_row_does_not_squeeze_the_strip(themed_window, qapp):
    """Qt stretches only the last toolbar on a row, so the strip's hint width
    decides its share. Control: give `_WrapBox.sizeHint` the widest item's
    width and the strip becomes a tall column."""
    window = themed_window
    window.select_tool("recolour")
    one_row = _at_width(window, qapp, ONE_ROW_WIDTH)
    window.removeToolBarBreak(window.document_strip)
    for width in (1700, 1100):
        _at_width(window, qapp, width)
        strip = window.options_strip
        room = window.width() - window.document_strip.width()
        assert strip.width() >= min(strip.sizeHint().width(), room - 20), width
        # Every toolbar on a row takes the row's height, so count the rows.
        # Three at 1100 offscreen, where the document strip takes its share.
        tops = {w.geometry().center().y() // one_row for w in _flow_widgets(strip) if w.width()}
        assert len(tops) <= 3, width


def test_both_rows_of_a_wrapped_strip_paint(themed_window, qapp):
    """Qt reporting a second row is not the same as one being drawn: the
    density harness's own check, plus ink in each half of the strip."""
    from tools.chrome_density import cross_check, grab_pixels, ink_rows, measure_structure

    window = themed_window
    window.select_tool("recolour")
    one_row = _at_width(window, qapp, ONE_ROW_WIDTH)
    height = _at_width(window, qapp, 1100)
    assert height > one_row
    structure = measure_structure(window)
    pixels = grab_pixels(window)
    assert cross_check(structure, pixels) == []
    band = structure["options_strip"]
    rows = ink_rows(pixels[band["top"] : band["top"] + band["height"]])
    assert rows[: one_row - 2].any() and rows[one_row:].any()


_LONG_FAMILY = "Very Long Family Name " * 3


def _pick_long_family(strip, qapp, monkeypatch):
    """The Text tool's Font combo with `_LONG_FAMILY` installed and picked."""
    from daubed.core import text_render
    from daubed.tools.text import TextTool

    installed = text_render.families()
    monkeypatch.setattr(text_render, "families", lambda: (*installed, _LONG_FAMILY))
    tool = TextTool()
    strip.set_tool(tool)
    strip.resize(2400, strip.sizeHint().height())
    strip.show()
    _settle(strip, qapp)
    field = strip.fields["family"]
    field.setCurrentIndex(field.findData(_LONG_FAMILY))
    _settle(strip, qapp)
    assert tool.option("family") == _LONG_FAMILY
    return field


def test_the_font_combo_does_not_grow_with_the_installed_families(strip, qapp, monkeypatch):
    """The closed combo stays capped however long the picked family's name is;
    the list it opens still holds that name in full."""
    from daubed.ui.toolbars import STRIP_COMBO_MAX_WIDTH

    field = _pick_long_family(strip, qapp, monkeypatch)
    assert field.currentText() == _LONG_FAMILY
    assert field.itemText(field.findData(_LONG_FAMILY)) == _LONG_FAMILY
    assert field.sizeHint().width() > STRIP_COMBO_MAX_WIDTH
    assert field.width() <= STRIP_COMBO_MAX_WIDTH


def test_a_long_picked_family_is_drawn_elided_not_clipped(strip, qapp, monkeypatch):
    """The closed combo's text field paints exactly what a twin combo holding
    the elided name paints, and not what a twin holding the whole name paints:
    the second is a hard clip, which cuts the name mid-letter with no "…"."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QStyle, QStyleOptionComboBox

    from daubed.ui.option_fields import OptionComboBox

    field = _pick_long_family(strip, qapp, monkeypatch)
    option = QStyleOptionComboBox()
    field.initStyleOption(option)
    edit = field.style().subControlRect(
        QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, field
    )
    elided = field.fontMetrics().elidedText(_LONG_FAMILY, Qt.ElideRight, edit.width() - 2)
    assert elided != _LONG_FAMILY and elided.endswith("…")

    def edit_field_pixels(combo):
        image = combo.grab().toImage()
        return [
            image.pixel(x, y)
            for y in range(edit.top(), edit.bottom() + 1)
            for x in range(edit.left(), edit.right() + 1)
        ]

    twins = {}
    for text in (_LONG_FAMILY, elided):
        twin = OptionComboBox(strip)
        twin.addItem(text)
        twin.setFixedSize(field.size())
        twin.setFont(field.font())
        twin.setPalette(field.palette())
        twin.show()
        twins[text] = twin
    _settle(strip, qapp)

    drawn = edit_field_pixels(field)
    clipped = edit_field_pixels(twins[_LONG_FAMILY])
    assert clipped != edit_field_pixels(twins[elided])
    assert drawn == edit_field_pixels(twins[elided])
    assert drawn != clipped


class _Suffixed(Tool):
    name = "suffixed"
    title = "Suffixed"

    def options_schema(self):
        return (
            IntOption("width", "Width", 1, 9, 3, suffix=" px"),
            IntOption("hardness", "Hardness", 0, 100, 50, suffix=" %", slider=True),
        )


def test_the_strip_keeps_units_inside_its_boxes(strip):
    """Dialogs draw units beside the box; the width-budgeted strip does not."""
    strip.set_tool(_Suffixed())
    assert strip.fields["width"].suffix() == " px"
    assert strip.fields["hardness"].spin.suffix() == " %"
    assert strip.fields["hardness"].unit_label is None
