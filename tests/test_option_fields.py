"""`field_for_option` and the widgets it builds, factored out of the
tool-options strip so `ui/operation_dialog.py` can share them.

`tests/test_toolbars.py` and
`tests/test_settings_dialog.py::test_a_tool_key_still_fires_with_a_tool_option_focused`
already prove the two hard-won behaviours (the `ShortcutOverride` refusal,
the uncapped combo width) through `ToolOptionsStrip`; this file proves them
again at the layer both surfaces now share, so a future third surface
inherits the coverage along with the widgets.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QColor, QHelpEvent, QIcon, QKeyEvent, QMouseEvent, QPalette, QPixmap
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QStyle,
    QStyleOptionComboBox,
    QToolTip,
)

from daubed.core.histogram import LUMA_ROW, TONE_ROWS
from daubed.core.options import (
    BoolOption,
    ChoiceOption,
    ColourOption,
    CurveOption,
    FloatOption,
    IndexOption,
    IntOption,
    OptionState,
)
from daubed.core.tone_curve import IDENTITY, MODE_CHANNELS, default_curves, validate_points
from daubed.tools.base import Tool
from daubed.tools.shapes import ShapesTool
from daubed.ui import icon_art, icons, themes
from daubed.ui.dialog_help import option_tooltip
from daubed.ui.gradient_bars import ramp_stops, slider_gradient_css
from daubed.ui.option_fields import (
    RESET_ICON_SIZE,
    RGB_TINTS,
    CurveGraph,
    OptionCheckBox,
    OptionColourButton,
    OptionComboBox,
    OptionCurveField,
    OptionDoubleSpinBox,
    OptionFloatSliderField,
    OptionSliderField,
    OptionSpinBox,
    ValueResetButton,
    ValueResetRow,
    field_for_option,
    format_value,
    has_value_reset,
    histogram_for,
)
from daubed.ui.theme import apply_theme
from daubed.ui.toolbars import ToolOptionsStrip


def _shortcut_override_event(key) -> QKeyEvent:
    return QKeyEvent(QEvent.ShortcutOverride, key, Qt.NoModifier, "")


def test_field_for_an_int_option_is_a_spin_box_showing_the_value(qapp):
    option = IntOption("width", "Width", 1, 9, 3)
    field = field_for_option(option, 6, lambda value: None)
    assert isinstance(field, OptionSpinBox)
    assert isinstance(field, QSpinBox)
    assert field.value() == 6
    assert field.minimum() == 1
    assert field.maximum() == 9


def test_field_for_a_choice_option_is_a_combo_showing_the_value(qapp):
    option = ChoiceOption(
        "match", "Match", (("contiguous", "Contiguous"), ("global", "Global")), "contiguous"
    )
    field = field_for_option(option, "global", lambda value: None)
    assert isinstance(field, OptionComboBox)
    assert isinstance(field, QComboBox)
    assert field.itemData(field.currentIndex()) == "global"


SAMPLING_TIP = "Interpolate between neighbouring pixels."
SAMPLING_REFUSAL = "Blends indices."


def _decorated_sampling_option(**metadata) -> ChoiceOption:
    return ChoiceOption(
        "sampling", "Sampling", (("nearest", "Nearest"), ("bilinear", "Bilinear")),
        "nearest", **metadata,
    )


def test_choice_metadata_is_optional_and_hashable():
    plain = _decorated_sampling_option()
    decorated = _decorated_sampling_option(
        icons=(("bilinear", "value-reset"),), tips=(("bilinear", SAMPLING_TIP),),
    )
    assert plain.icons == plain.tips == ()
    assert decorated.icon_for("bilinear") == "value-reset"
    assert decorated.tip_for("bilinear") == SAMPLING_TIP
    for value in ("nearest", "not a choice"):
        assert decorated.icon_for(value) == decorated.tip_for(value) == ""
    assert {decorated: "hashable"}[decorated] == "hashable"


@pytest.mark.parametrize(
    ("field", "pair", "message"),
    [
        ("icons", ("missing", "value-reset"), "unknown choice 'missing'"),
        ("tips", ("missing", SAMPLING_TIP), "unknown choice 'missing'"),
        ("icons", ("bilinear", "unregistered-icon"), "unknown icon 'unregistered-icon'"),
    ],
)
def test_choice_metadata_rejects_unknown_values_and_icons(field, pair, message):
    with pytest.raises(ValueError, match=message):
        _decorated_sampling_option(**{field: (pair,)})


class _SamplingTool(Tool):
    name = "sampling_test"
    title = "Sampling test"

    def options_schema(self):
        return (_decorated_sampling_option(
            icons=(("bilinear", "value-reset"),), tips=(("bilinear", SAMPLING_TIP),),
        ),)

    def option_state(self, name, document=None):
        disabled = (("bilinear", SAMPLING_REFUSAL),) if document is not None else ()
        return OptionState(True, self.option(name), disabled_choices=disabled)


@pytest.fixture
def sampling_strip(qapp):
    window = QMainWindow()
    strip = ToolOptionsStrip(window)
    window.addToolBar(strip)
    yield window, strip
    window.close()
    window.deleteLater()


def test_the_strip_popup_has_the_choice_icon_label_and_tooltip(qapp, sampling_strip):
    window, strip = sampling_strip
    strip.set_tool(_SamplingTool())
    field = strip.fields["sampling"]
    row = field.findData("bilinear")
    assert field.itemText(row) == "Bilinear"
    assert not field.itemIcon(row).isNull()
    size = field.iconSize()
    assert field.itemIcon(row).pixmap(size).toImage() == icons.icon("value-reset").pixmap(
        size
    ).toImage()
    assert field.itemData(row, Qt.ToolTipRole) == SAMPLING_TIP
    assert field.itemIcon(field.findData("nearest")).isNull()

    # Deliver the real help event to the visible popup's viewport rather than
    # assuming the delegate shows whatever is stored in ToolTipRole.
    window.show()
    field.showPopup()
    try:
        qapp.processEvents()
        view = field.view()
        assert view.isVisible()
        point = view.visualRect(view.model().index(row, 0)).center()
        assert view.indexAt(point).row() == row
        viewport = view.viewport()
        event = QHelpEvent(QEvent.ToolTip, point, viewport.mapToGlobal(point))
        qapp.sendEvent(viewport, event)
        assert QToolTip.isVisible()
        assert QToolTip.text() == SAMPLING_TIP
    finally:
        field.hidePopup()
        QToolTip.hideText()


@pytest.fixture
def shape_combo(qapp, sampling_strip):
    apply_theme(qapp, "light")
    option = next(opt for opt in ShapesTool().options_schema() if opt.name == "shape")
    combo = field_for_option(option, "rectangle", lambda value: None)
    window, _ = sampling_strip
    window.setCentralWidget(combo)
    window.show()
    qapp.processEvents()
    return window, combo


def test_existing_shape_combo_renders_each_face_after_a_backdrop_only_change(qapp, shape_combo):
    _, combo = shape_combo
    view = combo.view()
    palette = combo.palette()
    for role in (QPalette.ButtonText, QPalette.Text, QPalette.HighlightedText):
        palette.setColor(role, QColor("black"))
    dark, light = QColor("#202020"), QColor("#ececec")
    sizes = combo.iconSize()
    middle = sizes.width() // 2
    row = combo.model().index(combo.findData("rectangle"), 0)
    alternate = combo.model().index(combo.findData("ellipse"), 0)
    faces = ((light, light, dark), (dark, light, light), (light, dark, dark), (light, light, dark))
    outputs = []
    combo.showPopup()
    try:
        for button, base, highlight in faces:
            for role, face in (
                (QPalette.Button, button),
                (QPalette.Base, base),
                (QPalette.Highlight, highlight),
            ):
                palette.setColor(role, face)
            # Match the app's widget-level palette delivery while the popup stays open.
            for widget in (combo, view, view.viewport()):
                widget.setPalette(palette)
            qapp.processEvents()
            assert view.isVisible()
            closed = combo.itemIcon(row.row()).pixmap(sizes).toImage()
            assert themes.contrast_ratio(closed.pixelColor(middle, 1), button) >= 3
            edges = []
            for focused, face in ((row, highlight), (alternate, base)):
                view.setCurrentIndex(focused)
                qapp.processEvents()
                rect = view.visualRect(row)
                image = view.viewport().grab().toImage()
                y = rect.y() + (rect.height() - sizes.height()) // 2 + 1
                assert image.pixelColor(1, y).rgb() == face.rgb()
                # The centre of the upper rim sits inside the leading icon slot, before the label.
                edge = image.pixelColor(rect.x() + 3 + middle, y)
                assert themes.contrast_ratio(edge, face) >= 3
                edges.append(edge.rgb())
            outputs.append((closed, edges))
    finally:
        combo.hidePopup()
    assert outputs[0] == outputs[-1] and outputs[0] != outputs[1]


def test_closed_shape_combo_uses_the_face_fusion_actually_paints(shape_combo):
    _, combo = shape_combo
    palette = combo.palette()
    face, ink = QColor("#505050"), QColor("#a2a2a2")
    palette.setColor(QPalette.Button, face)
    palette.setColor(QPalette.ButtonText, ink)
    combo.setPalette(palette)
    option = QStyleOptionComboBox()
    combo.initStyleOption(option)
    field = combo.style().subControlRect(
        QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, combo
    )
    x = field.x() + 2 + option.iconSize.width() // 2
    y = field.y() + (field.height() - option.iconSize.height()) // 2 + 1
    edge = combo.grab().toImage().pixelColor(x, y)
    blank = QPixmap(option.iconSize)
    blank.fill(Qt.transparent)
    combo.setItemIcon(combo.currentIndex(), QIcon(blank))
    behind = combo.grab().toImage().pixelColor(x, y)
    assert themes.contrast_ratio(ink, face) >= 3 > themes.contrast_ratio(ink, behind)
    assert themes.contrast_ratio(edge, behind) >= 3


def test_closed_shape_combo_reissues_its_icon_when_the_window_activates(qapp, shape_combo):
    window, combo = shape_combo
    palette = combo.palette()
    palette.setColor(QPalette.ButtonText, QColor("black"))
    palette.setColor(QPalette.Active, QPalette.Button, QColor("#ececec"))
    palette.setColor(QPalette.Inactive, QPalette.Button, QColor("#202020"))
    combo.setPalette(palette)
    other = QMainWindow()
    other.show()
    qapp.processEvents()
    try:
        images = []
        for active in (window, other, window):
            qapp.setActiveWindow(active)
            qapp.processEvents()
            assert combo.isActiveWindow() == (active is window)
            images.append(combo.itemIcon(combo.currentIndex()).pixmap(combo.iconSize()).toImage())
        assert images[0] == images[2] and images[0] != images[1]
    finally:
        other.close()
        other.deleteLater()


def test_a_selected_choice_keeps_its_resolved_pixels_and_still_has_qt_disabled(qapp):
    apply_theme(qapp, "light")
    provider = icons.DrawnIconProvider()
    face, ink = QColor("#308cc6"), QColor("white")
    icon = provider.surface_icon("shape-rectangle", face, ink=ink, selected=True)
    normal = icon.pixmap(16, 16)
    selected = icon.pixmap(16, 16, QIcon.Selected)
    # White reads as text on this row but its antialiased 16 px edge does not.
    expected = icon_art.paint_icon("shape-rectangle", 16, QColor("black")).toImage()
    assert selected.toImage() == normal.toImage() == expected
    disabled = icon.pixmap(16, 16, QIcon.Disabled).toImage()
    assert disabled == QIcon(normal).pixmap(16, 16, QIcon.Disabled).toImage()
    assert disabled != expected


def test_a_choice_tip_returns_after_the_strip_clears_a_refusal(sampling_strip):
    _, strip = sampling_strip
    strip.set_document(object())  # The stub refuses bilinear while a document is open.
    tool = _SamplingTool()
    strip.set_tool(tool)
    field = strip.fields["sampling"]
    item = field.model().item(field.findData("bilinear"))
    assert field.isEnabled()
    assert not item.isEnabled()
    assert item.toolTip() == SAMPLING_REFUSAL
    edits = []
    strip.option_changed.connect(lambda: edits.append(tool.option("sampling")))

    strip.set_document(None)

    assert strip.fields["sampling"] is field
    assert item.isEnabled()
    assert item.toolTip() == SAMPLING_TIP
    assert edits == []


def _sampling_combo() -> OptionComboBox:
    option = ChoiceOption(
        "sampling",
        "Sampling",
        (("nearest", "Nearest"), ("bilinear", "Bilinear"), ("bicubic", "Bicubic")),
        "nearest",
    )
    return field_for_option(option, "nearest", lambda value: None)


def test_set_disabled_choices_greys_the_named_items_and_a_second_call_restores_them(qapp):
    """The re-enable pass matters because the tool strip keeps its widgets
    across a document switch: disable-only would leave the greying stuck."""
    field = _sampling_combo()
    model = field.model()
    field.set_disabled_choices(
        (("bilinear", "Blends indices."), ("bicubic", "Also blends indices."))
    )
    assert model.item(field.findData("nearest")).isEnabled()
    assert model.item(field.findData("nearest")).toolTip() == ""
    assert not model.item(field.findData("bilinear")).isEnabled()
    assert model.item(field.findData("bilinear")).toolTip() == "Blends indices."
    assert not model.item(field.findData("bicubic")).isEnabled()
    assert model.item(field.findData("bicubic")).toolTip() == "Also blends indices."

    field.set_disabled_choices(())
    for index in range(field.count()):
        assert model.item(index).isEnabled()
        assert model.item(index).toolTip() == ""


def test_field_for_option_greys_a_combo_choice_through_disabled_choices(qapp):
    option = ChoiceOption(
        "match", "Match", (("contiguous", "Contiguous"), ("global", "Global")), "contiguous"
    )
    field = field_for_option(
        option, "contiguous", lambda value: None, disabled_choices=(("global", "Not here."),)
    )
    model = field.model()
    assert field.isEnabled()
    assert model.item(field.findData("contiguous")).isEnabled()
    assert not model.item(field.findData("global")).isEnabled()
    assert model.item(field.findData("global")).toolTip() == "Not here."


def test_disabling_the_current_choice_keeps_it_shown(qapp):
    """Which value shows is the tool's `option_state` answer, not the greying's:
    the combo does not jump to another entry on its own."""
    field = _sampling_combo()
    field.show_value("bilinear")
    field.set_disabled_choices((("bilinear", "Blends indices."),))
    assert field.itemData(field.currentIndex()) == "bilinear"


def hover_popup_choice(qapp, combo, choice):
    """Move within the real popup without relying on offscreen cursor routing."""
    view = combo.view()
    assert view.isVisible()
    index = combo.model().index(combo.findData(choice), combo.modelColumn(), combo.rootModelIndex())
    point = view.visualRect(index).center()
    assert view.indexAt(point) == index
    viewport = view.viewport()
    qapp.sendEvent(viewport, QMouseEvent(
        QEvent.MouseMove, point, viewport.mapToGlobal(point),
        Qt.NoButton, Qt.NoButton, Qt.NoModifier,
    ))
    return point


def hover_refused_choice(qapp, combo, highlighted, refused):
    hover_popup_choice(qapp, combo, highlighted)
    point = hover_popup_choice(qapp, combo, refused)
    view = combo.view()
    assert combo.currentData() != highlighted
    assert view.currentIndex().data(Qt.UserRole) == highlighted
    assert not view.indexAt(point).flags() & Qt.ItemIsEnabled
    return point


@pytest.mark.parametrize("show_tip", [False, True], ids=["no-tooltip", "tooltip"])
def test_disabled_popup_release_does_not_activate_the_previous_row(qapp, show_tip):
    edits, activations = [], []
    option = ChoiceOption(
        "edge", "Edge", (("clamp", "Clamp"), ("mirror", "Mirror"),
                         ("transparent", "Transparent")), "clamp",
    )
    reason = "This palette has no transparent entry."
    combo = field_for_option(option, "clamp", edits.append,
                             disabled_choices=(("transparent", reason),))
    combo.activated.connect(activations.append)
    combo.show()
    try:
        combo.showPopup()
        qapp.processEvents()
        view = combo.view()
        viewport = view.viewport()
        point = hover_refused_choice(qapp, combo, "mirror", "transparent")
        if show_tip:
            qapp.sendEvent(viewport, QHelpEvent(QEvent.ToolTip, point, viewport.mapToGlobal(point)))
            assert QToolTip.isVisible()
            assert QToolTip.text() == reason
        QTest.mouseClick(viewport, Qt.LeftButton, pos=point)
        assert activations == edits == []
        assert combo.currentData() == "clamp"
        assert view.isVisible()

        QToolTip.hideText()
        QTest.keyClick(view, Qt.Key_Escape)
        assert not view.isVisible()
        assert activations == edits == []
        assert combo.currentData() == "clamp"

        combo.showPopup()
        QTest.keyClick(view, Qt.Key_Down)
        QTest.keyClick(view, Qt.Key_Down)  # Skip disabled Transparent.
        QTest.keyClick(view, Qt.Key_Return)
        assert not view.isVisible()
        assert combo.currentData() == "mirror"
        assert edits == ["mirror"] and activations == [1]

        combo.showPopup()
        combo.set_disabled_choices(())
        point = hover_popup_choice(qapp, combo, "transparent")
        QTest.mouseClick(viewport, Qt.LeftButton, pos=point)
        assert not view.isVisible()
        assert combo.currentData() == "transparent"
        assert edits == ["mirror", "transparent"] and activations == [1, 2]
    finally:
        combo.hidePopup()
        QToolTip.hideText()
        combo.close()
        combo.deleteLater()


def test_editing_a_spin_box_calls_on_change(qapp):
    seen = []
    option = IntOption("width", "Width", 1, 9, 3)
    field = field_for_option(option, 3, seen.append)
    field.setValue(7)
    assert seen == [7]


def test_editing_a_combo_calls_on_change_with_the_item_data(qapp):
    seen = []
    option = ChoiceOption(
        "match", "Match", (("contiguous", "Contiguous"), ("global", "Global")), "contiguous"
    )
    field = field_for_option(option, "contiguous", seen.append)
    field.setCurrentIndex(1)
    assert seen == ["global"]


def test_an_unbuilt_option_is_disabled_and_never_connected(qapp):
    seen = []
    option = IntOption(
        "depth", "Depth", 0, 4, 2, unbuilt_reason="not built: no reason"
    )
    field = field_for_option(option, 2, seen.append)
    assert field.isEnabled() is False
    assert field.toolTip() == "not built: no reason"
    assert field.statusTip() == "not built: no reason"
    field.setValue(4)
    assert seen == []


def test_an_unbuilt_choice_option_is_disabled_and_never_connected(qapp):
    seen = []
    option = ChoiceOption(
        "mode", "Mode", (("a", "A"), ("b", "B")), "a", unbuilt_reason="not built"
    )
    field = field_for_option(option, "a", seen.append)
    assert field.isEnabled() is False
    field.setCurrentIndex(1)
    assert seen == []


def test_a_spin_box_declines_a_bare_letter_shortcut_override(qapp):
    """Measured, not assumed: a plain `QSpinBox` claims unmodified letters
    through `ShortcutOverride` and swallows them, so the underlying tool key
    silently does nothing while a numeric field has focus."""
    option = IntOption("radius", "Radius", 1, 9, 3)
    field = field_for_option(option, 3, lambda value: None)
    event = _shortcut_override_event(Qt.Key_P)
    accepted = field.event(event)
    assert accepted is True
    assert event.isAccepted() is False


@pytest.mark.parametrize("spin_class", [OptionSpinBox, OptionDoubleSpinBox])
@pytest.mark.parametrize("key", [Qt.Key_Return, Qt.Key_Enter])
@pytest.mark.parametrize("modifiers", [Qt.NoModifier, Qt.KeypadModifier])
def test_a_spin_box_claims_enter_to_commit_its_value(qapp, spin_class, key, modifiers):
    field = spin_class()
    event = QKeyEvent(QEvent.ShortcutOverride, key, modifiers, "")
    event.ignore()

    assert field.event(event) is True
    assert event.isAccepted() is True


def test_a_combo_declines_a_bare_letter_shortcut_override(qapp):
    option = ChoiceOption("mode", "Mode", (("a", "A"), ("b", "B")), "a")
    field = field_for_option(option, "a", lambda value: None)
    event = _shortcut_override_event(Qt.Key_P)
    accepted = field.event(event)
    assert accepted is True
    assert event.isAccepted() is False


def test_a_spin_box_still_takes_a_modified_shortcut_override(qapp):
    """The refusal is scoped to bare letters: `Ctrl+A` and the rest of the
    box's own editing keys are left to the base widget rather than force-
    ignored, since the override guard only matches `Qt.NoModifier`."""
    option = IntOption("radius", "Radius", 1, 9, 3)
    field = field_for_option(option, 3, lambda value: None)
    event = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_A, Qt.ControlModifier, "")
    # A modified key never matches the guard's `event.modifiers() ==
    # Qt.NoModifier` clause, so `event()` falls through to `QSpinBox`'s own
    # handling instead of the early `return True`.
    field.event(event)


def test_a_combo_is_sized_to_its_longest_label_not_capped(qapp):
    """The not-capped-width behaviour, asserted directly on the widget this
    time rather than only through `ToolOptionsStrip`."""
    option = ChoiceOption(
        "match",
        "Match",
        (("contiguous", "Contiguous"), ("g", "G")),
        "contiguous",
    )
    field = field_for_option(option, "contiguous", lambda value: None)
    assert field.sizeAdjustPolicy() == QComboBox.AdjustToContents
    longest = "Contiguous"
    needed = field.fontMetrics().horizontalAdvance(longest)
    assert field.sizeHint().width() > needed


# ----------------------------------------------------------------------
# IndexOption
# ----------------------------------------------------------------------


def test_field_for_an_index_option_is_a_spin_box_showing_the_value(qapp):
    """Structurally the same rendering as `IntOption`: the two share the
    spin-box branch, so there is no separate widget class to assert on."""
    option = IndexOption("shadow_index", "Shadow index", 0, 15, 0)
    field = field_for_option(option, 5, lambda value: None)
    assert isinstance(field, OptionSpinBox)
    assert field.value() == 5
    assert field.minimum() == 0
    assert field.maximum() == 15


def test_editing_an_index_spin_box_calls_on_change(qapp):
    seen = []
    option = IndexOption("shadow_index", "Shadow index", 0, 15, 0)
    field = field_for_option(option, 0, seen.append)
    field.setValue(9)
    assert seen == [9]


def test_an_unbuilt_index_option_is_disabled_and_never_connected(qapp):
    seen = []
    option = IndexOption(
        "shadow_index", "Shadow index", 0, 15, 0, unbuilt_reason="no palette open"
    )
    field = field_for_option(option, 0, seen.append)
    assert field.isEnabled() is False
    assert field.toolTip() == "no palette open"
    field.setValue(9)
    assert seen == []


# ----------------------------------------------------------------------
# ColourOption
# ----------------------------------------------------------------------


def test_field_for_a_colour_option_is_a_colour_button_showing_the_value(qapp):
    option = ColourOption("shadow_colour", "Shadow colour", (0, 0, 0, 255))
    field = field_for_option(option, (10, 20, 30, 255), lambda value: None)
    assert isinstance(field, OptionColourButton)
    assert isinstance(field, QPushButton)
    assert field._value == (10, 20, 30, 255)


def test_choosing_a_colour_calls_on_change(qapp):
    """Drives the picker through its own `show_value`/emit path rather than
    through `QColorDialog`'s modal, which cannot be driven headlessly."""
    seen = []
    option = ColourOption("shadow_colour", "Shadow colour", (0, 0, 0, 255))
    field = field_for_option(option, (0, 0, 0, 255), seen.append)
    field.show_value((200, 100, 50, 128))
    field.colour_changed.emit(field._value)
    assert seen == [(200, 100, 50, 128)]


def test_the_colour_buttons_stylesheet_is_scoped_to_its_own_class(qapp):
    """An unscoped `background-color:` rule cascades to descendant widgets,
    and `QColorDialog` is parented to this button for window stacking: a
    bare property list would leak the swatch's own colour into the picker's
    background. A `QPushButton { ... }` selector applies only to matching
    widgets, not their children."""
    option = ColourOption("shadow_colour", "Shadow colour", (0, 0, 0, 255))
    field = field_for_option(option, (10, 20, 30, 255), lambda value: None)
    assert field.styleSheet().strip().startswith("QPushButton {")


def test_choosing_a_colour_does_not_parent_the_dialog_to_the_styled_button(qapp, monkeypatch):
    """Belt-and-braces alongside the scoped stylesheet above: even if a
    future style rule stopped being scoped, parenting the picker to a
    widget with no stylesheet of its own would still be safe.

    Embeds the button in a container first: a standalone, parent-less
    widget is its own `.window()`, which would make this control pass
    whether or not `_choose` still parented to `self` - the real
    `OperationDialog` always embeds the button this way, so the test needs
    to too."""
    from PyQt5.QtWidgets import QWidget

    seen_parents = []

    def fake_get_colour(initial, parent, title, options):
        seen_parents.append(parent)
        return QColor()  # invalid: `_choose` treats this as cancelled

    monkeypatch.setattr(
        "daubed.ui.option_fields.QColorDialog.getColor", staticmethod(fake_get_colour)
    )
    option = ColourOption("shadow_colour", "Shadow colour", (0, 0, 0, 255))
    field = field_for_option(option, (10, 20, 30, 255), lambda value: None)
    container = QWidget()
    field.setParent(container)
    field._choose()
    assert seen_parents == [container]
    assert seen_parents[0] is not field
    container.deleteLater()


def test_an_unbuilt_colour_option_is_disabled_and_never_connected(qapp):
    seen = []
    option = ColourOption(
        "shadow_colour", "Shadow colour", (0, 0, 0, 255), unbuilt_reason="indexed document"
    )
    field = field_for_option(option, (0, 0, 0, 255), seen.append)
    assert field.isEnabled() is False
    assert field.toolTip() == "indexed document"
    field.show_value((1, 2, 3, 4))
    field.colour_changed.emit(field._value)
    assert seen == []


def _tinted(image, channel: int) -> int:
    """How many pixels of `image` lean clearly toward one channel (0 red,
    1 green). The style shades a stylesheet fill into a bevel, so the face
    is a spread of tints rather than one exact colour."""
    count = 0
    for y in range(image.height()):
        for x in range(image.width()):
            rgb = image.pixelColor(x, y).getRgb()[:3]
            others = [value for index, value in enumerate(rgb) if index != channel]
            count += rgb[channel] - max(others) > 40
    return count


SWATCH = QColor(200, 30, 30)
RED = 0


def _swatch_button(qapp, parent=None):
    option = ColourOption("shadow_colour", "Shadow colour", (0, 0, 0, 255))
    field = field_for_option(option, SWATCH.getRgb(), lambda value: None)
    field.setParent(parent)
    field.resize(90, 28)
    (parent or field).show()
    qapp.processEvents()
    return field


def test_a_disabled_colour_button_paints_the_window_colour_not_its_swatch(qapp):
    """A stylesheet background overrides the disabled palette, so without
    the `changeEvent` restyle a disabled swatch paints exactly as a live one.
    Re-enabled, the swatch comes back."""
    field = _swatch_button(qapp)
    try:
        enabled = field.grab().toImage()
        field.setEnabled(False)
        qapp.processEvents()
        disabled = field.grab().toImage()
        window = field.palette().color(QPalette.Window)
        half = enabled.width() * enabled.height() // 2

        assert _tinted(enabled, RED) > half
        assert _tinted(disabled, RED) == 0
        assert _distance_from_window(disabled, window) < 0.5 * _distance_from_window(
            enabled, window
        )

        field.setEnabled(True)
        qapp.processEvents()
        assert _tinted(field.grab().toImage(), RED) == _tinted(enabled, RED)
    finally:
        field.deleteLater()


def test_a_disabled_colour_button_follows_a_live_theme_switch(qapp):
    """Measured: a `palette(window)` fill does not repaint on its own after a
    theme switch, so the restyle runs from `PaletteChange` too. There
    `setStyleSheet` delivers another `PaletteChange`, which unguarded is a
    `RecursionError` rather than a failure. Inside a window, as every real
    button is: only a top-level widget is sure to see an app palette change."""
    from daubed.ui.theme import apply_palette, apply_theme

    apply_theme(qapp, "light")
    owner = QMainWindow()
    owner.resize(200, 80)
    field = _swatch_button(qapp, owner)
    try:
        field.setEnabled(False)
        qapp.processEvents()
        light = field.grab().toImage()
        apply_palette(qapp, "dark")
        qapp.processEvents()
        dark = field.grab().toImage()
        window = qapp.palette().color(QPalette.Window)
        assert _distance_from_window(dark, window) < 0.5 * _distance_from_window(
            light, window
        )
        assert _tinted(dark, RED) == 0
    finally:
        owner.close()
        owner.deleteLater()


def test_a_colour_picker_opened_inside_a_popup_belongs_to_the_popups_owner(
    qapp, monkeypatch
):
    """A popup closes as soon as a dialog shows, so a picker parented to the
    options strip's group menu would hang off a hidden window."""
    from PyQt5.QtWidgets import QMenu, QWidget, QWidgetAction

    seen_parents = []

    def fake_get_colour(initial, parent, title, options):
        seen_parents.append(parent)
        return QColor(1, 2, 3, 4)

    monkeypatch.setattr(
        "daubed.ui.option_fields.QColorDialog.getColor", staticmethod(fake_get_colour)
    )
    owner = QMainWindow()
    holder = QWidget(owner)
    menu = QMenu(holder)
    seen = []
    option = ColourOption("shadow_colour", "Shadow colour", (0, 0, 0, 255))
    field = field_for_option(option, (10, 20, 30, 255), seen.append)
    action = QWidgetAction(menu)
    action.setDefaultWidget(field)
    menu.addAction(action)
    try:
        assert field.window() is menu
        field.click()
        assert seen_parents == [owner]
        assert seen == [(1, 2, 3, 4)]
    finally:
        owner.deleteLater()


# ----------------------------------------------------------------------
# BoolOption
# ----------------------------------------------------------------------


def test_field_for_a_bool_option_is_a_checkbox_showing_the_value(qapp):
    option = BoolOption("linked", "Linked", True)
    field = field_for_option(option, True, lambda value: None)
    assert isinstance(field, OptionCheckBox)
    assert isinstance(field, QCheckBox)
    assert field.isChecked() is True


def test_toggling_a_checkbox_calls_on_change(qapp):
    seen = []
    option = BoolOption("linked", "Linked", True)
    field = field_for_option(option, True, seen.append)
    field.setChecked(False)
    assert seen == [False]


def test_an_unbuilt_bool_option_is_disabled_and_never_connected(qapp):
    seen = []
    option = BoolOption("linked", "Linked", True, unbuilt_reason="not built yet")
    field = field_for_option(option, True, seen.append)
    assert field.isEnabled() is False
    assert field.toolTip() == "not built yet"
    field.setChecked(False)
    assert seen == []


# ----------------------------------------------------------------------
# OptionSliderField / allow_slider dispatch
# ----------------------------------------------------------------------


def _slider_option(**overrides) -> IntOption:
    fields = dict(
        name="hue", label="Hue", minimum=-180, maximum=180, default=0,
        slider=True, gradient="hue-delta",
    )
    fields.update(overrides)
    return IntOption(**fields)


def test_a_slider_option_is_still_a_plain_spin_box_without_allow_slider(qapp):
    """The flag alone is not enough: a caller must also opt in with
    `allow_slider=True`, which `ToolOptionsStrip._field_for` never does."""
    option = _slider_option()
    field = field_for_option(option, 0, lambda value: None)
    assert isinstance(field, OptionSpinBox)


def test_field_for_a_slider_option_is_a_slider_field_when_allowed(qapp):
    option = _slider_option()
    field = field_for_option(option, 90, lambda value: None, allow_slider=True)
    assert isinstance(field, OptionSliderField)
    assert field.value() == 90
    assert field.spin.minimum() == -180
    assert field.slider.minimum() == -180


def test_dragging_the_slider_reports_one_change(qapp):
    """One user edit produces exactly one composite `valueChanged`, whichever
    half was touched."""
    seen = []
    option = _slider_option()
    field = field_for_option(option, 0, seen.append, allow_slider=True)
    field.slider.setValue(90)
    assert seen == [90]
    assert field.spin.value() == 90


def test_show_value_moves_both_halves_and_reports_nothing(qapp):
    option = _slider_option()
    seen = []
    field = field_for_option(option, 0, seen.append, allow_slider=True)
    field.show_value(90)
    assert field.spin.value() == 90
    assert field.slider.value() == 90
    assert seen == []


def _float_slider_option(**overrides) -> FloatOption:
    fields = dict(
        name="tint", label="Tint", minimum=-2.0, maximum=2.0, default=0.0,
        decimals=2, step=0.05, slider=True,
    )
    fields.update(overrides)
    return FloatOption(**fields)


def test_a_float_slider_option_needs_allow_slider(qapp):
    option = _float_slider_option()
    assert isinstance(field_for_option(option, 0.0, lambda v: None), OptionDoubleSpinBox)
    field = field_for_option(option, 0.5, lambda v: None, allow_slider=True)
    assert isinstance(field, OptionFloatSliderField)
    assert isinstance(field.spin, OptionDoubleSpinBox)
    assert field.value() == 0.5
    assert (field.slider.minimum(), field.slider.maximum()) == (-200, 200)
    assert (field.slider.singleStep(), field.slider.pageStep()) == (5, 50)
    assert field.spin.singleStep() == 0.05


def test_dragging_a_float_slider_reports_one_float_on_the_grid(qapp):
    seen = []
    field = field_for_option(_float_slider_option(), 0.0, seen.append, allow_slider=True)
    field.slider.setValue(-137)
    assert seen == [-1.37]
    assert isinstance(seen[0], float)
    assert field.spin.value() == -1.37


def test_editing_a_float_slider_spin_moves_the_slider_and_reports_once(qapp):
    seen = []
    field = field_for_option(_float_slider_option(), 0.0, seen.append, allow_slider=True)
    field.spin.setValue(1.25)
    assert seen == [1.25]
    assert field.slider.value() == 125


def test_a_float_slider_show_value_reports_nothing_and_clamps_both_halves(qapp):
    seen = []
    field = field_for_option(_float_slider_option(), 0.0, seen.append, allow_slider=True)
    field.show_value(0.7)
    assert (field.spin.value(), field.slider.value()) == (0.7, 70)
    field.show_value(9.0)
    assert (field.spin.value(), field.slider.value()) == (2.0, 200)
    field.slider.setValue(field.slider.minimum())
    assert seen == [-2.0]


def test_a_float_slider_tip_reaches_both_halves(qapp):
    option = _float_slider_option(unbuilt_reason="not built: no reason")
    field = field_for_option(option, 0.0, lambda v: None, allow_slider=True)
    assert not field.isEnabled()
    assert field.spin.toolTip() == field.slider.toolTip() == "not built: no reason"


def test_a_tip_reaches_the_spin_box_not_just_the_container(qapp):
    """The container-level assertion (`field.toolTip()`) reads the widget's
    own property back and passes whether or not a user hovering the spin box
    sees anything at all; `field.spin.toolTip()` is the assertion that
    actually catches a missing forward."""
    option = _slider_option(unbuilt_reason="not built: no reason")
    field = field_for_option(option, 0, lambda value: None, allow_slider=True)
    assert field.toolTip() == "not built: no reason"
    assert field.spin.toolTip() == "not built: no reason"


def test_a_disabled_slider_field_drops_its_gradient(qapp):
    option = _slider_option()
    field = field_for_option(option, 0, lambda value: None, allow_slider=True)
    original = field.slider.styleSheet()
    assert original != ""
    field.setEnabled(False)
    assert field.slider.styleSheet() == ""
    field.setEnabled(True)
    assert field.slider.styleSheet() == original


def test_the_slider_gradient_survives_a_live_theme_switch(qapp):
    """`apply_palette`'s own docstring says it never touches a style sheet;
    pin that a live Dark switch really leaves a slider's gradient groove
    alone, since the ramp is computed from a fixed reference colour, not
    from anything theme-dependent, and nothing should be reapplying or
    clearing it on a palette change."""
    from daubed.ui.theme import apply_palette

    option = _slider_option()
    field = field_for_option(option, 0, lambda value: None, allow_slider=True)
    before = field.slider.styleSheet()

    apply_palette(qapp, "dark")

    assert field.slider.styleSheet() == before
    apply_palette(qapp, "system")
    field.deleteLater()


#: A ramp unlike `hue-delta`'s, for the `set_gradient` tests below.
OTHER_STOPS = [(0, 0, 0), (40, 80, 120), (255, 255, 255)]


def test_set_gradient_on_an_enabled_field_repaints_the_groove(qapp):
    option = _slider_option()
    field = field_for_option(option, 0, lambda value: None, allow_slider=True)
    assert field.gradient_name == "hue-delta"
    field.set_gradient(OTHER_STOPS)
    assert field.slider.styleSheet() == slider_gradient_css(OTHER_STOPS)
    field.deleteLater()


def test_set_gradient_on_a_disabled_field_waits_for_re_enable(qapp):
    """A disabled groove stays native grey, and comes back showing the ramp
    computed while it was greyed, not the one it had before."""
    option = _slider_option()
    field = field_for_option(option, 0, lambda value: None, allow_slider=True)
    field.setEnabled(False)
    field.set_gradient(OTHER_STOPS)
    assert field.slider.styleSheet() == ""
    field.setEnabled(True)
    assert field.slider.styleSheet() == slider_gradient_css(OTHER_STOPS)
    field.deleteLater()


def test_set_gradient_with_an_identical_ramp_restyles_nothing(qapp, monkeypatch):
    option = _slider_option()
    field = field_for_option(option, 0, lambda value: None, allow_slider=True)
    calls = []
    monkeypatch.setattr(field.slider, "setStyleSheet", calls.append)
    field.set_gradient(ramp_stops("hue-delta", option.minimum, option.maximum))
    assert calls == []
    field.set_gradient(OTHER_STOPS)
    assert calls == [slider_gradient_css(OTHER_STOPS)]
    field.deleteLater()


def _distance_from_window(image, window) -> float:
    total = 0
    for y in range(image.height()):
        for x in range(image.width()):
            pixel = image.pixelColor(x, y)
            total += (
                abs(pixel.red() - window.red())
                + abs(pixel.green() - window.green())
                + abs(pixel.blue() - window.blue())
            )
    return total / (image.width() * image.height())


@pytest.mark.parametrize("theme", themes.NAMES[1:])
def test_a_disabled_slider_is_dimmed_as_a_whole_not_just_its_fill(qapp, theme):
    """At the minimum there is no fill, so plain Fusion paints a disabled
    slider pixel-identical to an enabled one: its handle and empty groove
    both come from a Button colour its standard palette never greys.
    `apply_theme` here for the reason `test_dock_grip` gives: it is the
    proxy's only install site, and another test may have replaced the style."""
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    field = OptionSliderField(0, 100)
    field.resize(300, 30)
    field.show()
    qapp.processEvents()
    try:
        enabled = field.slider.grab().toImage()
        field.setEnabled(False)
        qapp.processEvents()
        disabled = field.slider.grab().toImage()
        window = qapp.palette().color(QPalette.Window)

        assert disabled != enabled
        assert _distance_from_window(disabled, window) < 0.7 * _distance_from_window(
            enabled, window
        )
    finally:
        field.deleteLater()


def test_typing_a_value_moves_the_slider_once_on_commit_not_per_digit(qapp):
    """The positive control for `spin.setKeyboardTracking(False)`: with
    tracking on, each digit of a typed value would arrive as its own
    `valueChanged` and drag the slider across the groove mid-type."""
    seen = []
    option = _slider_option()
    field = field_for_option(option, 0, seen.append, allow_slider=True)
    field.show()
    field.spin.setFocus()
    field.spin.lineEdit().selectAll()
    QTest.keyClicks(field.spin, "-99")

    assert seen == []
    assert field.slider.value() == 0

    QTest.keyClick(field.spin, Qt.Key_Return)
    assert seen == [-99]
    assert field.slider.value() == -99
    field.deleteLater()


def test_the_spin_box_still_declines_a_bare_letter_shortcut_override_through_the_composite(qapp):
    option = _slider_option()
    field = field_for_option(option, 0, lambda value: None, allow_slider=True)
    event = _shortcut_override_event(Qt.Key_P)
    accepted = field.spin.event(event)
    assert accepted is True
    assert event.isAccepted() is False


def test_field_for_a_float_option_is_a_double_spin_box_that_keeps_the_fraction(qapp):
    """Without its own dispatch branch a `FloatOption` falls through to
    `_spin_for`. Measured on PyQt5 5.15: `QSpinBox.setRange` refuses a float
    outright, whole-valued or not, so that fall-through raises rather than
    silently rounding. The `2.35` assertion is kept anyway, since a binding
    that coerced instead would hand back an integer control that reads 2.
    """
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0)
    field = field_for_option(option, 2.35, lambda value: None)
    assert isinstance(field, OptionDoubleSpinBox)
    assert isinstance(field, QDoubleSpinBox)
    assert field.value() == 2.35
    assert field.minimum() == 0.1
    assert field.maximum() == 10.0
    assert field.decimals() == 2


def test_a_float_field_steps_by_its_smallest_representable_amount(qapp):
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, decimals=2)
    field = field_for_option(option, 1.0, lambda value: None)
    assert field.singleStep() == 0.01


def test_a_float_field_with_a_step_steps_by_it_on_the_same_grid(qapp):
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, decimals=2, step=0.1)
    field = field_for_option(option, 1.0, lambda value: None)
    assert field.singleStep() == 0.1
    assert field.decimals() == 2


def test_a_float_field_shows_its_suffix(qapp):
    option = FloatOption("scale", "Scale", 0.0, 8.0, 1.0, suffix="x")
    field = field_for_option(option, 1.0, lambda value: None)
    assert field.suffix() == "x"


def test_editing_a_float_field_calls_on_change(qapp):
    seen = []
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0)
    field = field_for_option(option, 1.0, seen.append)
    field.setValue(2.5)
    assert seen == [2.5]


def test_typing_into_a_float_field_reports_once_on_commit_not_per_digit(qapp):
    """`setKeyboardTracking(False)`: otherwise "1.25" walks a live preview
    through 1, then 1.2, then 1.25."""
    seen = []
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0)
    field = field_for_option(option, 1.0, seen.append)
    field.show()
    field.setFocus()
    field.lineEdit().selectAll()
    QTest.keyClicks(field, "2.75")
    assert seen == []
    QTest.keyClick(field, Qt.Key_Return)
    assert seen == [2.75]
    field.deleteLater()


def test_show_value_on_a_float_field_reports_nothing(qapp):
    seen = []
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0)
    field = field_for_option(option, 1.0, seen.append)
    field.show_value(3.5)
    assert field.value() == 3.5
    assert seen == []


def test_an_unbuilt_float_option_is_disabled_and_never_connected(qapp):
    seen = []
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0, unbuilt_reason="not built")
    field = field_for_option(option, 1.0, seen.append)
    assert field.isEnabled() is False
    assert field.toolTip() == "not built"
    assert field.statusTip() == "not built"
    field.setValue(4.0)
    assert seen == []


def test_a_float_field_declines_a_bare_letter_shortcut_override(qapp):
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0)
    field = field_for_option(option, 1.0, lambda value: None)
    event = _shortcut_override_event(Qt.Key_P)
    accepted = field.event(event)
    assert accepted is True
    assert event.isAccepted() is False


def test_a_float_field_still_takes_a_modified_shortcut_override(qapp):
    option = FloatOption("gamma", "Gamma", 0.1, 10.0, 1.0)
    field = field_for_option(option, 1.0, lambda value: None)
    event = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_A, Qt.ControlModifier, "")
    field.event(event)


# ----------------------------------------------------------------------
# The per-control reset button and its row
# ----------------------------------------------------------------------


def test_only_a_built_number_has_a_value_reset():
    assert has_value_reset(IntOption("a", "A", 0, 9, 1))
    assert has_value_reset(IntOption("a", "A", 0, 9, 1, slider=True))
    assert has_value_reset(FloatOption("g", "G", 0.1, 9.0, 1.0))
    assert has_value_reset(IndexOption("i", "I", 0, 255, 0))
    assert not has_value_reset(IntOption("a", "A", 0, 9, 1, unbuilt_reason="not built"))
    assert not has_value_reset(BoolOption("b", "B", True))
    assert not has_value_reset(ChoiceOption("c", "C", (("x", "X"),), "x"))
    assert not has_value_reset(ColourOption("k", "K", (0, 0, 0, 255)))
    assert not has_value_reset(_curve_option())


def test_a_value_is_formatted_with_its_decimals_and_unit():
    assert format_value(FloatOption("g", "G", 0.1, 9.0, 1.0, decimals=2), 1.0) == "1.00"
    assert format_value(FloatOption("r", "R", 0.0, 9.0, 0.5, decimals=1, suffix=" px"), 2) == (
        "2.0 px"
    )
    assert format_value(IntOption("h", "H", -180, 180, 0, suffix=" deg"), 0) == "0 deg"
    assert format_value(IndexOption("i", "I", 0, 255, 255), 7) == "7"


def test_field_for_option_builds_no_reset_button_of_its_own(qapp):
    """The row is opt-in per surface: the tool strip and every other caller of
    the factory keep a bare field."""
    for option in (
        IntOption("a", "A", 0, 9, 1),
        IntOption("s", "S", 0, 9, 1, slider=True),
        FloatOption("g", "G", 0.1, 9.0, 1.0),
    ):
        field = field_for_option(option, option.default, lambda value: None, allow_slider=True)
        assert not isinstance(field, ValueResetRow)
        assert field.findChildren(ValueResetButton) == []


def _reset_row(field=None):
    calls = []
    field = field or field_for_option(IntOption("a", "A", 0, 9, 1), 4, lambda value: None)
    button = ValueResetButton(lambda: calls.append("reset"))
    return ValueResetRow(field, button), calls


def test_the_row_keeps_the_field_and_hands_it_the_focus(qapp):
    field = field_for_option(IntOption("a", "A", 0, 9, 1), 4, lambda value: None)
    row, _calls = _reset_row(field)
    assert row.field is field and field.parentWidget() is row
    assert row.focusProxy() is field
    assert row.sizePolicy().horizontalPolicy() == field.sizePolicy().horizontalPolicy()
    assert row.layout().indexOf(field) < row.layout().indexOf(row.button)


def test_the_reset_button_is_compact_icon_only_and_tab_focused(qapp):
    """Tab reaches it; a click does not take the focus, so a spin box's
    uncommitted text is not committed by focus loss first."""
    row, _calls = _reset_row()
    button = row.button
    assert button.text() == ""
    assert not button.icon().isNull()
    assert button.iconSize().width() == RESET_ICON_SIZE
    assert button.focusPolicy() == Qt.TabFocus
    assert button.styleSheet() == ""


def test_describe_names_the_button_and_adds_a_refusal_to_its_tips(qapp):
    row, _calls = _reset_row()
    button = row.button
    button.describe("Reset A to default (1)")
    assert button.accessibleName() == "Reset A to default (1)"
    assert button.statusTip() == "Reset A to default (1)"
    assert button.toolTip() == option_tooltip(button.statusTip())
    button.describe("Reset A to default (1)", "Greyed for this document.")
    assert button.accessibleName() == "Reset A to default (1)"
    assert button.statusTip() == "Reset A to default (1). Greyed for this document."
    assert button.toolTip() == option_tooltip(button.statusTip())


def test_describe_escapes_markup_in_the_tooltip_only(qapp):
    row, _calls = _reset_row()
    button = row.button
    button.describe("Reset <b>A</b> to default (1)", "Needs <i>x</i>.")
    assert "&lt;b&gt;A&lt;/b&gt;" in button.toolTip()
    assert "&lt;i&gt;x&lt;/i&gt;" in button.toolTip()
    assert button.statusTip() == "Reset <b>A</b> to default (1). Needs <i>x</i>."


@pytest.mark.parametrize(
    ("key", "modifiers"),
    [(Qt.Key_Return, Qt.NoModifier), (Qt.Key_Enter, Qt.KeypadModifier), (Qt.Key_Space, None)],
    ids=["return", "keypad-enter", "space"],
)
def test_return_enter_and_space_press_the_reset_button(qapp, key, modifiers):
    row, calls = _reset_row()
    if modifiers is None:
        QTest.keyClick(row.button, key)
    else:
        QTest.keyClick(row.button, key, modifiers)
    assert calls == ["reset"]


@pytest.mark.parametrize(
    ("key", "modifiers"),
    [(Qt.Key_Return, Qt.NoModifier), (Qt.Key_Enter, Qt.KeypadModifier)],
    ids=["return", "keypad-enter"],
)
def test_the_reset_button_claims_enter_before_any_shortcut(qapp, key, modifiers):
    row, _calls = _reset_row()
    event = QKeyEvent(QEvent.ShortcutOverride, key, modifiers, "")
    assert row.button.event(event) is True
    assert event.isAccepted() is True


def _icon_ink_count(icon, ink) -> int:
    image = icon.pixmap(16, 16).toImage()
    return sum(
        1
        for y in range(image.height())
        for x in range(image.width())
        if image.pixelColor(x, y).alpha() == 255
        and image.pixelColor(x, y).rgb() == ink.rgb()
    )


def test_the_reset_icon_re_inks_on_a_live_palette_change(qapp):
    """Revert: drop the `PaletteChange` re-issue, and the button keeps the
    old theme's ink."""
    from daubed.ui import icon_art
    from daubed.ui.theme import apply_palette

    # `reset_theme_state` puts the palette back afterwards.
    apply_palette(qapp, "light")
    row, _calls = _reset_row()
    light = icon_art.ink_colour()
    assert _icon_ink_count(row.button.icon(), light) > 0
    apply_palette(qapp, "dark")
    dark = icon_art.ink_colour()
    assert dark.rgb() != light.rgb()
    assert _icon_ink_count(row.button.icon(), dark) > 0
    assert _icon_ink_count(row.button.icon(), light) == 0


def test_reset_ink_follows_the_flat_face_and_the_raised_hover_face(qapp):
    from PyQt5.QtGui import QColor, QIcon, QPalette
    from PyQt5.QtWidgets import QToolButton

    from daubed.ui.theme import apply_theme

    apply_theme(qapp, "light")
    row, calls = _reset_row()
    palette = row.palette()
    palette.setColor(QPalette.Window, QColor("#303030"))
    palette.setColor(QPalette.Button, QColor("#efefef"))
    palette.setColor(QPalette.ButtonText, QColor("black"))
    row.setPalette(palette)
    button = row.button
    button.setPalette(palette)
    row.show()
    qapp.processEvents()

    def sample(hovered, expected):
        button.setAttribute(Qt.WA_UnderMouse, hovered)
        image = button.grab().toImage()
        x0, y0 = (image.width() - 16) // 2, (image.height() - 16) // 2
        assert sum(image.pixelColor(x0 + x, y0 + y).rgb() == QColor(expected).rgb()
                   for x in range(16) for y in range(16)) >= 10
        return image

    rest = sample(False, "white")
    hover = sample(True, "black")
    assert rest == sample(False, "white") and rest != hover
    button.setFocus()
    QTest.keyPress(button, Qt.Key_Space)
    try:
        assert button.isDown()
        sample(False, "black")
    finally:
        QTest.keyRelease(button, Qt.Key_Space)
    assert not button.isDown() and calls == ["reset"]
    button.clearFocus()
    button.setEnabled(False)
    stock = QToolButton(row)
    stock.setAutoRaise(True)
    stock.setPalette(palette)
    stock.setIconSize(button.iconSize())
    stock.resize(button.size())
    stock.setIcon(QIcon(button.icon().pixmap(16, 16, QIcon.Normal)))
    stock.setEnabled(False)
    disabled = button.grab().toImage()
    assert disabled == stock.grab().toImage() and disabled != rest
    row.close()
    row.deleteLater()


def test_a_choice_icon_re_inks_on_a_live_palette_change(qapp, sampling_strip):
    from daubed.ui import icon_art
    from daubed.ui.theme import apply_palette, apply_theme

    previous = themes.active_name()
    _, strip = sampling_strip
    try:
        apply_theme(qapp, "light")
        strip.set_tool(_SamplingTool())
        field = strip.fields["sampling"]
        row = field.findData("bilinear")
        light = icon_art.ink_colour()
        assert _icon_ink_count(field.itemIcon(row), light) > 0

        apply_theme(qapp, "dark")
        dark = icon_art.ink_colour()
        assert dark.rgb() != light.rgb()
        assert _icon_ink_count(field.itemIcon(row), dark) > 0
        assert _icon_ink_count(field.itemIcon(row), light) == 0

        apply_theme(qapp, "light")
        assert _icon_ink_count(field.itemIcon(row), light) > 0
        assert _icon_ink_count(field.itemIcon(row), dark) == 0
    finally:
        apply_palette(qapp, previous)


# ----------------------------------------------------------------------
# CurveOption
# ----------------------------------------------------------------------


def _curve_option(**kwargs) -> CurveOption:
    return CurveOption(
        "curve",
        "Curve",
        {"mode": "rgb", "style": "spline", "channels": default_curves()},
        **kwargs,
    )


def test_field_for_a_curve_option_is_a_curve_field_showing_the_value(qapp):
    option = _curve_option()
    value = option.clamp({"mode": "hsv", "style": "line", "channels": {}})
    field = field_for_option(option, value, lambda new: None)
    assert isinstance(field, OptionCurveField)
    assert field.value()["mode"] == "hsv"
    assert field.value()["style"] == "line"


def test_a_curve_field_reports_an_edit_through_curve_changed(qapp):
    option = _curve_option()
    seen = []
    field = field_for_option(option, option.default, seen.append)
    field._channel.setCurrentIndex(field._channel.findData("red"))
    field._graph.points_changed.emit(((0, 0), (128, 200), (255, 255)))
    assert seen
    assert seen[-1]["channels"]["red"] == ((0, 0), (128, 200), (255, 255))


def test_show_value_on_a_curve_field_reports_nothing_back(qapp):
    option = _curve_option()
    seen = []
    field = field_for_option(option, option.default, seen.append)
    field.show_value(
        option.clamp(
            {"mode": "cmyk", "style": "line", "channels": {"cyan": [[0, 40], [255, 255]]}}
        )
    )
    assert seen == []
    assert field.value()["mode"] == "cmyk"


def test_a_mode_switch_never_reinterprets_another_mode_s_curve(qapp):
    """The whole reason the channels are keyed by name inside one value: a
    slot-keyed arrangement turns the Red curve into the Cyan curve here."""
    option = _curve_option()
    field = field_for_option(option, option.default, lambda new: None)
    field._channel.setCurrentIndex(field._channel.findData("red"))
    field._graph.points_changed.emit(((0, 0), (64, 10), (255, 255)))
    assert field.value()["channels"]["red"] == ((0, 0), (64, 10), (255, 255))

    field._mode.setCurrentIndex(field._mode.findData("cmyk"))
    assert field.value()["mode"] == "cmyk"
    assert field.value()["channels"]["cyan"] == IDENTITY
    assert field.value()["channels"]["red"] == ((0, 0), (64, 10), (255, 255))


def test_the_channel_list_follows_the_mode(qapp):
    option = _curve_option()
    field = field_for_option(option, option.default, lambda new: None)
    assert [field._channel.itemData(i) for i in range(field._channel.count())] == [
        "linked",
        "red",
        "green",
        "blue",
    ]
    assert field._channel.itemText(0) == "R+G+B"
    field._mode.setCurrentIndex(field._mode.findData("cmyk"))
    assert [field._channel.itemData(i) for i in range(field._channel.count())] == [
        "cyan",
        "magenta",
        "yellow",
        "key",
    ]
    for mode, first in (("hsv", "hue"), ("luminosity", "luminosity"), ("alpha", "alpha")):
        field._mode.setCurrentIndex(field._mode.findData(mode))
        channels = [field._channel.itemData(i) for i in range(field._channel.count())]
        assert "linked" not in channels, mode
        assert channels[0] == first, mode


def test_reset_clears_only_the_channel_on_show(qapp):
    option = _curve_option()
    field = field_for_option(option, option.default, lambda new: None)
    field._channel.setCurrentIndex(field._channel.findData("red"))
    field._graph.points_changed.emit(((0, 0), (64, 10), (255, 255)))
    field._channel.setCurrentIndex(field._channel.findData("green"))
    field._graph.points_changed.emit(((0, 0), (200, 40), (255, 255)))
    field._reset.click()
    assert field.value()["channels"]["green"] == IDENTITY
    assert field.value()["channels"]["red"] == ((0, 0), (64, 10), (255, 255))


def test_a_disabled_choice_greys_one_mode_and_leaves_the_rest(qapp):
    option = _curve_option()
    field = field_for_option(
        option,
        option.default,
        lambda new: None,
        disabled_choices=(("alpha", "Alpha is tRNS on an indexed document."),),
    )
    model = field._mode.model()
    alpha = field._mode.findData("alpha")
    assert not model.item(alpha).isEnabled()
    assert "tRNS" in model.item(alpha).toolTip()
    for mode in ("rgb", "luminosity", "hsv", "cmyk"):
        assert model.item(field._mode.findData(mode)).isEnabled()


def test_a_curve_field_does_not_claim_a_bare_tool_key(qapp):
    """Unlike the spin box and the combo box, and for `OptionCheckBox`'s
    reason: it is not a text-entry widget, so it never sees the override."""
    option = _curve_option()
    field = field_for_option(option, option.default, lambda new: None)
    event = _shortcut_override_event(Qt.Key_P)
    field.event(event)
    assert not event.isAccepted()


def test_an_unbuilt_curve_option_comes_back_disabled_and_unwired(qapp):
    option = _curve_option(unbuilt_reason="Not built yet.")
    seen = []
    field = field_for_option(option, option.default, seen.append)
    assert not field.isEnabled()
    assert field.toolTip() == "Not built yet."
    field._graph.points_changed.emit(((0, 0), (255, 255)))
    assert seen == []


# ----------------------------------------------------------------------
# The graph pane's editing rules
# ----------------------------------------------------------------------


def test_a_point_may_not_be_dragged_past_its_neighbour_in_x(qapp):
    """The positive control for dragging a curve point.

    A tone curve is a function: exactly one output per input. Two points
    sharing an x, or crossing, has no meaning for `np.interp` or for the
    spline, so a drag that runs past a neighbour has to stall against it.
    """
    graph = CurveGraph()
    graph.set_curve(((0, 0), (100, 50), (150, 90), (255, 255)), "line")
    graph._place(1, 240, 60)
    assert graph.points[1] == (149, 60)
    assert [x for x, _ in graph.points] == sorted(x for x, _ in graph.points)
    assert len({x for x, _ in graph.points}) == len(graph.points)

    graph._place(2, 0, 90)
    assert graph.points[2] == (150, 90)
    assert [x for x, _ in graph.points] == [0, 149, 150, 255]


def test_an_endpoint_keeps_its_x_however_far_it_is_dragged(qapp):
    graph = CurveGraph()
    graph.set_curve(IDENTITY, "line")
    graph._place(0, 200, 40)
    graph._place(1, 30, 100)
    assert graph.points == ((0, 40), (255, 100))


def test_a_point_s_y_is_clamped_to_the_range(qapp):
    graph = CurveGraph()
    graph.set_curve(((0, 0), (128, 128), (255, 255)), "line")
    graph._place(1, 128, 900)
    assert graph.points[1] == (128, 255)
    graph._place(1, 128, -900)
    assert graph.points[1] == (128, 0)


def test_an_interior_point_can_be_removed_but_an_endpoint_cannot(qapp):
    graph = CurveGraph()
    graph.set_curve(((0, 0), (128, 200), (255, 255)), "line")
    graph._remove(1)
    assert graph.points == ((0, 0), (255, 255))
    graph._remove(0)
    graph._remove(1)
    assert graph.points == ((0, 0), (255, 255))


def test_a_new_point_lands_in_x_order_and_never_duplicates_an_x(qapp):
    graph = CurveGraph()
    graph.set_curve(IDENTITY, "line")
    assert graph._insert(128, 200) == 1
    assert graph.points == ((0, 0), (128, 200), (255, 255))
    assert graph._insert(64, 30) == 1
    assert graph.points == ((0, 0), (64, 30), (128, 200), (255, 255))
    assert graph._insert(128, 10) is None
    assert len(graph.points) == 4


def test_the_pane_and_curve_mappings_are_each_other_s_inverse(qapp):
    graph = CurveGraph()
    graph.resize(240, 240)
    for x, y in ((0, 0), (255, 255), (128, 64), (40, 200)):
        pane = graph._to_pane(x, y)
        assert graph._to_curve(pane.x(), pane.y()) == (x, y)


def test_every_point_the_graph_holds_is_a_curve_validate_points_accepts(qapp):
    graph = CurveGraph()
    graph.set_curve(IDENTITY, "line")
    graph._insert(100, 20)
    graph._place(1, 254, 20)
    graph._insert(30, 200)
    assert validate_points(graph.points) is None


# ----------------------------------------------------------------------
# The histogram behind the graph
# ----------------------------------------------------------------------


def _tone_rows() -> np.ndarray:
    """A stand-in for `tone_histograms`: each of the four rows a single
    spike at its own level, so a row shown in place of another is plain."""
    rows = np.zeros((len(TONE_ROWS), 256), dtype=np.int64)
    for row, level in enumerate((30, 90, 150, 210)):
        rows[row, level] = 10 + row
    return rows


def _expected_histogram(rows, mode, channel):
    """The mode-to-histogram table written out by hand, rather than read
    back from `histogram_for`."""
    if mode == "rgb" and channel == "linked":
        return rows[0] + rows[1] + rows[2], None
    if mode == "rgb":
        return rows[TONE_ROWS.index(channel)], RGB_TINTS[channel]
    if mode == "luminosity":
        return rows[LUMA_ROW], None
    return None


def test_what_the_pane_shows_for_every_mode_and_channel():
    """The whole small domain, every failure reported: RGB's three channels
    tinted, R+G+B pooled, Luminosity's luma, and nothing for HSV, CMYK and
    Alpha, whose axes are not levels anything here counts."""
    rows = _tone_rows()
    failures = []
    for mode, channels in MODE_CHANNELS.items():
        names = [name for name, _label in channels]
        if mode == "rgb":
            names.insert(0, "linked")
        for channel in names:
            got = histogram_for(rows, mode, channel)
            want = _expected_histogram(rows, mode, channel)
            if want is None or got is None:
                if (want is None) != (got is None):
                    failures.append((mode, channel, got))
                continue
            same_tint = (want[1] is None and got[1] is None) or (
                want[1] is not None and got[1] is not None and want[1].rgb() == got[1].rgb()
            )
            if not np.array_equal(got[0], want[0]) or not same_tint:
                failures.append((mode, channel))
    assert failures == []
    assert histogram_for(None, "rgb", "red") is None


def test_the_pane_s_histogram_follows_the_mode_and_channel_on_show(qapp):
    """Through every path that changes what is on show: a channel pick, a
    mode pick, `show_value` and an in-dialog Undo."""
    option = _curve_option()
    field = field_for_option(option, option.default, lambda new: None)
    rows = _tone_rows()
    field.set_histograms(rows)
    graph = field._graph

    def check(mode, channel):
        want = _expected_histogram(rows, mode, channel)
        if want is None:
            assert graph.histogram is None, (mode, channel)
            return
        assert np.array_equal(graph.histogram, want[0]), (mode, channel)
        if want[1] is None:
            assert graph.histogram_tint is None, (mode, channel)
        else:
            assert graph.histogram_tint.rgb() == want[1].rgb(), (mode, channel)

    check("rgb", field._channel.currentData())
    for mode in MODE_CHANNELS:
        field._mode.setCurrentIndex(field._mode.findData(mode))
        for index in range(field._channel.count()):
            field._channel.setCurrentIndex(index)
            check(mode, field._channel.currentData())

    # Undo and Redo between two modes that both show bars, so a step that
    # skipped the refresh would leave the other mode's bars behind.
    field._mode.setCurrentIndex(field._mode.findData("rgb"))
    field._channel.setCurrentIndex(field._channel.findData("red"))
    field._mode.setCurrentIndex(field._mode.findData("luminosity"))
    check("luminosity", "luminosity")
    field.undo()
    assert field.value()["mode"] == "rgb"
    check("rgb", field._channel.currentData())
    field.redo()
    assert field.value()["mode"] == "luminosity"
    check("luminosity", "luminosity")
    field._mode.setCurrentIndex(field._mode.findData("rgb"))
    field._channel.setCurrentIndex(field._channel.findData("green"))
    field.show_value(option.clamp({"mode": "luminosity", "style": "line", "channels": {}}))
    check("luminosity", "luminosity")


def test_a_field_never_handed_counts_keeps_a_plain_pane(qapp):
    """Every `field_for_option` caller but the dialog: the strip, the
    hand-built dialogs, any surface with no image to count."""
    option = _curve_option()
    field = field_for_option(option, option.default, lambda new: None)
    for mode in MODE_CHANNELS:
        field._mode.setCurrentIndex(field._mode.findData(mode))
        for index in range(field._channel.count()):
            field._channel.setCurrentIndex(index)
            assert field._graph.histogram is None, mode
    field.set_histograms(_tone_rows())
    field.set_histograms(None)
    assert field._graph.histogram is None


def _plain_palette() -> QPalette:
    """White base, black text, so a bar's colour can be read on its own."""
    palette = QPalette()
    palette.setColor(QPalette.Base, QColor(255, 255, 255))
    palette.setColor(QPalette.Text, QColor(0, 0, 0))
    palette.setColor(QPalette.Mid, QColor(160, 160, 160))
    palette.setColor(QPalette.Highlight, QColor(0, 120, 215))
    return palette


def _bar_runs(with_bars, without, y: int) -> list[tuple[int, int]]:
    """`(first, last)` column runs where row `y` differs between two
    renders of one pane, which is exactly where bars landed."""
    runs: list[tuple[int, int]] = []
    for x in range(with_bars.width()):
        if with_bars.pixel(x, y) == without.pixel(x, y):
            continue
        if runs and runs[-1][1] == x - 1:
            runs[-1] = (runs[-1][0], x)
        else:
            runs.append((x, x))
    return runs


def test_each_bar_sits_on_the_x_the_curve_draws_its_input_level_at(qapp):
    """The named alignment: a bar for level L is centred on `_to_pane(L)`.

    Wide enough that one level is four pixels, so the 256-column mapping a
    `HistogramView` uses misses the outer levels by nearly two pixels, and a
    histogram over the whole widget rather than the plot misses by the
    margin. The levels avoid the grid lines, and the row sits under the
    curve's lowest stretch and clear of the corner handle, so the only
    difference between the two renders is the bars."""
    levels = (20, 100, 160, 235)
    graph = CurveGraph()
    graph.setPalette(_plain_palette())
    graph.resize(1040, 300)
    plain = graph.grab().toImage()
    counts = np.zeros(256)
    counts[list(levels)] = 50
    graph.set_histogram(counts)
    barred = graph.grab().toImage()

    y = round(graph._to_pane(0, 0).y()) - 6
    runs = _bar_runs(barred, plain, y)
    assert len(runs) == len(levels), runs
    for level, (first, last) in zip(levels, runs):
        centre = (first + last + 1) / 2.0
        assert abs(centre - graph._to_pane(level, 0).x()) <= 1.0, (level, first, last)


def test_the_bars_are_painted_behind_the_handles(qapp):
    """A handle over a full-height bar reads exactly as it does with no
    histogram, so the bars cannot hide a point the user is aiming at."""
    graph = CurveGraph()
    graph.setPalette(_plain_palette())
    graph.resize(300, 300)
    graph.set_curve(((0, 0), (100, 40), (255, 255)), "line")
    plain = graph.grab().toImage()
    counts = np.zeros(256)
    counts[95:106] = 50
    graph.set_histogram(counts)
    barred = graph.grab().toImage()

    centre = graph._to_pane(100, 40)
    x, y = round(centre.x()), round(centre.y())
    assert barred.pixelColor(x, y).rgb() == plain.pixelColor(x, y).rgb()
    # And the bar really is under it: just outside the handle it shows.
    below = y + CurveGraph.HANDLE + 4
    assert barred.pixelColor(x, below).rgb() != plain.pixelColor(x, below).rgb()


def test_the_end_bars_stay_inside_the_plot(qapp):
    """Levels 0 and 255 are centred on the plot's edges, so half of each bar
    lies in the margin unless the paint is clipped. Four pixels a level, so
    that half is two whole columns."""
    graph = CurveGraph()
    graph.setPalette(_plain_palette())
    graph.resize(1040, 300)
    plain = graph.grab().toImage()
    counts = np.zeros(256)
    counts[[0, 255]] = 50
    graph.set_histogram(counts)
    barred = graph.grab().toImage()

    rect = graph._plot_rect()
    runs = _bar_runs(barred, plain, round(graph._to_pane(0, 0).y()) - 6)
    assert len(runs) == 2, runs
    for first, last in runs:
        assert rect.left() <= first and last <= rect.right(), (first, last, rect)


def test_a_disabled_pane_paints_its_bars_grey_whatever_the_tint(qapp):
    graph = CurveGraph()
    graph.setPalette(_plain_palette())
    graph.resize(300, 300)
    counts = np.zeros(256)
    counts[100:110] = 50
    graph.set_histogram(counts, QColor(200, 40, 40))
    graph.setEnabled(False)
    image = graph.grab().toImage()

    colour = image.pixelColor(
        round(graph._to_pane(105, 0).x()), round(graph._to_pane(0, 0).y()) - 6
    )
    assert colour.rgb() != QColor(255, 255, 255).rgb(), "no bar under the probe"
    assert colour.red() == colour.green() == colour.blue(), colour.name()


def test_a_channel_s_bars_wear_its_tint_and_the_pooled_ones_the_text_colour(qapp):
    """Through the field, end to end: Blue's bars are blue-hued, R+G+B's are
    a grey between the base and the text, and both are fainter than the
    ink they are mixed from."""
    option = _curve_option()
    field = field_for_option(option, option.default, lambda new: None)
    field._graph.setPalette(_plain_palette())
    rows = np.zeros((len(TONE_ROWS), 256), dtype=np.int64)
    rows[:, 40:51] = 40
    field.set_histograms(rows)

    def bar_pixel() -> QColor:
        graph = field._graph
        # Grabbed first: the grab lays the field out, which resizes the pane.
        image = graph.grab().toImage()
        x = round(graph._to_pane(45, 0).x())
        y = round(graph._to_pane(0, 0).y()) - 6
        return image.pixelColor(x, y)

    field._channel.setCurrentIndex(field._channel.findData("blue"))
    blue = bar_pixel()
    assert abs(blue.hue() - RGB_TINTS["blue"].hue()) <= 3
    assert blue.blue() > RGB_TINTS["blue"].blue()

    field._channel.setCurrentIndex(field._channel.findData("linked"))
    pooled = bar_pixel()
    assert pooled.red() == pooled.green() == pooled.blue()
    assert 0 < pooled.red() < 255


def test_unit_beside_leaves_every_number_box_bare(qapp):
    """The dialogs' path: no suffix in any box. The default path above keeps
    it, which is what the tool options strip still shows."""
    spin = field_for_option(IntOption("a", "A", 0, 9, 1, suffix=" px"), 1, print, unit_beside=True)
    double = field_for_option(
        FloatOption("b", "B", 0.0, 1.0, 0.5, suffix=" %"), 0.5, print, unit_beside=True
    )
    slider = field_for_option(
        IntOption("c", "C", -9, 9, 0, suffix=" deg", slider=True),
        0,
        print,
        allow_slider=True,
        unit_beside=True,
    )
    assert spin.suffix() == "" and double.suffix() == ""
    assert slider.spin.suffix() == "" and slider.unit_label.text() == "deg"
    slider.setToolTip("tip")
    assert slider.unit_label.toolTip() == "tip"
    in_box = field_for_option(
        IntOption("c", "C", -9, 9, 0, suffix=" deg", slider=True), 0, print, allow_slider=True
    )
    assert in_box.spin.suffix() == " deg" and in_box.unit_label is None


def test_option_row_puts_a_bare_boxs_unit_on_the_row(qapp):
    from daubed.ui.option_fields import option_row

    option = IntOption("a", "A", 0, 9, 1, suffix=" px")
    field = field_for_option(option, 1, print, unit_beside=True)
    row = option_row(field, option, ValueResetButton(lambda: None))
    assert isinstance(row, ValueResetRow) and row.unit_label.text() == "px"
    # Anything that is not a number, with no button, is its own row.
    tick = field_for_option(BoolOption("t", "T", False), False, print, unit_beside=True)
    assert option_row(tick, BoolOption("t", "T", False)) is tick


def test_a_rows_unit_greys_and_ungreys_with_its_field(qapp):
    from daubed.ui.option_fields import option_row

    option = IntOption("a", "A", 0, 9, 1, suffix=" px")
    field = field_for_option(option, 1, print, unit_beside=True)
    row = option_row(field, option)
    field.setEnabled(False)
    assert not row.unit_label.isEnabled()
    field.setEnabled(True)
    assert row.unit_label.isEnabled()


def test_a_rows_unit_carries_its_fields_tips(qapp):
    from PyQt5.QtCore import QPointF
    from PyQt5.QtGui import QEnterEvent
    from PyQt5.QtWidgets import QApplication

    from daubed.ui.option_fields import option_row

    option = IntOption("a", "A", 0, 9, 1, suffix=" px", unbuilt_reason="Not yet.")
    field = field_for_option(option, 1, print, unit_beside=True)
    row = option_row(field, option)
    # Tipped before the row existed, and again after.
    assert row.unit_label.toolTip() == field.toolTip() != ""
    field.setToolTip("why greyed")
    field.setStatusTip("why greyed")
    assert row.unit_label.toolTip() == "why greyed"
    # The status tip is caught up when the pointer enters, where Qt reads it.
    QApplication.sendEvent(row.unit_label, QEnterEvent(QPointF(), QPointF(), QPointF()))
    assert row.unit_label.statusTip() == "why greyed"
