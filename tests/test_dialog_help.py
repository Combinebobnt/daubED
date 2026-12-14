"""The parameter dialogs' **?** button, its popup, option tooltips, the help
book's jump to an operation, and the addon routes in (`AddonHost` and a JSON
parameter's `"tip"`)."""

from __future__ import annotations

import pytest
from ops_fixtures import rgba_doc
from PyQt5.QtCore import QUrl
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QTabWidget, QVBoxLayout

from daubed.core.options import IntOption, OptionState
from daubed.ops import OPERATIONS, json_op
from daubed.ops.base import HelpEntry, Operation, dialog_order
from daubed.ui.addon_host import AddonHost
from daubed.ui.dialog_help import (
    HELP_BUTTON_TIP,
    NO_DESCRIPTION,
    POPUP_GAP,
    install_help_button,
    option_tooltip,
    plain_title,
)
from daubed.ui.help_browser import HelpBrowserDialog
from daubed.ui.help_pages import load_pages
from daubed.ui.operation_dialog import OperationDialog


def _builtins():
    return [(name, cls()) for name, cls in OPERATIONS.items()]


def _has_dialog(operation) -> bool:
    return bool(operation.dialog) or any(o.is_built for o in operation.options_schema())


class _Gated(Operation):
    """`gate` above zero greys `gated`."""

    name = "stub_help_gated"
    title = "Stub Help Gated..."
    menu = "adjustments"
    status_tip = "A stub whose one option greys another."
    REASON = "Greyed while Gate is above zero."

    def options_schema(self):
        return (
            IntOption("gate", "Gate", 0, 10, 0, tip="Greys Gated above zero."),
            IntOption("gated", "Gated", 0, 100, 5, tip="Only live while Gate is zero."),
        )

    def option_state_at(self, name, values, document=None) -> OptionState:
        if name == "gated" and values.get("gate", 0) > 0:
            return OptionState(False, values.get(name, 5), reason=self.REASON)
        return super().option_state_at(name, values, document)

    def apply(self, document, values) -> bool:
        return False


def _popup_text(button) -> str:
    button.click()
    return button.popup.browser.toPlainText()


# ----------------------------------------------------------------------
# Every builtin explains itself
# ----------------------------------------------------------------------


def test_every_builtin_dialog_explains_every_control(qapp):
    missing = []
    for name, operation in _builtins():
        if not _has_dialog(operation):
            continue
        entries = operation.help_entries()
        if not entries:
            missing.append(f"{name}: no entries")
        missing.extend(f"{name}: {e.label}" for e in entries if not e.text.strip())
        if not operation.dialog:
            order = dialog_order(operation.options_schema(), operation.dialog_sections)
            built = [o.label for o, _section in order if o.is_built]
            listed = [e.label for e in entries if e.option is not None]
            if listed != built:
                missing.append(f"{name}: lists {listed}, builds {built}")
    assert missing == []


def _find_selection(slug: str, title: str, name: str):
    book = HelpBrowserDialog(None)
    found = book.select_slug(slug, find=plain_title(title, name))
    cursor = book._browser.textCursor()
    return found, book, cursor


def test_every_builtin_book_link_lands_on_its_bold_introduction(qapp):
    from PyQt5.QtGui import QFont

    slugs = {page.slug for page in load_pages()}
    wrong = []
    for name, operation in _builtins():
        if not _has_dialog(operation):
            continue
        if operation.help_page not in slugs:
            wrong.append(f"{name}: no page {operation.help_page!r}")
            continue
        found, book, cursor = _find_selection(operation.help_page, operation.title, name)
        block = cursor.block()
        if not (
            found
            and cursor.hasSelection()
            and cursor.selectedText() == plain_title(operation.title, name)
            and cursor.charFormat().fontWeight() >= QFont.Bold
            and cursor.selectionStart() == block.position()
            and block.blockFormat().headingLevel() == 0
        ):
            wrong.append(f"{name}: landed on {block.text()[:60]!r}")
        book.deleteLater()
    assert wrong == []


def test_the_jump_skips_a_plain_mention_a_heading_and_a_mid_paragraph_bold_one(qapp):
    """Each clause of the stop rule, against a page built to need it: the
    shipped pages happen not to exercise all three on their own."""
    from daubed.ui.help_pages import HelpPage

    body = (
        "Blur is mentioned plainly first.\n\n"
        "### Blur\n\n"
        "Then a paragraph naming **Blur** in bold mid-sentence.\n\n"
        "- Bl**ur** is bold only in part.\n\n"
        "- **Blur** softens the image.\n"
    )
    book = HelpBrowserDialog(None, pages=(HelpPage("p", "P", body),))
    assert book.select_slug("p", find="Blur")
    cursor = book._browser.textCursor()
    assert cursor.selectedText() == "Blur"
    assert cursor.block().text() == "Blur softens the image."
    book.deleteLater()


def test_a_title_the_page_never_introduces_leaves_the_page_at_its_top(qapp):
    found, book, cursor = _find_selection("09-changing-the-whole-image", "Zzyzx...", "zzyzx")
    assert found is True
    assert not cursor.hasSelection() and cursor.position() == 0
    book.deleteLater()


@pytest.mark.parametrize("operation_name", ["gradient_map", "outline"])
def test_the_popup_lists_controls_in_the_order_the_dialog_shows_them(qapp, operation_name):
    """Read back from the built widgets, so it can disagree with the shared
    ordering helper rather than restating it."""
    operation = OPERATIONS[operation_name]()
    dialog = OperationDialog(operation, rgba_doc())
    forms = [dialog.layout().itemAt(0).layout()]
    tabs = dialog.findChild(QTabWidget)
    if tabs is not None:
        forms.extend(tabs.widget(i).layout() for i in range(tabs.count()))
    shown = []
    for form in forms:
        for row in range(form.rowCount()):
            label = form.itemAt(row, form.LabelRole)
            if label is None:
                continue  # The spanning preset row has no label of its own.
            shown.append(label.widget().text())
    listed = [e.label for e in operation.help_entries() if e.option is not None]
    assert shown == listed
    if operation_name == "gradient_map":
        assert tabs is not None
    dialog.deleteLater()


# ----------------------------------------------------------------------
# The generated dialog
# ----------------------------------------------------------------------


def test_the_button_sits_in_the_box_with_help_role_and_explains_each_option(qapp):
    operation = OPERATIONS["drop_shadow"]()
    dialog = OperationDialog(operation, rgba_doc())
    box = dialog.findChild(QDialogButtonBox)
    assert box.buttonRole(dialog.help_button) == QDialogButtonBox.HelpRole
    assert dialog.help_button.accessibleName() == HELP_BUTTON_TIP
    text = _popup_text(dialog.help_button)
    assert operation.status_tip in text
    for option in operation.options_schema():
        if option.is_built:
            assert option.label in text and option.tip in text
    assert "More in Help Contents" in text
    assert dialog.help_button.popup.isVisible()
    dialog.reject()
    dialog.deleteLater()


def test_a_number_shows_its_range_and_default_with_the_unit_once(qapp):
    dialog = OperationDialog(OPERATIONS["blur"](), rgba_doc())
    radius = next(o for o in OPERATIONS["blur"]().options_schema() if o.is_built)
    text = _popup_text(dialog.help_button)
    expected = (
        f"{radius.minimum} to {radius.maximum}{radius.suffix}, "
        f"default {radius.default}{radius.suffix}"
    )
    assert expected in text
    dialog.reject()
    dialog.deleteLater()


def _forced_overlap(dialog, popup) -> int:
    """How far the popup must overlap its dialog on this screen, side by side."""
    screen = dialog.screen().availableGeometry()
    both = dialog.frameGeometry().width() + popup.frameGeometry().width()
    return max(0, both - screen.width())


def test_the_popup_covers_no_more_of_its_dialog_than_the_screen_forces(qapp):
    # Font-independent: whether a side has room turns on the font an earlier test left.
    dialog = OperationDialog(OPERATIONS["blur"](), rgba_doc())
    dialog.show()
    dialog.move(0, 0)
    dialog.help_button.click()
    popup = dialog.help_button.popup
    shared = popup.frameGeometry().intersected(dialog.frameGeometry())
    assert shared.width() <= _forced_overlap(dialog, popup)
    dialog.reject()
    dialog.deleteLater()


def _placed(width: int, at_right_edge: bool):
    """A fixed-size dialog at the screen's left or right edge, and its open popup."""
    dialog, box = _addon_dialog()
    QVBoxLayout(dialog).addWidget(box)
    button = install_help_button(dialog, box, [HelpEntry("Label", "Text.")], title="t")
    dialog.setFixedSize(width, 120)
    dialog.show()
    screen = dialog.screen().availableGeometry()
    x = screen.right() + 1 - dialog.frameGeometry().width() if at_right_edge else screen.left()
    dialog.move(x, screen.top())
    button.click()
    return dialog, button.popup, screen


@pytest.mark.parametrize("at_right_edge", [False, True], ids=["opens_right", "opens_left"])
def test_the_popup_opens_beside_its_dialog_not_over_it(qapp, at_right_edge):
    dialog, popup, screen = _placed(300, at_right_edge)
    shown, own = popup.frameGeometry(), dialog.frameGeometry()
    assert screen.width() >= own.width() + POPUP_GAP + shown.width()
    if at_right_edge:
        assert shown.right() + POPUP_GAP + 1 == own.left()
    else:
        assert shown.left() == own.right() + POPUP_GAP + 1
    assert screen.contains(shown)
    dialog.deleteLater()


@pytest.mark.parametrize("at_right_edge", [False, True], ids=["left_edge", "right_edge"])
def test_with_no_room_either_side_the_popup_sits_flush_on_the_roomier_one(qapp, at_right_edge):
    dialog, popup, screen = _placed(500, at_right_edge)
    shown = popup.frameGeometry()
    assert _forced_overlap(dialog, popup) > 0
    assert screen.contains(shown)
    if at_right_edge:
        assert shown.left() == screen.left()
    else:
        assert shown.right() == screen.right()
    shared = shown.intersected(dialog.frameGeometry())
    assert shared.width() == _forced_overlap(dialog, popup)
    dialog.deleteLater()


def test_each_click_rerenders_with_the_reasons_greyed_since(qapp):
    dialog = OperationDialog(_Gated(), rgba_doc())
    assert _Gated.REASON not in _popup_text(dialog.help_button)
    dialog._resettable["gate"][1].setValue(3)
    assert _Gated.REASON in _popup_text(dialog.help_button)
    dialog.reject()
    dialog.deleteLater()


def test_a_field_carries_its_tip_from_open_and_its_reason_while_greyed(qapp):
    dialog = OperationDialog(_Gated(), rgba_doc())
    gate, gated = dialog._resettable["gate"][1], dialog._resettable["gated"][1]
    tip = "Only live while Gate is zero."
    assert (gated.toolTip(), gated.statusTip()) == (option_tooltip(tip), tip)
    gate.setValue(3)
    assert (gated.toolTip(), gated.statusTip()) == (option_tooltip(_Gated.REASON), _Gated.REASON)
    gate.setValue(0)
    assert (gated.toolTip(), gated.statusTip()) == (option_tooltip(tip), tip)
    dialog.deleteLater()


def test_option_tooltip_escapes_and_leaves_empty_empty():
    assert option_tooltip("") == ""
    assert option_tooltip("<b>x</b> & y") == "<p>&lt;b&gt;x&lt;/b&gt; &amp; y</p>"


@pytest.mark.parametrize("close", ["accept", "reject"])
def test_the_popup_and_book_close_with_the_dialog(qapp, close):
    dialog = OperationDialog(OPERATIONS["blur"](), rgba_doc())
    dialog.show()
    dialog.help_button.click()
    dialog.help_button.open_book()
    popup, book = dialog.help_button.popup, dialog.help_button.book
    assert popup.isVisible() and book.isVisible()
    getattr(dialog, close)()
    assert not popup.isVisible() and not book.isVisible()
    dialog.deleteLater()


def test_the_book_opens_on_the_operations_page_parented_to_the_dialog(qapp, window):
    operation = OPERATIONS["blur"]()
    dialog = OperationDialog(operation, rgba_doc(), window)
    dialog.show()
    dialog.help_button.click()
    assert dialog.help_button.popup.windowTitle() == "Blur: Help"
    dialog.help_button.popup.browser.anchorClicked.emit(QUrl("daubed-help:book"))
    book = dialog.help_button.book
    assert book is not None and book.parent() is dialog
    browser = book._browser
    assert browser.textCursor().selectedText() == "Blur"
    # On the first opening, not only once the book has been laid out before.
    assert 0 <= browser.cursorRect().top() < browser.viewport().height() // 2
    assert getattr(window, "_help_browser_dialog", None) is None
    dialog.reject()
    assert dialog.help_button.book is None
    dialog.deleteLater()


# ----------------------------------------------------------------------
# The hand-built dialogs
# ----------------------------------------------------------------------


@pytest.mark.parametrize("operation_name", ["levels", "hue_saturation"])
def test_the_hand_built_dialogs_have_the_button_too(qapp, operation_name):
    from daubed.ui.custom_dialogs import dialog_for

    operation = OPERATIONS[operation_name]()
    dialog = dialog_for(operation.dialog)(operation, rgba_doc())
    box = dialog.findChild(QDialogButtonBox)
    assert box.buttonRole(dialog.help_button) == QDialogButtonBox.HelpRole
    text = _popup_text(dialog.help_button)
    for entry in operation.help_entries():
        assert entry.label in text and entry.text in text
    dialog.reject()
    dialog.deleteLater()


def test_color_lookup_has_the_button_too(qapp):
    """Not a registry operation, so the builtin sweeps above never see it."""
    from daubed.ui import color_lookup_dialog as module

    dialog = module.ColorLookupDialog(rgba_doc(), None, preview=lambda spec: None, load=None)
    box = dialog.findChild(QDialogButtonBox)
    assert box.buttonRole(dialog.help_button) == QDialogButtonBox.HelpRole
    text = _popup_text(dialog.help_button)
    for label, body in module.HELP:
        assert label in text and body in text
    dialog.reject()
    dialog.deleteLater()


def test_style_transfer_has_the_button_too(qapp):
    """Not a registry operation either: every option's tip is in the popup."""
    from daubed.ops.style_transfer import OPTIONS
    from daubed.ui.style_transfer_dialog import StyleTransferDialog

    dialog = StyleTransferDialog(rgba_doc(), None, preview=lambda spec: None)
    box = dialog.findChild(QDialogButtonBox)
    assert box.buttonRole(dialog.help_button) == QDialogButtonBox.HelpRole
    text = _popup_text(dialog.help_button)
    for option in OPTIONS:
        assert option.label in text and option.tip in text
    dialog.reject()
    dialog.deleteLater()


def test_displace_by_map_has_the_button_too(qapp):
    """Not a registry operation either: every option's tip is in the popup."""
    from daubed.ops.displace import OPTIONS
    from daubed.ui.displace_dialog import DisplaceDialog

    dialog = DisplaceDialog(rgba_doc(), None, preview=lambda spec: None)
    box = dialog.findChild(QDialogButtonBox)
    assert box.buttonRole(dialog.help_button) == QDialogButtonBox.HelpRole
    text = _popup_text(dialog.help_button)
    for option in OPTIONS:
        assert option.label in text and option.tip in text
    dialog.reject()
    dialog.deleteLater()


def test_synthesise_texture_has_the_button_too(qapp):
    """Not a registry operation either: every option's tip is in the popup."""
    from daubed.ops.texture_synthesis import OPTIONS
    from daubed.ui.texture_synthesis_dialog import TextureSynthesisDialog

    dialog = TextureSynthesisDialog(rgba_doc(), None)
    box = dialog.findChild(QDialogButtonBox)
    assert box.buttonRole(dialog.help_button) == QDialogButtonBox.HelpRole
    text = _popup_text(dialog.help_button)
    for option in OPTIONS:
        assert option.label in text and option.tip in text
    dialog.reject()
    dialog.deleteLater()


@pytest.mark.parametrize(
    "which",
    ["color_lookup", "recolour_wizard", "style_transfer", "displace", "synthesise_texture"],
)
def test_a_non_registry_book_link_lands_on_its_bold_introduction(qapp, window, which):
    """A bare title misses an "Adjustments > Title" introduction and opens the
    page at its top, with no error anywhere."""
    from PyQt5.QtGui import QFont

    from daubed.ui.color_lookup_dialog import ColorLookupDialog
    from daubed.ui.displace_dialog import DisplaceDialog
    from daubed.ui.recolour_wizard_dialog import RecolourWizardDialog
    from daubed.ui.style_transfer_dialog import StyleTransferDialog
    from daubed.ui.texture_synthesis_dialog import TextureSynthesisDialog

    if which == "color_lookup":
        dialog = ColorLookupDialog(rgba_doc(), window, preview=lambda spec: None, load=None)
        introduction = "Adjustments > Color Lookup"
    elif which == "style_transfer":
        dialog = StyleTransferDialog(rgba_doc(), window, preview=lambda spec: None)
        introduction = "Effects > Stylize > Style Transfer"
    elif which == "displace":
        dialog = DisplaceDialog(rgba_doc(), window, preview=lambda spec: None)
        introduction = "Effects > Distort > Displace by Map"
    elif which == "synthesise_texture":
        dialog = TextureSynthesisDialog(rgba_doc(), window)
        introduction = "Effects > Texture > Synthesise Texture"
    else:
        dialog = RecolourWizardDialog(window, rgba_doc())
        introduction = "Adjustments > Colour > Recolour Wizard"
    dialog.show()
    dialog.help_button.open_book()
    cursor = dialog.help_button.book._browser.textCursor()
    assert cursor.selectedText() == introduction
    assert cursor.charFormat().fontWeight() >= QFont.Bold
    dialog.reject()
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Addons
# ----------------------------------------------------------------------


def _addon_dialog():
    dialog = QDialog()
    dialog.setWindowTitle("Convert Frame")
    box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    return dialog, box


def test_an_addon_dialog_gets_the_button_with_its_entries_escaped(qapp):
    dialog, box = _addon_dialog()
    button = AddonHost(None, "addon").add_help_button(
        dialog, box, [("Frames", "<b>x</b>"), ("Mode", "How it converts.")], summary="Hi."
    )
    assert box.buttonRole(button) == QDialogButtonBox.HelpRole
    text = _popup_text(button)
    assert "<b>x</b>" in text and "Mode" in text and "Hi." in text
    assert "More in Help Contents" not in text
    assert button.popup.windowTitle().startswith("Convert Frame")
    dialog.deleteLater()


@pytest.mark.parametrize(
    "entries",
    [
        [("", "text")],
        [("Label", 3)],
        [("Label", "text", "extra")],
        ["ab"],
        [],
        "ab",
        42,
    ],
)
def test_an_addon_help_call_with_bad_entries_raises_in_the_addon(qapp, entries):
    dialog, box = _addon_dialog()
    with pytest.raises(ValueError):
        AddonHost(None, "addon").add_help_button(dialog, box, entries)
    assert box.buttons() and all(
        box.buttonRole(b) != QDialogButtonBox.HelpRole for b in box.buttons()
    )
    dialog.deleteLater()


def test_an_entry_with_no_text_says_so(qapp):
    dialog, box = _addon_dialog()
    button = install_help_button(dialog, box, [HelpEntry("Bare", "")], title="t")
    assert NO_DESCRIPTION in _popup_text(button)
    dialog.deleteLater()


def _json_unit(tip) -> dict:
    parameter = {"name": "amount", "type": "int", "minimum": 0, "maximum": 9, "default": 1}
    if tip is not None:
        parameter["tip"] = tip
    return {
        "name": "json_tip_probe",
        "title": "JSON Tip Probe...",
        "menu": "adjustments",
        "status_tip": "Probe.",
        "kind": "expression",
        "parameters": [parameter],
        "expressions": {"r": "r"},
    }


def test_a_json_parameter_tip_reaches_its_field_escaped(qapp):
    operation = json_op._build_class(_json_unit("<b>x</b>"))()
    assert operation.options_schema()[0].tip == "<b>x</b>"
    dialog = OperationDialog(operation, rgba_doc())
    field = dialog._resettable["amount"][1]
    assert field.toolTip() == "<p>&lt;b&gt;x&lt;/b&gt;</p>"
    assert field.statusTip() == "<b>x</b>"
    assert "<b>x</b>" in _popup_text(dialog.help_button)
    dialog.reject()
    dialog.deleteLater()


def test_a_json_parameter_tip_must_be_a_string_and_may_be_absent():
    with pytest.raises(json_op.JsonOperationError):
        json_op._parse_option(_json_unit(3)["parameters"][0])
    assert json_op._parse_option(_json_unit(None)["parameters"][0]).tip == ""
    choice = {"name": "m", "type": "choice", "choices": [["a", "A"]], "tip": "Pick."}
    assert json_op._parse_option(choice).tip == "Pick."
