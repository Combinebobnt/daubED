"""The generated parameter dialog for an operation.

Structure and wiring only: whether the real layout looks right is an eyes-on
question no headless run can answer, so it is left to a manual pass.
"""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QColor, QMouseEvent, QWindow
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QDialogButtonBox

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
from daubed.ops.base import Operation
from daubed.ops.blur import BlurOperation
from daubed.ops.drop_shadow import DropShadowOperation
from daubed.ui.dialog_help import option_tooltip
from daubed.ui.operation_dialog import OperationDialog
from daubed.ui.option_fields import OptionCurveField, OptionSliderField, OptionSpinBox


class _Stub(Operation):
    name = "stub"
    title = "Stub Op"
    menu = "adjustments"
    status_tip = "A stub for the dialog test."

    def options_schema(self):
        return (
            IntOption("a", "A", -10, 10, 0),
            IntOption("b", "B", 0, 100, 50),
        )

    def apply(self, document, values) -> bool:
        return False


class _NoParams(Operation):
    name = "no_params"
    title = "No Params"
    menu = "adjustments"
    status_tip = "Zero-parameter stub."

    def apply(self, document, values) -> bool:
        return False


def test_the_dialog_title_is_the_operations_title(qapp):
    dialog = _Stub()
    box = OperationDialog(dialog)
    assert box.windowTitle() == "Stub Op"
    box.deleteLater()


def test_one_row_per_declared_option_seeded_from_the_current_value(qapp):
    op = _Stub()
    op.set_option("a", 4)
    dialog = OperationDialog(op)
    assert dialog.values() == {"a": 4, "b": 50}
    dialog.deleteLater()


def test_editing_a_field_updates_the_local_values_not_the_operation(qapp):
    op = _Stub()
    dialog = OperationDialog(op)
    # Found through the widget tree rather than a named attribute: the
    # dialog exposes no per-field lookup of its own, only `values()`.
    from PyQt5.QtWidgets import QSpinBox

    boxes = dialog.findChildren(QSpinBox)
    assert len(boxes) == 2
    boxes[0].setValue(7)
    assert dialog.values()["a"] == 7
    # The operation itself is untouched until the caller writes values()
    # back through set_option, which only happens on Accepted.
    assert op.option("a") == 0
    dialog.deleteLater()


def test_ok_and_cancel_buttons_are_present(qapp):
    dialog = OperationDialog(_Stub())
    buttons = dialog.findChild(QDialogButtonBox)
    assert buttons is not None
    assert buttons.button(QDialogButtonBox.Ok) is not None
    assert buttons.button(QDialogButtonBox.Cancel) is not None
    dialog.deleteLater()


def test_accept_and_reject_set_the_dialogs_result(qapp):
    from PyQt5.QtWidgets import QDialog

    dialog = OperationDialog(_Stub())
    dialog.accept()
    assert dialog.result() == QDialog.Accepted
    dialog.deleteLater()

    dialog2 = OperationDialog(_Stub())
    dialog2.reject()
    assert dialog2.result() == QDialog.Rejected
    dialog2.deleteLater()


class _WithNewOptionTypes(Operation):
    """Exercises `IndexOption`, `ColourOption` and `BoolOption` through the
    dialog: `field_for_option` renders and wires all three without the
    dialog itself needing to know they exist, which is what keeps
    `OperationDialog.__init__`'s loop generic across every option kind."""

    name = "new_types_stub"
    title = "New Types Stub"
    menu = "adjustments"
    status_tip = "A stub exercising the newer option types."

    def options_schema(self):
        return (
            IndexOption("shadow_index", "Shadow index", 0, 15, 3),
            ColourOption("shadow_colour", "Shadow colour", (10, 20, 30, 255)),
            BoolOption("linked", "Linked", True),
        )

    def apply(self, document, values) -> bool:
        return False


def test_the_dialog_renders_index_colour_and_bool_options_unchanged(qapp):
    op = _WithNewOptionTypes()
    dialog = OperationDialog(op)
    assert dialog.values() == {
        "shadow_index": 3,
        "shadow_colour": (10, 20, 30, 255),
        "linked": True,
    }
    dialog.deleteLater()


def test_editing_the_new_option_types_updates_local_values_not_the_operation(qapp):
    from daubed.ui.option_fields import OptionCheckBox, OptionColourButton, OptionSpinBox

    op = _WithNewOptionTypes()
    dialog = OperationDialog(op)

    dialog.findChild(OptionSpinBox).setValue(9)
    dialog.findChild(OptionColourButton).show_value((1, 2, 3, 4))
    dialog.findChild(OptionColourButton).colour_changed.emit((1, 2, 3, 4))
    dialog.findChild(OptionCheckBox).setChecked(False)

    assert dialog.values() == {
        "shadow_index": 9,
        "shadow_colour": (1, 2, 3, 4),
        "linked": False,
    }
    # Untouched until values() is written back through set_option on accept.
    assert op.option("shadow_index") == 3
    assert op.option("shadow_colour") == (10, 20, 30, 255)
    assert op.option("linked") is True
    dialog.deleteLater()


def test_a_zero_parameter_operation_still_builds_a_dialog_with_no_rows(qapp):
    """`OperationDialog` itself never refuses an empty schema; it is
    `MainWindow.run_operation` that skips constructing one at all for a
    zero-parameter operation. Covered here so the dialog's own contract does
    not silently assume there is always at least one row."""
    from PyQt5.QtWidgets import QSpinBox

    dialog = OperationDialog(_NoParams())
    assert dialog.values() == {}
    assert dialog.findChildren(QSpinBox) == []
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Document-driven greying through option_state, the mechanism Outline is the
# first real operation to need (a colour meaning a palette index on one
# document kind and an RGBA value on the other).
# ----------------------------------------------------------------------


class _StubOptionState(Operation):
    """A schema-built option that `option_state` still greys once a document
    is known, mirroring how Outline greys one half of its colour pair."""

    name = "stub_option_state"
    title = "Stub Option State"
    menu = "adjustments"
    status_tip = "A stub exercising document-driven option_state."

    GREYED_REASON = "Greyed for this document."
    PLACEHOLDER_VALUE = 42

    def options_schema(self):
        return (IntOption("value", "Value", 0, 100, 10),)

    def option_state(self, name: str, document=None) -> OptionState:
        if name == "value" and document is not None:
            return OptionState(False, self.PLACEHOLDER_VALUE, reason=self.GREYED_REASON)
        return super().option_state(name, document)

    def apply(self, document, values) -> bool:
        return False


def test_a_document_greys_the_field_and_shows_the_effective_value(qapp):
    op = _StubOptionState()
    dialog = OperationDialog(op, document=object())
    box = dialog.findChild(OptionSpinBox)
    assert box.isEnabled() is False
    assert box.value() == _StubOptionState.PLACEHOLDER_VALUE
    assert box.statusTip() == _StubOptionState.GREYED_REASON
    dialog.deleteLater()


def test_a_greyed_field_does_not_overwrite_the_stored_value_on_accept(qapp):
    """The displayed value is the placeholder from `option_state`, but
    accepting the dialog must not write that placeholder back over the
    operation's real stored preference: the field is disabled and never
    wired, so `values()` still carries what was actually stored."""
    op = _StubOptionState()
    op.set_option("value", 7)
    dialog = OperationDialog(op, document=object())
    assert dialog.values()["value"] == 7
    dialog.deleteLater()


def test_with_no_document_the_field_is_enabled_and_shows_the_stored_value(qapp):
    op = _StubOptionState()
    op.set_option("value", 7)
    dialog = OperationDialog(op)
    box = dialog.findChild(OptionSpinBox)
    assert box.isEnabled() is True
    assert box.value() == 7
    dialog.deleteLater()


def test_a_document_greyed_field_also_greys_its_own_row_label(qapp):
    """A disabled field beside a still-readable label reads as broken, not
    as unbuilt: `QFormLayout.addRow(str, field)` builds the label as a
    separate widget that does not grey on its own just because the field
    next to it is disabled."""
    op = _StubOptionState()
    dialog = OperationDialog(op, document=object())
    box = dialog.findChild(OptionSpinBox)
    # The form's field is the row holding the box and its reset button.
    label = dialog.layout().itemAt(0).layout().labelForField(box.parentWidget())
    assert label.isEnabled() is False
    assert label.buddy() is box
    dialog.deleteLater()


class _StubValueAndDocumentState(Operation):
    """`gate` above zero greys `gated`, as a value-driven reason; `pinned` is
    greyed by any document, as a document-driven one."""

    name = "stub_value_and_document_state"
    title = "Stub Value And Document State"
    menu = "adjustments"
    status_tip = "A stub exercising both kinds of option_state reason."

    GATED_REASON = "Greyed while Gate is above zero."
    PINNED_REASON = "Greyed for this document."

    def options_schema(self):
        return (
            IntOption("gate", "Gate", 0, 10, 0),
            IntOption("gated", "Gated", 0, 100, 5),
            IntOption("pinned", "Pinned", 0, 100, 10),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        if name == "gated" and self.option("gate") > 0:
            return OptionState(False, self.option(name), reason=self.GATED_REASON)
        if name == "pinned" and document is not None:
            return OptionState(False, 42, reason=self.PINNED_REASON)
        return super().option_state(name, document)

    def preview_window(self, values, document):
        return lambda rect: None

    def apply(self, document, values) -> bool:
        return False


def test_a_document_greyed_field_stays_greyed_while_other_values_change(qapp):
    from ops_fixtures import rgba_doc

    op = _StubValueAndDocumentState()
    op.set_option("pinned", 7)
    specs = []
    dialog = OperationDialog(op, rgba_doc(), None, preview=specs.append)
    gate, gated, pinned = dialog.findChildren(OptionSpinBox)
    assert len(specs) == 1

    gate.setValue(3)
    assert gated.isEnabled() is False
    assert gated.toolTip() == option_tooltip(_StubValueAndDocumentState.GATED_REASON)
    assert gated.statusTip() == _StubValueAndDocumentState.GATED_REASON
    gate.setValue(0)
    assert gated.isEnabled() is True

    assert pinned.isEnabled() is False
    assert pinned.value() == 42
    assert pinned.toolTip() == option_tooltip(_StubValueAndDocumentState.PINNED_REASON)
    assert dialog.values() == {"gate": 0, "gated": 5, "pinned": 7}
    # One preview push per edit: restating the states pushes nothing itself.
    assert len(specs) == 3 and specs[-1] is not None
    dialog.deleteLater()


class _StubLinked(Operation):
    """`left` and `right` move together while `linked` is ticked, and
    ticking it brings `right` to `left`."""

    name = "stub_linked"
    title = "Stub Linked"
    menu = "adjustments"
    status_tip = "A stub exercising follow_edit."

    def options_schema(self):
        return (
            BoolOption("linked", "Linked", True),
            IntOption("left", "Left", 0, 100, 10),
            IntOption("right", "Right", 0, 100, 10),
        )

    def follow_edit(self, values, name):
        if not values.get("linked"):
            return values
        if name in ("left", "right"):
            return {**values, "left": values[name], "right": values[name]}
        if name == "linked":
            return {**values, "right": values["left"]}
        return values

    def preview_window(self, values, document):
        return lambda rect: None

    def apply(self, document, values) -> bool:
        return False


def test_the_default_follow_edit_moves_nothing():
    values = {"a": 1, "b": 2}
    assert _Stub().follow_edit(values, "a") == {"a": 1, "b": 2}


def test_a_linked_edit_shows_the_coupled_value_in_the_other_field(qapp):
    """Revert only the dialog's `show_value` of a followed option: `values()`
    still follows, but the other spin box goes on displaying its old number."""
    from ops_fixtures import rgba_doc

    specs = []
    dialog = OperationDialog(_StubLinked(), rgba_doc(), None, preview=specs.append)
    left, right = dialog.findChildren(OptionSpinBox)

    left.setValue(40)

    assert right.value() == 40
    assert dialog.values() == {"linked": True, "left": 40, "right": 40}
    # One push for the edit, none for the value that followed it.
    assert len(specs) == 2
    dialog.deleteLater()


def test_an_unlinked_edit_moves_only_its_own_field(qapp):
    op = _StubLinked()
    op.set_option("linked", False)
    dialog = OperationDialog(op)
    left, right = dialog.findChildren(OptionSpinBox)

    left.setValue(40)

    assert right.value() == 10
    assert dialog.values() == {"linked": False, "left": 40, "right": 10}
    dialog.deleteLater()


def test_ticking_linked_brings_the_other_field_to_the_first(qapp):
    from PyQt5.QtWidgets import QCheckBox

    op = _StubLinked()
    op.set_option("linked", False)
    op.set_option("right", 70)
    dialog = OperationDialog(op)
    _left, right = dialog.findChildren(OptionSpinBox)
    linked = next(box for box in dialog.findChildren(QCheckBox) if box.text() != "Preview")

    linked.setChecked(True)

    assert right.value() == 10
    assert dialog.values()["right"] == 10
    dialog.deleteLater()


def test_with_no_document_the_field_label_stays_enabled(qapp):
    op = _StubOptionState()
    dialog = OperationDialog(op)
    box = dialog.findChild(OptionSpinBox)
    label = dialog.layout().itemAt(0).layout().labelForField(box.parentWidget())
    assert label.isEnabled() is True
    assert label.buddy() is box
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Restore Defaults
# ----------------------------------------------------------------------


def test_restore_defaults_button_is_present(qapp):
    dialog = OperationDialog(_Stub())
    buttons = dialog.findChild(QDialogButtonBox)
    assert buttons.button(QDialogButtonBox.RestoreDefaults) is not None
    dialog.deleteLater()


def test_restore_defaults_resets_edited_fields_and_local_values(qapp):
    op = _Stub()
    op.set_option("a", 4)
    dialog = OperationDialog(op)
    boxes = dialog.findChildren(OptionSpinBox)
    boxes[0].setValue(7)
    boxes[1].setValue(99)
    assert dialog.values() == {"a": 7, "b": 99}

    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()

    assert dialog.values() == {"a": 0, "b": 50}
    assert boxes[0].value() == 0
    assert boxes[1].value() == 50
    # The operation itself is untouched, same as any other edit: only
    # accepting the dialog writes values() back through set_option.
    assert op.option("a") == 4
    dialog.deleteLater()


def test_restore_defaults_does_not_accept_the_dialog(qapp):
    from PyQt5.QtWidgets import QDialog

    dialog = OperationDialog(_Stub())
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()
    assert dialog.result() == QDialog.Rejected
    dialog.deleteLater()


def test_restore_defaults_leaves_a_document_greyed_field_untouched(qapp):
    """A greyed field shows `option_state`'s placeholder, not a stored value,
    and was never wired into `_values`; Restore Defaults must not touch the
    field or overwrite the value seeded from the operation's real setting."""
    op = _StubOptionState()
    op.set_option("value", 7)
    dialog = OperationDialog(op, document=object())
    box = dialog.findChild(OptionSpinBox)

    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()

    assert box.value() == _StubOptionState.PLACEHOLDER_VALUE
    assert dialog.values() == {"value": 7}
    dialog.deleteLater()


class _StubGatedAtDefault(_StubValueAndDocumentState):
    """`gate` defaults above zero, so `gated` is still value-greyed once the
    defaults are restored, while `pinned` stays document-greyed."""

    def options_schema(self):
        return (
            IntOption("gate", "Gate", 0, 10, 1),
            IntOption("gated", "Gated", 0, 100, 5),
            IntOption("pinned", "Pinned", 0, 100, 10),
        )


def test_restore_defaults_resets_a_value_greyed_field_but_not_a_document_greyed_one(qapp):
    from tests.ops_fixtures import rgba_doc

    op = _StubGatedAtDefault()
    op.set_option("gate", 0)
    op.set_option("gated", 60)
    op.set_option("pinned", 7)
    dialog = OperationDialog(op, rgba_doc())
    _gate, gated, pinned = dialog.findChildren(OptionSpinBox)

    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()

    assert gated.isEnabled() is False
    assert gated.value() == 5
    assert pinned.value() == 42
    assert dialog.values() == {"gate": 1, "gated": 5, "pinned": 7}
    dialog.deleteLater()


def test_restore_defaults_resets_posterize_luminance_levels(qapp):
    """Restoring Per channel also resets the count that mode does not use."""
    from daubed.ops.posterize import MODE_LUMINANCE, MODE_PER_CHANNEL, PosterizeOperation
    from tests.ops_fixtures import rgba_doc

    op = PosterizeOperation()
    op.set_option("mode", MODE_LUMINANCE)
    op.set_option("luminance_levels", 9)
    dialog = OperationDialog(op, rgba_doc())
    # Red, Green, Blue, then Luminance levels, in schema order.
    luminance = dialog.findChildren(OptionSliderField)[-1]
    assert luminance.value() == 9
    assert luminance.isEnabled() is True

    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()

    assert dialog.values()["mode"] == MODE_PER_CHANNEL
    assert dialog.values()["luminance_levels"] == 4
    assert luminance.isEnabled() is True
    assert luminance.value() == 4
    dialog.deleteLater()


def test_restore_defaults_resets_outlines_threshold(qapp):
    """Restoring every opaque pixel also resets its unused Threshold."""
    from daubed.ops.outline import DEFAULT_THRESHOLD, SHAPE_ALPHA, SHAPE_OPAQUE, OutlineOperation
    from tests.ops_fixtures import rgba_doc

    op = OutlineOperation()
    op.set_option("shape", SHAPE_ALPHA)
    op.set_option("threshold", 40)
    dialog = OperationDialog(op, rgba_doc())
    threshold = dialog._resettable["threshold"][1]
    assert threshold.isEnabled() is True

    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()

    assert dialog.values()["shape"] == SHAPE_OPAQUE
    assert dialog.values()["threshold"] == DEFAULT_THRESHOLD != 40
    assert threshold.isEnabled() is True
    assert threshold.value() == DEFAULT_THRESHOLD
    dialog.deleteLater()


def test_restore_defaults_resets_seamless_blend_on_an_indexed_document(qapp):
    """Blend stays live on an indexed document with only Smooth greyed, so
    Restore resets it like any other field, a stored Smooth included."""
    from daubed.ops.seamless import BLEND_DITHER, BLEND_SMOOTH, DEFAULT_BLEND, SeamlessOperation
    from tests.ops_fixtures import indexed_doc

    for stored in (BLEND_SMOOTH, BLEND_DITHER):
        op = SeamlessOperation()
        op.set_option("blend", stored)
        dialog = OperationDialog(op, indexed_doc())
        blend = dialog._resettable["blend"][1]
        assert blend.isEnabled() is True
        assert blend.currentData() == (DEFAULT_BLEND if stored == BLEND_SMOOTH else stored)

        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()

        assert blend.currentData() == DEFAULT_BLEND
        assert dialog.values()["blend"] == DEFAULT_BLEND
        dialog.deleteLater()


def test_restore_defaults_on_a_zero_parameter_operation_does_nothing(qapp):
    dialog = OperationDialog(_NoParams())
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()
    assert dialog.values() == {}
    dialog.deleteLater()


def _restored(operation, edited: dict) -> dict:
    """`operation`'s dialog values after Restore Defaults, opened over a
    truecolour document with every option first moved off its default."""
    from tests.ops_fixtures import rgba_doc

    for name, value in edited.items():
        operation.set_option(name, value)
    dialog = OperationDialog(operation, document=rgba_doc())
    assert dialog.values() == edited
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()
    values = dialog.values()
    dialog.deleteLater()
    return values


def test_restore_defaults_on_sharpen_gives_2_px_100_percent_and_unticked(qapp):
    """The shipped defaults, written out rather than read from the schema.
    Revert: change `DEFAULT_RADIUS` in `ops/sharpen.py`."""
    from daubed.ops.sharpen import SharpenOperation

    edited = {"radius": 7, "amount": 350, "sharpen_alpha": True}
    assert _restored(SharpenOperation(), edited) == {
        "radius": 2,
        "amount": 100,
        "sharpen_alpha": False,
    }


def test_restore_defaults_on_emboss_gives_225_1_px_100_percent_brightness_grey(qapp):
    """Revert: change `DEFAULT_ANGLE` in `ops/emboss.py`."""
    from daubed.ops.emboss import EmbossOperation

    edited = {"angle": 40, "height": 6, "amount": 250, "source": "silhouette", "style": "shade"}
    assert _restored(EmbossOperation(), edited) == {
        "angle": 225,
        "height": 1,
        "amount": 100,
        "source": "brightness",
        "style": "grey",
    }


def test_restore_defaults_on_glow_gives_6_10_10_and_spread_off(qapp):
    """Revert: change `DEFAULT_CONTRAST` in `ops/glow.py`."""
    from daubed.ops.glow import GlowOperation

    edited = {"radius": 30, "brightness": -40, "contrast": 55, "spread": True}
    assert _restored(GlowOperation(), edited) == {
        "radius": 6,
        "brightness": 10,
        "contrast": 10,
        "spread": False,
    }


def test_restore_defaults_on_color_balance_gives_midtones_zeros_and_luminosity_kept(qapp):
    """Revert: change `DEFAULT_RANGE` or `DEFAULT_METHOD` in `ops/color_balance.py`."""
    from daubed.ops.color_balance import ColorBalanceOperation

    edited = {
        "method": "simple",
        "range": "shadows",
        "cyan_red": 40,
        "magenta_green": -25,
        "yellow_blue": 60,
        "preserve_luminosity": False,
    }
    assert _restored(ColorBalanceOperation(), edited) == {
        "method": "tonal",
        "range": "midtones",
        "cyan_red": 0,
        "magenta_green": 0,
        "yellow_blue": 0,
        "preserve_luminosity": True,
    }


def test_restore_defaults_keeps_gradient_maps_range_on_truecolour_and_resets_steps(qapp):
    """Only the document greys the range, so its stored preference survives;
    the live Steps combo restores to Off."""
    from ops_fixtures import rgba_doc

    from daubed.ops.gradient_map import GradientMapOperation

    operation = GradientMapOperation()
    for name, value in {"first": 3, "last": 9, "steps": "flat"}.items():
        operation.set_option(name, value)
    dialog = OperationDialog(operation, rgba_doc())
    assert not dialog._resettable["first"][1].isEnabled()
    dialog._restore_defaults()
    assert (dialog.values()["first"], dialog.values()["last"]) == (3, 9)
    for name in ("first", "last"):
        assert not dialog._resettable[name][1].isEnabled()
        assert not dialog.reset_buttons[name].isEnabled()
    assert dialog.values()["steps"] == "off"
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Per-control resets: one number back to its schema default
# ----------------------------------------------------------------------


class _Numbers(Operation):
    """One of each number a reset button sits beside, plus the kinds that get
    none, with a window preview so each changed reset pushes a spec."""

    name = "numbers_stub"
    title = "Numbers Stub"
    menu = "adjustments"
    status_tip = "A stub with every kind of number."

    def options_schema(self):
        from daubed.core.options import ChoiceOption, FloatOption

        return (
            IntOption("plain", "Plain", -10, 10, 0, suffix=" px"),
            IntOption("slid", "Slid", -50, 50, 5, slider=True),
            FloatOption("gamma", "Gamma", 0.1, 9.99, 1.0, decimals=2),
            IndexOption("index", "Index", 0, 255, 3),
            BoolOption("flag", "Flag", True),
            ChoiceOption("pick", "Pick", (("a", "A"), ("b", "B")), "a"),
            ColourOption("colour", "Colour", (1, 2, 3, 255)),
            IntOption("later", "Later", 0, 9, 1, unbuilt_reason="Not built yet."),
        )

    def preview_window(self, values, document):
        return lambda rect: None

    def apply(self, document, values) -> bool:
        return False


#: The opening values, every one off its default, so a reset reading the
#: opening value instead of the schema default cannot pass.
NUMBERS_OPENING = {"plain": 7, "slid": -20, "gamma": 2.5, "index": 9, "flag": False, "pick": "b"}
NUMBERS_DEFAULTS = {"plain": 0, "slid": 5, "gamma": 1.0, "index": 3}


def _numbers_dialog(document=None, **extra):
    from ops_fixtures import rgba_doc

    operation = _Numbers()
    for name, value in {**NUMBERS_OPENING, **extra}.items():
        operation.set_option(name, value)
    specs = []
    dialog = OperationDialog(
        operation, document if document is not None else rgba_doc(), None, preview=specs.append
    )
    return operation, dialog, specs


def _shown_number(field):
    return field.spin.value() if isinstance(field, OptionSliderField) else field.value()


@pytest.mark.parametrize("name", sorted(NUMBERS_DEFAULTS))
def test_a_reset_puts_one_number_back_to_its_schema_default(qapp, name):
    """Positive control: reset to the opening value instead, and every case
    stays where it opened."""
    operation, dialog, specs = _numbers_dialog()
    dialog._resettable["plain" if name != "plain" else "index"][1].setValue(
        8 if name != "plain" else 11
    )
    before = dialog.values()
    pushed = len(specs)

    dialog.reset_buttons[name].click()

    assert dialog.values() == {**before, name: NUMBERS_DEFAULTS[name]}
    assert _shown_number(dialog._resettable[name][1]) == pytest.approx(NUMBERS_DEFAULTS[name])
    assert operation.option(name) == NUMBERS_OPENING[name]
    assert dialog.result() == QDialog.Rejected and len(specs) == pushed + 1
    dialog.deleteLater()


def test_only_built_numbers_get_a_reset_button(qapp):
    """No button beside a tick box, choice, colour or an unbuilt number, and
    an unbuilt one is outside every reset."""
    from daubed.ui.option_fields import ValueResetButton

    _operation, dialog, _specs = _numbers_dialog()
    assert set(dialog.reset_buttons) == set(NUMBERS_DEFAULTS)
    assert len(dialog.findChildren(ValueResetButton)) == len(NUMBERS_DEFAULTS)
    assert "later" not in dialog._resettable
    before = dialog.values()
    dialog._reset_value("later")
    dialog._reset_value("flag")
    assert dialog.values() == before
    dialog.deleteLater()


def test_each_reset_button_names_its_option_and_formatted_default(qapp):
    _operation, dialog, _specs = _numbers_dialog()
    names = {name: button.accessibleName() for name, button in dialog.reset_buttons.items()}
    assert names == {
        "plain": "Reset Plain to default (0 px)",
        "slid": "Reset Slid to default (5)",
        "gamma": "Reset Gamma to default (1.00)",
        "index": "Reset Index to default (3)",
    }
    assert all(button.isEnabled() for button in dialog.reset_buttons.values())
    # The field's own tip forwarding cannot reach the button beside it.
    dialog._resettable["slid"][1].setToolTip("field tip")
    assert dialog.reset_buttons["slid"].toolTip() == option_tooltip("Reset Slid to default (5)")
    dialog.deleteLater()


def test_a_reset_moves_both_halves_of_a_slider_field(qapp):
    """Positive control: show the default on the spin box alone."""
    _operation, dialog, _specs = _numbers_dialog()
    field = dialog._resettable["slid"][1]
    field.slider.setValue(-33)
    dialog.reset_buttons["slid"].click()
    assert (field.spin.value(), field.slider.value()) == (5, 5)
    dialog.deleteLater()


def test_a_changed_reset_pushes_one_preview_and_an_unchanged_one_none(qapp):
    """Positive control: drop the refresh tail, and the reset pushes nothing."""
    _operation, dialog, specs = _numbers_dialog()
    pushed = len(specs)
    dialog.reset_buttons["gamma"].click()
    assert len(specs) == pushed + 1 and specs[-1] is not None
    dialog.reset_buttons["gamma"].click()
    assert len(specs) == pushed + 1
    dialog.deleteLater()


def test_a_reset_with_preview_off_keeps_the_preview_off(qapp):
    _operation, dialog, specs = _numbers_dialog()
    dialog.preview_box.setChecked(False)
    dialog.reset_buttons["plain"].click()
    assert specs[-1] is None and dialog.values()["plain"] == 0
    dialog.deleteLater()


def test_resetting_one_linked_posterize_channel_leaves_the_other_two(qapp):
    """Linked moves the channels together on an edit; a reset is not an edit.
    Positive control: route the reset through `_set_value`, and Green and Blue
    follow Red back to the default."""
    from ops_fixtures import rgba_doc

    from daubed.ops.posterize import DEFAULT_CHANNEL_LEVELS, PosterizeOperation

    operation = PosterizeOperation()
    for channel in ("red", "green", "blue"):
        operation.set_option(channel, 9)
    dialog = OperationDialog(operation, rgba_doc())
    assert dialog.values()["linked"] is True

    dialog.reset_buttons["red"].click()

    values = dialog.values()
    assert (values["red"], values["green"], values["blue"]) == (DEFAULT_CHANNEL_LEVELS, 9, 9)
    assert values["linked"] is True
    green = dialog._resettable["green"][1]
    assert green.value() == 9
    # The next ordinary edit still follows Linked.
    green.spin.setValue(12)
    values = dialog.values()
    assert (values["red"], values["green"], values["blue"]) == (12, 12, 12)
    dialog.deleteLater()


def test_a_short_palettes_last_entry_resets_to_255_and_still_shows_its_last_index(qapp):
    """Stored 7 against a default of 255: both show 7 on an eight-entry
    palette, but the stored value is what the reset compares and writes."""
    from ops_fixtures import indexed_doc

    from daubed.ops.gradient_map import SOURCE_PALETTE, GradientMapOperation

    operation = GradientMapOperation()
    for name, value in {"source": SOURCE_PALETTE, "first": 2, "last": 7}.items():
        operation.set_option(name, value)
    specs = []
    dialog = OperationDialog(operation, indexed_doc(), None, preview=specs.append)
    assert _tab_texts(dialog)[3] == "Palette range *"
    assert dialog.reset_buttons["last"].accessibleName() == "Reset Last entry to default (7)"
    pushed = len(specs)

    dialog.reset_buttons["last"].click()
    assert dialog.values()["last"] == 255 and dialog.values()["first"] == 2
    assert dialog._resettable["last"][1].value() == 7
    assert len(specs) == pushed + 1
    assert _tab_texts(dialog)[3] == "Palette range *"
    dialog.reset_buttons["last"].click()
    assert len(specs) == pushed + 1

    dialog.reset_buttons["first"].click()
    assert dialog.values()["first"] == 0
    assert _tab_texts(dialog) == GRADIENT_MAP_TABS
    dialog.deleteLater()


def test_a_greyed_fields_reset_is_greyed_and_refuses_even_when_called(qapp):
    """Document-greyed and value-greyed alike: the stored preference behind
    the placeholder survives. Positive control: drop the availability guard,
    and the direct call writes the default."""
    from ops_fixtures import rgba_doc

    from daubed.ops.gradient_map import PALETTE_ON_TRUECOLOUR_REASON, GradientMapOperation

    op = _StubValueAndDocumentState()
    op.set_option("gate", 3)
    op.set_option("gated", 60)
    op.set_option("pinned", 7)
    dialog = OperationDialog(op, rgba_doc())
    for name, reason in (
        ("gated", _StubValueAndDocumentState.GATED_REASON),
        ("pinned", _StubValueAndDocumentState.PINNED_REASON),
    ):
        button = dialog.reset_buttons[name]
        assert not button.isEnabled()
        assert button.statusTip().endswith(reason)
        button.click()
        dialog._reset_value(name)
    assert dialog.values() == {"gate": 3, "gated": 60, "pinned": 7}
    # Back from grey, it resets like any other.
    dialog.reset_buttons["gate"].click()
    assert dialog.reset_buttons["gated"].isEnabled()
    assert dialog.reset_buttons["gated"].toolTip() == option_tooltip("Reset Gated to default (5)")
    dialog.deleteLater()

    # An index the truecolour document greys, whatever the source.
    gradient = GradientMapOperation()
    gradient.set_option("first", 4)
    dialog = OperationDialog(gradient, rgba_doc())
    assert not dialog.reset_buttons["first"].isEnabled()
    assert dialog.reset_buttons["first"].statusTip().endswith(PALETTE_ON_TRUECOLOUR_REASON)
    dialog._reset_value("first")
    assert dialog.values()["first"] == 4
    dialog.deleteLater()


def test_a_reset_clears_its_tabs_mark(qapp):
    from ops_fixtures import rgba_doc

    from daubed.ops.gradient_map import GradientMapOperation

    operation = GradientMapOperation()
    operation.set_option("offset", 40)
    dialog = OperationDialog(operation, rgba_doc())
    wrap = dialog._resettable["wrap"][1]
    assert wrap.isEnabled() and _tab_texts(dialog)[1] == "Position *"
    dialog.reset_buttons["offset"].click()
    assert wrap.isEnabled()
    assert _tab_texts(dialog) == GRADIENT_MAP_TABS
    dialog.deleteLater()


def test_an_addon_reset_regreys_what_its_default_gates(qapp):
    operation = _StubGatedAtDefault()
    operation.set_option("gate", 0)
    dialog = OperationDialog(operation)
    gated = dialog._resettable["gated"][1]
    assert gated.isEnabled() and dialog.reset_buttons["gated"].isEnabled()

    dialog.reset_buttons["gate"].click()

    assert not gated.isEnabled()
    assert gated.toolTip() == option_tooltip(_StubGatedAtDefault.GATED_REASON)
    assert not dialog.reset_buttons["gated"].isEnabled()
    dialog.deleteLater()


def test_a_reset_on_a_later_frame_previews_that_frames_offset(qapp):
    """Gradient Map per Frame previews the active frame; a reset pushes the
    spec the values after it describe, on a frame that is not the first."""
    from ops_fixtures import multi_layer_rgba_doc

    from daubed.core.geometry import Rect
    from daubed.core.preview import preview_for, previewed_window
    from daubed.ops.frame_gradient_map import GradientMapPerFrameOperation

    document = multi_layer_rgba_doc(w=8, h=6)
    assert document.active_index == 1
    operation = GradientMapPerFrameOperation()
    operation.set_option("offset", 60)
    operation.set_option("frame_step", 30)
    specs = []
    dialog = OperationDialog(operation, document, None, preview=specs.append)
    dialog.reset_buttons["offset"].click()
    assert dialog.values()["offset"] == 0 and dialog.values()["frame_step"] == 30
    whole = Rect(0, 0, 8, 6)
    expected = preview_for(operation, dialog.values(), document)
    assert np.array_equal(
        previewed_window(document, specs[-1], whole), previewed_window(document, expected, whole)
    )
    opening = preview_for(operation, operation.options, document)
    assert not np.array_equal(
        previewed_window(document, specs[-1], whole), previewed_window(document, opening, whole)
    )
    dialog.deleteLater()


def test_a_frame_effect_with_no_preview_gains_none_from_a_reset(qapp):
    from ops_fixtures import multi_layer_rgba_doc

    from daubed.ops.frame_hue_shift import HueShiftPerFrameOperation

    operation = HueShiftPerFrameOperation()
    document = multi_layer_rgba_doc()
    specs = []
    dialog = OperationDialog(operation, document, None, preview=specs.append)
    assert dialog.preview_box is None
    name = next(iter(dialog.reset_buttons))
    dialog._resettable[name][1].setValue(dialog._resettable[name][0].maximum)
    dialog.reset_buttons[name].click()
    assert specs and all(spec is None for spec in specs)
    dialog.deleteLater()


def test_a_reset_resyncs_a_partial_preset_only_for_a_key_it_holds(qapp, preset_dir):
    """A preset matches on the keys it holds, so resetting another key keeps
    it chosen and resetting a held one may not. The preset file is unchanged."""
    from ops_fixtures import rgba_doc

    from daubed import preset_store
    from daubed.ops.gradient_map import GradientMapOperation
    from daubed.ui.preset_row import CUSTOM

    preset_store.save("Half", "gradient_map", {"mix": 40}, preset_dir)
    files = sorted(preset_dir.rglob("*"))
    before = {path: path.read_bytes() for path in files if path.is_file()}
    dialog = OperationDialog(GradientMapOperation(), rgba_doc())
    _choose_preset(dialog, "Half")
    dialog._resettable["offset"][1].spin.setValue(20)
    assert dialog.preset_row.combo.currentText() == "Half"
    dialog.reset_buttons["offset"].click()
    assert dialog.preset_row.combo.currentText() == "Half"
    dialog.reset_buttons["mix"].click()
    assert dialog.preset_row.combo.currentText() == CUSTOM
    after = {path: path.read_bytes() for path in sorted(preset_dir.rglob("*")) if path.is_file()}
    assert after == before
    dialog.deleteLater()


def _shown_numbers_dialog():
    operation, dialog, specs = _numbers_dialog()
    dialog.show()
    QApplication.setActiveWindow(dialog)
    QTest.qWaitForWindowExposed(dialog)
    return operation, dialog, specs


@pytest.mark.parametrize("stored", ["edited", "default"])
def test_a_mouse_reset_replaces_uncommitted_text_without_committing_it(qapp, stored):
    """Typed and not yet committed, then the reset clicked: the click must not
    land the typed number as an edit first (one push for a changed value, none
    for a default already stored), and the field must read the default.
    Positive control: let the button take focus on a click."""
    operation, dialog, specs = _shown_numbers_dialog()
    if stored == "default":
        dialog.reset_buttons["gamma"].click()
    field = dialog._resettable["gamma"][1]
    field.setFocus(Qt.OtherFocusReason)
    field.lineEdit().selectAll()
    QTest.keyClicks(field, "4.5")
    assert dialog.values()["gamma"] == (2.5 if stored == "edited" else 1.0)
    pushed = len(specs)
    button = dialog.reset_buttons["gamma"]

    QTest.mouseClick(button, Qt.LeftButton)

    assert dialog.values()["gamma"] == 1.0
    assert field.text() == "1.00" and field.value() == 1.0
    assert len(specs) == pushed + (1 if stored == "edited" else 0)
    field.clearFocus()
    assert len(specs) == pushed + (1 if stored == "edited" else 0)
    assert dialog.values()["gamma"] == 1.0
    dialog.close()
    dialog.deleteLater()


@pytest.mark.parametrize("key", [Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter])
def test_tab_reaches_the_reset_and_a_key_resets_without_accepting(qapp, key):
    operation, dialog, specs = _shown_numbers_dialog()
    field = dialog._resettable["plain"][1]
    field.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(field, Qt.Key_Tab)
    assert QApplication.focusWidget() is dialog.reset_buttons["plain"]

    modifiers = Qt.KeypadModifier if key == Qt.Key_Enter else Qt.NoModifier
    QTest.keyClick(dialog.reset_buttons["plain"], key, modifiers)

    assert dialog.values()["plain"] == 0
    assert dialog.isVisible() and dialog.result() == QDialog.Rejected
    dialog.close()
    dialog.deleteLater()


@pytest.mark.parametrize("indexed", [False, True], ids=["truecolour", "indexed"])
@pytest.mark.parametrize("answer", ["cancel", "ok"])
def test_a_reset_through_the_window_cancels_cleanly_or_applies_and_undoes(
    window, monkeypatch, indexed, answer
):
    """Brightness / Contrast through `run_operation`: both moved, Brightness
    reset. Cancel leaves the image, the history and the remembered values;
    OK applies Contrast alone as one undo step, and Undo restores it exactly."""
    from ops_fixtures import indexed_doc, rgba_doc

    def exec_(self):
        self._resettable["brightness"][1].setValue(30)
        self._resettable["contrast"][1].setValue(25)
        self.reset_buttons["brightness"].click()
        return QDialog.Accepted if answer == "ok" else QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", exec_)
    document = indexed_doc() if indexed else rgba_doc()
    window._document = document
    pixels = document.layers[0].pixels.copy()
    palette = None if document.palette is None else np.asarray(document.palette.entries).copy()
    operation = window._operation("brightness_contrast")

    window.run_operation("brightness_contrast")

    assert window.canvas.preview is None
    if answer == "cancel":
        assert document.history.undo_items() == ()
        assert (operation.option("brightness"), operation.option("contrast")) == (0, 0)
        assert np.array_equal(document.layers[0].pixels, pixels)
        return
    assert (operation.option("brightness"), operation.option("contrast")) == (0, 25)
    assert len(document.history.undo_items()) == 1
    changed = document.palette if indexed else document.layers[0].pixels
    if indexed:
        assert not np.array_equal(np.asarray(changed.entries), palette)
    else:
        assert not np.array_equal(changed, pixels)
    window._actions["edit-undo"].trigger()
    assert np.array_equal(document.layers[0].pixels, pixels)
    if indexed:
        assert np.array_equal(np.asarray(document.palette.entries), palette)


def test_a_main_window_builds_no_reset_buttons_of_its_own(window):
    """The tool strip shares `field_for_option` and gains no reset row."""
    from daubed.ui.option_fields import ValueResetButton

    assert window.findChildren(ValueResetButton) == []


def test_the_reset_icon_re_inks_inside_an_open_dialog(qapp):
    """Through `theme.apply_palette`, the way a live theme switch reaches a
    dialog. Positive control: drop the button's `PaletteChange` re-issue."""
    from daubed.ui import icon_art
    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "light")
    _operation, dialog, _specs = _numbers_dialog()
    button = dialog.reset_buttons["plain"]
    light = icon_art.ink_colour()

    def inked(ink):
        image = button.icon().pixmap(16, 16).toImage()
        return any(
            image.pixelColor(x, y).alpha() == 255 and image.pixelColor(x, y).rgb() == ink.rgb()
            for y in range(16)
            for x in range(16)
        )

    assert inked(light)
    apply_palette(qapp, "dark")
    dark = icon_art.ink_colour()
    assert inked(dark) and not inked(light)
    dialog.deleteLater()


def test_gradient_map_reset_uses_the_tab_pane_instead_of_window(qapp):
    from PyQt5.QtGui import QColor, QPalette
    from PyQt5.QtWidgets import QWidget

    from daubed.ops.gradient_map import GradientMapOperation
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, "light")
    dialog = OperationDialog(GradientMapOperation())
    dialog._set_value("steps", True)
    palette = dialog.palette()
    # Fusion paints a pale pane on this dark Window. The two need opposite inks.
    palette.setColor(QPalette.Window, QColor("#303030"))
    palette.setColor(QPalette.Button, QColor("#efefef"))
    palette.setColor(QPalette.ButtonText, QColor("black"))
    for widget in (dialog, *dialog.findChildren(QWidget)):
        widget.setPalette(palette)
    dialog.show()
    qapp.processEvents()
    button = dialog.reset_buttons["step_count"]
    assert button.isVisible() and button.isEnabled()
    button.setAttribute(Qt.WA_UnderMouse, False)
    origin = button.mapTo(dialog, button.rect().topLeft())
    image = dialog.grab().toImage()
    assert image.pixelColor(origin).lightness() > 200
    assert sum(image.pixelColor(origin.x() + x, origin.y() + y).rgb() == QColor("black").rgb()
               for x in range(4, 20) for y in range(3, 19)) >= 10
    dialog.close()
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Slider-bearing options: OperationDialog passes allow_slider=True,
# so a schema option with slider=True renders as OptionSliderField here,
# unlike ToolOptionsStrip which passes no such keyword.
# ----------------------------------------------------------------------


class _WithSliderOption(Operation):
    name = "with_slider_option"
    title = "With Slider Option"
    menu = "adjustments"
    status_tip = "A stub exercising a slider-bearing option."

    def options_schema(self):
        return (IntOption("amount", "Amount", -50, 50, 0, slider=True),)

    def apply(self, document, values) -> bool:
        return False


def test_a_slider_option_renders_as_a_slider_field_in_the_dialog(qapp):
    dialog = OperationDialog(_WithSliderOption())
    assert dialog.findChild(OptionSliderField) is not None
    assert dialog.findChildren(OptionSliderField)[0].value() == 0
    dialog.deleteLater()


def test_every_operation_answers_option_state_with_no_document():
    """Guard: Restore Defaults asks each option again with no document to
    tell a document-greyed field from a value-greyed one, so an override
    must not assume a document is there."""
    from daubed.ops import OPERATIONS

    for cls in OPERATIONS.values():
        op = cls()
        for option in op.options_schema():
            assert op.option_state(option.name, None) is not None


def test_builtin_options_grey_by_value_only_when_documented():
    """Single settings and Choice/Bool pairs keep fields live except for inactive modes.

    GradientOption values are not probed: translucent-stop Smooth is pinned
    by `test_a_stored_smooth_runs_as_off_where_it_cannot_run` instead.
    Controls: restore Posterize's Luminance rule, then Outline's Inside and
    Fill interior Thickness rule separately.
    """
    from daubed.ops import OPERATION_REGISTRY, OPERATIONS

    for name in OPERATION_REGISTRY.builtin_names():
        operation = OPERATIONS[name]()
        options = [option for option in operation.options_schema() if option.is_built]
        probes = [{}]
        paired = []
        for option in options:
            if isinstance(option, ChoiceOption):
                values = [value for value, _label in option.choices]
            elif isinstance(option, BoolOption):
                values = [False, True]
            elif isinstance(option, (IntOption, FloatOption, IndexOption)):
                values = [option.minimum, option.maximum]
            else:
                continue
            probes.extend({option.name: value} for value in values)
            if isinstance(option, (ChoiceOption, BoolOption)):
                paired.append((option.name, values))
        for (left, left_values), (right, right_values) in combinations(paired, 2):
            probes.extend(
                {left: a, right: b} for a, b in product(left_values, right_values)
            )
        for probe in probes:
            disabled = set()
            if name == "panel_shift":
                disabled = ({"dx", "dy"} if probe.get("mode") == "slices"
                            else {"bands", "max_thickness", "max_shift", "seed"})
            elif name == "extremes_gradient":
                if probe.get("dark_anchor", 100) == 100:
                    disabled.add("radial_source")
                if probe.get("output", "sampled") == "sampled":
                    disabled.add("gradient")
            elif name == "channel_mixer" and probe.get("monochrome"):
                disabled.add("preserve_luminosity")
            elif name == "luma_alpha" and probe.get("mode") == "alpha_to_grey":
                disabled.add("lift_rgb")
            elif name == "remove_background" and probe.get("enclosed", "keep") == "keep":
                disabled.add("enclosed_min")
            elif name == "apply_colormap" and probe.get("source") == "loaded":
                disabled.add("fade")
            for option in options:
                state = operation.option_state_at(option.name, probe, None)
                assert state.enabled == (option.name not in disabled), (
                    name,
                    option.name,
                    probe,
                    state,
                )


def test_restore_defaults_moves_the_slider_too(qapp):
    op = _WithSliderOption()
    op.set_option("amount", 20)
    dialog = OperationDialog(op)
    field = dialog.findChild(OptionSliderField)
    field.slider.setValue(-33)
    assert field.spin.value() == -33
    assert dialog.values()["amount"] == -33

    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()

    assert field.spin.value() == 0
    assert field.slider.value() == 0
    assert dialog.values() == {"amount": 0}
    dialog.deleteLater()


def test_dragging_a_slider_updates_values_but_not_the_operation(qapp):
    op = _WithSliderOption()
    dialog = OperationDialog(op)
    field = dialog.findChild(OptionSliderField)
    field.slider.setValue(15)
    assert dialog.values()["amount"] == 15
    # The operation itself is untouched until the caller writes values()
    # back through set_option, which only happens on Accepted: the same
    # Cancel-safety property test_editing_a_field_updates... pins for the
    # plain spin box, now reached through the slider half instead.
    assert op.option("amount") == 0
    dialog.deleteLater()


#: An absurdly wide dialog is exactly what a slider's `setMinimumWidth(120)`
#: risks once several of them stack in one dialog; a generous cap still
#: catches that regression without being flaky over a few px of font metrics.
MAX_SANE_DIALOG_WIDTH = 500


@pytest.mark.parametrize("indexed", [False, True], ids=["rgba", "indexed"])
def test_jitter_controls_fit_in_one_generated_dialog(qapp, indexed):
    from daubed.ops.distort import JitterOperation
    from tests.test_warp import _document, _grey_palette, _index_pattern, _rgba_pattern

    doc = (_document(_index_pattern(7, 9), palette=_grey_palette()) if indexed
           else _document(_rgba_pattern(7, 9)))
    dialog = OperationDialog(JitterOperation(), doc)
    dialog.adjustSize()
    assert dialog.width() <= MAX_SANE_DIALOG_WIDTH * leftover_font_allowance()
    assert dialog.tabs is None and dialog.preset_row is not None
    assert dialog.preview_box is not None
    for name in ("mode", "amount", "spacing", "angle", "seed"):
        field = dialog._resettable[name][1]
        assert field.isVisibleTo(dialog)
        assert field.width() >= field.minimumSizeHint().width()
    dialog.deleteLater()


@pytest.mark.parametrize("indexed", [False, True], ids=["rgba", "indexed"])
@pytest.mark.parametrize("name, labels", [
    ("dents", {"edge": "Edge", "sampling": "Sampling", "scale": "Scale",
               "strength": "Strength", "roughness": "Roughness", "seed": "Seed"}),
    ("frosted_glass", {"edge": "Edge", "radius": "Scatter radius",
                       "softness": "Softness", "seed": "Seed"}),
    ("kaleidoscope", {"edge": "Edge", "sampling": "Sampling", "segments": "Segments",
                      "rotation": "Rotation", "centre_x": "Centre X", "centre_y": "Centre Y"}),
    ("perspective_3d", {"edge": "Edge", "sampling": "Sampling", "tilt_x": "Tilt X",
                        "tilt_y": "Tilt Y", "fov": "Field of view"}),
    ("skew", {"edge": "Edge", "sampling": "Sampling", "angle_x": "Horizontal",
              "angle_y": "Vertical"}),
    ("polar_coordinates", {"edge": "Edge", "sampling": "Sampling", "mode": "Mode",
                           "radius": "Radius", "rotation": "Rotation",
                           "centre_x": "Centre X", "centre_y": "Centre Y"}),
    ("vanishing_point", {"near_edge": "Near edge", "vanish_x": "Vanishing X",
                         "vanish_y": "Vanishing Y", "far_edge": "Far edge", "edge": "Edge",
                         "sampling": "Sampling", "beyond": "Beyond horizon",
                         "fill_colour": "Fill colour", "fill_index": "Fill index", "fog": "Fog"}),
])
def test_distort_controls_fit_one_form(qapp, indexed, name, labels):
    from daubed.ops import OPERATIONS
    from tests.ops_fixtures import indexed_doc, rgba_doc

    dialog = OperationDialog(OPERATIONS[name](), indexed_doc() if indexed else rgba_doc())
    dialog.adjustSize()
    assert dialog.width() <= MAX_SANE_DIALOG_WIDTH * leftover_font_allowance()
    assert dialog.tabs is None and dialog.preset_row is not None
    assert dialog.preview_box is not None
    assert {key: label.text() for key, label in dialog._labels.items()} == labels
    for _option, field in dialog._resettable.values():
        assert field.isVisibleTo(dialog)
        assert field.width() >= field.minimumSizeHint().width()
    if "sampling" in labels:
        sampling = dialog._resettable["sampling"][1]
        filtered = name == "vanishing_point"
        choices = ["nearest", "bilinear", "filtered" if filtered else "supersample"]
        titles = ["Nearest Neighbor", "Bilinear", "Filtered" if filtered else "Supersampling"]
        assert [sampling.itemData(i) for i in range(sampling.count())] == choices
        assert [sampling.itemText(i) for i in range(sampling.count())] == titles
        assert sampling.currentText() == titles[2 if filtered and not indexed else 0]
        if not indexed:
            tips = ("no new colours", "Blends the nearest 2x2",
                    "in the distance" if filtered else "four blended samples per pixel")
            for choice, wording in zip(choices, tips, strict=True):
                assert wording in sampling.itemData(sampling.findData(choice), Qt.ToolTipRole)
    if name == "dents":
        strength = dialog._resettable["strength"][1].spin
        assert (strength.minimum(), strength.maximum()) == (0, 64)
        assert strength.decimals() == 1 and strength.singleStep() == 1
    dialog.deleteLater()


@pytest.mark.parametrize("name, key, requested, effective, reason", [
    ("dents", "sampling", "supersample", "nearest",
     "Indexed images copy one nearest palette index per pixel, without averaging."),
    ("kaleidoscope", "sampling", "supersample", "nearest",
     "Indexed images copy one nearest palette index per pixel, without averaging."),
    ("perspective_3d", "sampling", "supersample", "nearest",
     "Indexed images copy one nearest palette index per pixel, without averaging."),
    ("skew", "sampling", "supersample", "nearest",
     "Indexed images copy one nearest palette index per pixel, without averaging."),
    ("polar_coordinates", "sampling", "supersample", "nearest",
     "Indexed images copy one nearest palette index per pixel, without averaging."),
    ("frosted_glass", "softness", 65, 0,
     "Indexed images copy one palette index without softening."),
    ("vanishing_point", "sampling", "bilinear", "nearest",
     "Indexed images copy one nearest palette index per pixel, without averaging."),
])
def test_distort_dialog_shows_indexed_fallbacks_without_losing_requests(
    qapp, name, key, requested, effective, reason,
):
    from daubed.core.palette import Palette
    from daubed.ops import OPERATIONS
    from tests.ops_fixtures import adversarial_palette, indexed_doc, rgba_doc

    operation = OPERATIONS[name]()
    if name in {"perspective_3d", "polar_coordinates", "skew"}:
        assert operation.option("edge") == "transparent"
        assert operation.option(key) == "nearest"
    if name == "vanishing_point":
        operation.set_option("fill_colour", (17, 61, 157, 200))
        operation.set_option("fill_index", 4)
        operation.set_option("fog", 60)
    operation.set_option("edge", "transparent")
    operation.set_option(key, requested)
    entries = adversarial_palette().entries.copy()
    entries[entries[:, 3] == 0, 3] = 1  # Partial alpha is not a clear index.
    cases = ((indexed_doc(Palette(entries=entries, trns_length=6)), False, False),
             (indexed_doc(), True, False), (rgba_doc(), True, True))
    for document, has_clear, quality_enabled in cases:
        dialog = OperationDialog(operation, document)
        edge = dialog._resettable["edge"][1]
        assert edge.isEnabled()
        assert edge.currentText() == ("Transparent" if has_clear else "Clamp")
        transparent = edge.model().item(edge.findData("transparent"))
        assert transparent.isEnabled() == has_clear
        if not has_clear:
            assert transparent.toolTip() == (
                "Transparent needs a fully transparent entry in this palette. Using Clamp instead."
            )

        quality = dialog._resettable[key][1]
        assert quality.isEnabled() == quality_enabled
        assert dialog._labels[key].isEnabled() == quality_enabled
        if key == "sampling":
            shown = quality.currentData()
            requested_title = "Bilinear" if name == "vanishing_point" else "Supersampling"
            assert quality.currentText() == (
                requested_title if quality_enabled else "Nearest Neighbor"
            )
        else:
            shown = quality.value()
        assert shown == (requested if quality_enabled else effective)
        if not quality_enabled:
            assert quality.toolTip() == option_tooltip(reason)
        assert dialog.values()["edge"] == "transparent"
        assert dialog.values()[key] == requested
        if name == "vanishing_point":
            beyond = dialog._resettable["beyond"][1]
            assert beyond.isEnabled()
            assert beyond.currentText() == ("Transparent" if has_clear else "Fill")
            clear_choice = beyond.model().item(beyond.findData("transparent"))
            assert clear_choice.isEnabled() == has_clear
            if not has_clear:
                assert "fully transparent" in clear_choice.toolTip()
                assert "Fill index" in clear_choice.toolTip()

            inactive_fill, active_fill = (("fill_index", "Fill colour") if quality_enabled
                                          else ("fill_colour", "Fill index"))
            disabled = {inactive_fill}
            if not quality_enabled:
                disabled.update(("fog", "sampling"))
            assert {field for field, (_, widget) in dialog._resettable.items()
                    if not widget.isEnabled()} == disabled
            assert {field for field, label in dialog._labels.items()
                    if not label.isEnabled()} == disabled
            assert active_fill in dialog._resettable[inactive_fill][1].toolTip()
            fog = dialog._resettable["fog"][1]
            assert fog.value() == (60 if quality_enabled else 0)
            if not quality_enabled:
                assert "Fog blends colours" in fog.toolTip()
                assert "truecolour" in fog.toolTip()
            assert dialog.values()["beyond"] == "transparent"
            assert dialog.values()["fill_colour"] == (17, 61, 157, 200)
            assert dialog.values()["fill_index"] == 4
            assert dialog.values()["fog"] == 60
        dialog.deleteLater()


@pytest.mark.parametrize("name", ["swirl", "kaleidoscope"])
@pytest.mark.parametrize("requested", ["clamp", "transparent"])
def test_distort_refused_edge_click_leaves_values_preset_and_preview_untouched(
    qapp, preset_dir, name, requested,
):
    from daubed import preset_store
    from daubed.ops import OPERATIONS
    from daubed.ui.preset_row import CUSTOM
    from tests.test_option_fields import hover_popup_choice, hover_refused_choice
    from tests.test_warp import _document, _grey_palette, _index_pattern

    operation = OPERATIONS[name]()
    operation.set_option("edge", requested)
    preset_store.save("Named edges", name, {"edge": requested}, preset_dir)
    document = _document(_index_pattern(7, 9), palette=_grey_palette())
    specs = []
    dialog = OperationDialog(operation, document, preview=specs.append)
    edge = dialog._resettable["edge"][1]
    preset = dialog.preset_row.combo
    dialog.show()
    try:
        before = dialog.values()
        assert before["edge"] == requested
        assert edge.currentData() == "clamp"
        assert preset.currentText() == "Named edges"
        assert len(specs) == 1 and specs[0] is not None

        edge.showPopup()
        qapp.processEvents()
        view = edge.view()
        point = hover_refused_choice(qapp, edge, "mirror", "transparent")
        QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=point)
        assert dialog.values() == before
        assert edge.currentData() == "clamp"
        assert preset.currentText() == "Named edges"
        assert len(specs) == 1
        assert view.isVisible()

        point = hover_popup_choice(qapp, edge, "mirror")
        QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=point)
        assert not view.isVisible()
        assert dialog.values() == {**before, "edge": "mirror"}
        assert edge.currentData() == "mirror"
        assert preset.currentText() == CUSTOM
        assert len(specs) == 2 and specs[-1] is not None
    finally:
        edge.hidePopup()
        dialog.close()
        dialog.deleteLater()


@pytest.mark.parametrize("name", ["swirl", "kaleidoscope"])
def test_distort_accepts_an_enabled_transparent_edge_click(qapp, name):
    from daubed.ops import OPERATIONS
    from tests.test_option_fields import hover_popup_choice
    from tests.test_warp import _document, _rgba_pattern

    operation = OPERATIONS[name]()
    operation.set_option("edge", "clamp")
    specs = []
    dialog = OperationDialog(operation, _document(_rgba_pattern(7, 9)), preview=specs.append)
    edge = dialog._resettable["edge"][1]
    dialog.show()
    try:
        assert edge.currentData() == "clamp"
        assert len(specs) == 1 and specs[0] is not None
        edge.showPopup()
        qapp.processEvents()
        point = hover_popup_choice(qapp, edge, "transparent")
        QTest.mouseClick(edge.view().viewport(), Qt.LeftButton, pos=point)
        assert not edge.view().isVisible()
        assert edge.currentData() == dialog.values()["edge"] == "transparent"
        assert len(specs) == 2 and specs[-1] is not None
    finally:
        edge.hidePopup()
        dialog.close()
        dialog.deleteLater()


def test_blur_and_drop_shadow_sliders_are_plain_grooves_at_a_sane_width(qapp):
    """Blur and Drop Shadow opt into `slider=True` with no `gradient=`, since
    a blur radius or shadow offset has no operation-defined colour to sweep
    through. `OptionSliderField` only paints a gradient when one is given
    (`option_fields.py`), so these two must come back with the *default* Qt
    look, not a stray one borrowed from another option."""
    for op in (BlurOperation(), DropShadowOperation()):
        dialog = OperationDialog(op)
        sliders = dialog.findChildren(OptionSliderField)
        assert sliders, op.title
        for field in sliders:
            assert field.slider.styleSheet() == "", (op.title, field)
        assert dialog.sizeHint().width() <= MAX_SANE_DIALOG_WIDTH * leftover_font_allowance(), (
            op.title,
            dialog.sizeHint().width(),
        )
        dialog.deleteLater()


def test_no_registered_operation_builds_a_dialog_wider_than_the_cap(qapp):
    """The width cap, over **every** registered operation rather than a
    hand-listed pair.

    The pair above is about a different property (a slider with no `gradient=`
    must keep the default Qt look), and the widest dialog the program has is
    not a fixed one: it moves every time an operation with more rows or a
    longer label is registered. Walking the registry is what keeps this from
    going stale the next time one is, and it costs one dialog construction
    per operation. A hand-built dialog is its own, as in the height walk: the
    window never opens this form for one.
    """
    from daubed.ops import OPERATIONS

    for name, operation_class in OPERATIONS.items():
        operation = operation_class()
        if not operation.options_schema() or operation.dialog:
            continue
        dialog = OperationDialog(operation)
        width = dialog.sizeHint().width()
        graph_fields = [
            field
            for field_type in GRAPH_PANE_FIELDS
            for field in dialog.findChildren(field_type)
        ]
        if graph_fields:
            bound = _graph_pane_dialog_bound(dialog, graph_fields)
            dialog.deleteLater()
            assert width <= bound, (name, width, bound)
            assert width <= MAX_SANE_GRAPH_DIALOG_WIDTH * leftover_font_allowance(), (name, width)
            continue
        dialog.deleteLater()
        assert width <= MAX_SANE_DIALOG_WIDTH * leftover_font_allowance(), (name, width)


#: Field types that carry a graph pane, exempt from the flat width cap.
#: Matched by widget type rather than operation name, so any future operation
#: whose schema holds a `CurveOption` is covered without editing this test.
GRAPH_PANE_FIELDS = (OptionCurveField,)

#: The flat cap plus one 256-pixel curve pane. Not derived from the editor,
#: so the editor itself bloating still fails, which the relative bound below
#: cannot see since it grows with the editor.
MAX_SANE_GRAPH_DIALOG_WIDTH = MAX_SANE_DIALOG_WIDTH + 256


def _graph_pane_dialog_bound(dialog, graph_fields) -> int:
    """The graph editor's own width plus the form's label column, spacing and
    the dialog's outer margins.

    The editor is wider than the cap because of its mode, channel and style
    row, not the 256 pane beneath it, so the bound is taken from the editor.
    What it still catches is any *other* row, or the button box, growing past
    the editor and widening the dialog on its own.
    """
    from PyQt5.QtWidgets import QFormLayout

    form = dialog.layout().itemAt(0).layout()
    labels = [
        form.itemAt(row, QFormLayout.LabelRole)
        for row in range(form.rowCount())
    ]
    label_column = max(
        (item.sizeHint().width() for item in labels if item is not None), default=0
    )
    margins = dialog.layout().contentsMargins()
    return (
        max(field.sizeHint().width() for field in graph_fields)
        + label_column
        + max(form.horizontalSpacing(), 0)
        + margins.left()
        + margins.right()
    )


# ----------------------------------------------------------------------
# The Preview checkbox
# ----------------------------------------------------------------------


class _Previewing(_Stub):
    """A stub whose preview is a window render, the kind no registered
    operation opts into yet."""

    def preview_window(self, values, document):
        return lambda rect: None


class _SlowPreviewing(_Previewing):
    preview_default = False


def _preview_dialog(operation):
    from ops_fixtures import rgba_doc

    specs = []
    box = OperationDialog(operation, rgba_doc(), None, preview=specs.append)
    return box, specs


def test_an_operation_that_previews_nothing_gets_no_preview_checkbox(qapp):
    from ops_fixtures import rgba_doc

    box = OperationDialog(_Stub(), rgba_doc(), None, preview=lambda spec: None)
    assert box.preview_box is None
    box.deleteLater()


def test_a_previewing_operation_gets_a_checked_preview_checkbox(qapp):
    box, specs = _preview_dialog(_Previewing())
    assert box.preview_box is not None
    assert box.preview_box.text() == "Preview"
    assert box.preview_box.isChecked()
    assert box.layout().indexOf(box.preview_box) >= 0
    assert len(specs) == 1 and specs[-1] is not None
    box.deleteLater()


def test_unchecking_preview_clears_it_and_checking_pushes_the_current_spec(qapp):
    box, specs = _preview_dialog(_Previewing())
    box.preview_box.setChecked(False)
    assert specs[-1] is None
    box._set_value("a", 3)
    assert specs[-1] is None, "an edit while unchecked must not bring it back"
    box.preview_box.setChecked(True)
    assert specs[-1] is not None
    box.deleteLater()


def test_preview_default_false_opens_unchecked_and_pushes_nothing(qapp):
    box, specs = _preview_dialog(_SlowPreviewing())
    assert not box.preview_box.isChecked()
    assert specs == [None]
    box.deleteLater()


# ----------------------------------------------------------------------
# The level counts behind the curve editor
# ----------------------------------------------------------------------


def _count_spy(monkeypatch) -> list:
    """Every call to either counting entry point, wherever it comes from."""
    import daubed.core.histogram as histogram

    calls: list = []
    for name in ("tone_histograms", "channel_histograms"):
        real = getattr(histogram, name)

        def counting(document, *args, _real=real, _name=name, **kwargs):
            calls.append(_name)
            return _real(document, *args, **kwargs)

        monkeypatch.setattr(histogram, name, counting)
    return calls


def test_the_image_is_counted_once_however_much_the_curve_is_edited(qapp, monkeypatch):
    """Counted at open, then never again: not per drag, per channel or mode
    switch, per Undo or per Restore Defaults, any of which would cost
    hundreds of milliseconds at 5000x5000. And what is on show is the
    document's own counts for the channel picked."""
    from ops_fixtures import rgba_doc

    from daubed.core.histogram import tone_histograms
    from daubed.core.tone_curve import MODE_CHANNELS
    from daubed.ops.curves import CurvesOperation
    from daubed.ui.option_fields import histogram_for

    document = rgba_doc(w=12, h=9)
    expected = tone_histograms(document)
    calls = _count_spy(monkeypatch)
    dialog = OperationDialog(CurvesOperation(), document, None, preview=lambda spec: None)
    assert calls == ["tone_histograms"]

    field = dialog._resettable["curve"][1]
    for step, mode in enumerate(MODE_CHANNELS):
        field._mode.setCurrentIndex(field._mode.findData(mode))
        for index in range(field._channel.count()):
            field._channel.setCurrentIndex(index)
            field._graph.edit_started.emit()
            field._graph.points_changed.emit(((0, 0), (128, 60 + step + index), (255, 255)))
            field._graph.edit_finished.emit()
    field.undo()
    field.redo()
    # The loop ends on Alpha, which shows no bars, so Restore Defaults (back
    # to RGB) and its Undo and Redo each cross between a plain and a barred pane.
    assert field.value()["mode"] == "alpha" and field._graph.histogram is None

    def shown():
        return histogram_for(expected, field.value()["mode"], field._channel.currentData())

    dialog._restore_defaults()
    assert field.value()["mode"] == "rgb"
    assert np.array_equal(field._graph.histogram, shown()[0])
    field.undo()
    assert field.value()["mode"] == "alpha" and field._graph.histogram is None
    field.redo()
    assert np.array_equal(field._graph.histogram, shown()[0])
    field._mode.setCurrentIndex(field._mode.findData("rgb"))
    field._channel.setCurrentIndex(field._channel.findData("green"))
    assert calls == ["tone_histograms"]
    assert np.array_equal(field._graph.histogram, expected[1])
    dialog.deleteLater()


def test_two_curve_fields_share_one_count(qapp, monkeypatch):
    from ops_fixtures import rgba_doc

    from daubed.ops.curves import default_value

    class _TwoCurves(_Stub):
        def options_schema(self):
            return (
                CurveOption("first", "First", default_value()),
                CurveOption("second", "Second", default_value()),
            )

    calls = _count_spy(monkeypatch)
    dialog = OperationDialog(_TwoCurves(), rgba_doc(), None)
    assert calls == ["tone_histograms"]
    fields = [dialog._resettable[name][1] for name in ("first", "second")]
    assert all(field._graph.histogram is not None for field in fields)
    dialog.deleteLater()


def test_a_dialog_with_no_curve_field_counts_nothing(qapp, monkeypatch):
    """Only a field that draws the levels makes the dialog pay for them."""
    from ops_fixtures import rgba_doc

    calls = _count_spy(monkeypatch)
    dialog = OperationDialog(_Stub(), rgba_doc(), None)
    blur = OperationDialog(BlurOperation(), rgba_doc(), None)
    assert calls == []
    dialog.deleteLater()
    blur.deleteLater()


def test_with_no_document_the_curve_pane_stays_plain(qapp, monkeypatch):
    """Nothing to count, so nothing is counted and nothing is painted, in
    every mode and channel, rather than a crash on a missing document."""
    from daubed.core.tone_curve import MODE_CHANNELS
    from daubed.ops.curves import CurvesOperation

    calls = _count_spy(monkeypatch)
    dialog = OperationDialog(CurvesOperation(), None, None)
    field = dialog._resettable["curve"][1]
    for mode in MODE_CHANNELS:
        field._mode.setCurrentIndex(field._mode.findData(mode))
        for index in range(field._channel.count()):
            field._channel.setCurrentIndex(index)
            assert field._graph.histogram is None, mode
    field._graph.grab()
    assert calls == []
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Sections, their markers, and the stops editor's drawing hook
# ----------------------------------------------------------------------

#: The tallest a generated dialog may open, offscreen with a document. Well
#: under the 800 px main window, so the dialog never opens off a small screen.
MAX_SANE_DIALOG_HEIGHT = 620


def _bare_font_allowance(bare) -> tuple[float, str]:
    """How much larger the desktop's bare font is than the themed font the
    caps are sized for (never below 1), and the font's name for a failure
    message. The theme shrinks the desktop font by `FONT_POINT_SIZE_DELTA`,
    so an unthemed dialog is allowed that much more, by the two fonts' own
    measure. The desktop font differs from machine to machine, and a bare
    pixel cap fails on one whose font is merely wider."""
    from PyQt5.QtGui import QFont, QFontInfo, QFontMetricsF

    from daubed.ui.theme import FONT_POINT_SIZE_DELTA, FONT_POINT_SIZE_FLOOR

    info = QFontInfo(bare)
    note = f"{info.family()} {info.pointSizeF():g}pt ({info.pixelSize()}px)"
    if bare.pointSize() <= 0:
        return 1.0, note
    themed = QFont(bare)
    themed.setPointSize(max(FONT_POINT_SIZE_FLOOR, bare.pointSize() + FONT_POINT_SIZE_DELTA))
    sample = "Saturation 0123456789"
    bare_metrics, themed_metrics = QFontMetricsF(bare), QFontMetricsF(themed)
    wider = bare_metrics.horizontalAdvance(sample) / themed_metrics.horizontalAdvance(sample)
    taller = bare_metrics.height() / themed_metrics.height()
    return max(1.0, wider, taller), note


def leftover_font_allowance() -> float:
    """The cap allowance for whichever font an earlier test left on the
    shared application: 1 once a theme has shrunk it, else the bare desktop
    font's. A walk that builds dialogs without choosing a font multiplies its
    cap by this, so its verdict does not turn on test order and the machine."""
    from daubed.ui.theme import _FONT_APPLIED_PROPERTY

    app = QApplication.instance()
    if app.property(_FONT_APPLIED_PROPERTY):
        return 1.0
    return _bare_font_allowance(app.font())[0]


def test_every_operations_sections_name_its_own_options_once():
    """Contract over the registry: a typo in a section would drop that row
    from the dialog, and a name in two sections would build it twice."""
    from daubed.ops import OPERATIONS

    for name, cls in OPERATIONS.items():
        sections = cls.dialog_sections
        schema = {option.name for option in cls().options_schema()}
        titles = [title for title, _names in sections]
        named = [option for _title, names in sections for option in names]
        assert len(set(titles)) == len(titles), name
        assert all(names for _title, names in sections), name
        assert set(named) <= schema, (name, set(named) - schema)
        assert len(set(named)) == len(named), name


def test_no_registered_operation_builds_a_dialog_taller_than_the_cap(qapp):
    """Over every generated dialog, for the width walk's reason: the tallest
    moves whenever an operation gains rows. A hand-built dialog is its own."""
    from ops_fixtures import rgba_doc

    from daubed.ops import OPERATIONS

    for name, cls in OPERATIONS.items():
        operation = cls()
        if not operation.options_schema() or operation.dialog:
            continue
        dialog = OperationDialog(operation, rgba_doc())
        height = dialog.sizeHint().height()
        dialog.deleteLater()
        assert height <= MAX_SANE_DIALOG_HEIGHT * leftover_font_allowance(), (name, height)


@pytest.mark.parametrize("themed", [False, True], ids=["unthemed", "themed"])
def test_gradient_maps_dialog_fits_both_caps_themed_and_unthemed(qapp, themed):
    """The walks above measure whichever font an earlier test left on the
    shared application, and an unthemed one is a point larger. So each case
    starts from the desktop's own font: bare, or with the theme applied to it.
    Gradient Map's carries the widest stop controls and four tabs."""
    from ops_fixtures import rgba_doc
    from PyQt5.QtGui import QFontDatabase

    from daubed.ops.gradient_map import GradientMapOperation
    from daubed.ui.theme import _FONT_APPLIED_PROPERTY, apply_theme

    font, sheet = qapp.font(), qapp.styleSheet()
    applied = qapp.property(_FONT_APPLIED_PROPERTY)
    bare = QFontDatabase.systemFont(QFontDatabase.GeneralFont)
    allowance, note = (1.0, "themed") if themed else _bare_font_allowance(bare)
    try:
        qapp.setFont(bare)
        qapp.setStyleSheet("")
        if themed:
            qapp.setProperty(_FONT_APPLIED_PROPERTY, None)
            apply_theme(qapp, "dark")
        dialog = OperationDialog(GradientMapOperation(), rgba_doc())
        hint = dialog.sizeHint()
        dialog.deleteLater()
    finally:
        qapp.setFont(font)
        qapp.setStyleSheet(sheet)
        qapp.setProperty(_FONT_APPLIED_PROPERTY, applied)
    assert hint.width() <= MAX_SANE_DIALOG_WIDTH * allowance, (hint, note)
    assert hint.height() <= MAX_SANE_DIALOG_HEIGHT * allowance, (hint, note)


def _theme_cases():
    from daubed.ui import themes

    return ["unthemed", *themes.NAMES, "imported"]


@pytest.mark.parametrize("case", _theme_cases())
def test_the_reset_bearing_dialogs_fit_their_caps_under_every_theme(qapp, case):
    """The reset buttons widen every numeric row, so the widest of the
    dialogs that carry them are measured under each built-in theme, an
    imported one, and the desktop's bare font."""
    from ops_fixtures import rgba_doc
    from PyQt5.QtGui import QFontDatabase

    from daubed import theme_store
    from daubed.ops.gradient_map import GradientMapOperation
    from daubed.ops.hue_saturation import HueSaturationOperation
    from daubed.ops.levels import LevelsOperation
    from daubed.ops.posterize import PosterizeOperation
    from daubed.ui import themes
    from daubed.ui.custom_dialogs import dialog_for
    from daubed.ui.theme import _FONT_APPLIED_PROPERTY, apply_theme

    font, sheet = qapp.font(), qapp.styleSheet()
    applied = qapp.property(_FONT_APPLIED_PROPERTY)
    hints = {}
    bare = QFontDatabase.systemFont(QFontDatabase.GeneralFont)
    allowance, note = _bare_font_allowance(bare) if case == "unthemed" else (1.0, case)
    try:
        qapp.setFont(bare)
        qapp.setStyleSheet("")
        if case != "unthemed":
            name = case
            if case == "imported":
                colours = {"window": "#203040"}
                file = theme_store.ThemeFile("Imported", "imported", None, colours, {})
                theme = themes.theme_from_file(file)
                themes.set_user_themes([theme])
                name = theme.name
            qapp.setProperty(_FONT_APPLIED_PROPERTY, None)
            apply_theme(qapp, name)
        for operation in (GradientMapOperation(), PosterizeOperation()):
            dialog = OperationDialog(operation, rgba_doc())
            hints[operation.name] = dialog.sizeHint()
            dialog.deleteLater()
        for operation in (LevelsOperation(), HueSaturationOperation()):
            dialog = dialog_for(operation.dialog)(operation, rgba_doc(), None)
            hints[operation.name] = dialog.sizeHint()
            dialog.deleteLater()
    finally:
        qapp.setFont(font)
        qapp.setStyleSheet(sheet)
        qapp.setProperty(_FONT_APPLIED_PROPERTY, applied)
    for name, hint in hints.items():
        assert hint.width() <= MAX_SANE_DIALOG_WIDTH * allowance, (name, hint, note)
    for name in ("gradient_map", "posterize"):
        assert hints[name].height() <= MAX_SANE_DIALOG_HEIGHT * allowance, (name, hints[name], note)


def _form_labels(form) -> list:
    """Each labelled row's label text; a spanning row has no label item."""
    from PyQt5.QtWidgets import QFormLayout

    labels = (form.itemAt(row, QFormLayout.LabelRole) for row in range(form.rowCount()))
    return [item.widget().text() for item in labels if item is not None]


def _tab_texts(dialog) -> list:
    return [dialog.tabs.tabText(index) for index in range(dialog.tabs.count())]


def test_an_operation_without_sections_gets_no_tabs(qapp):
    dialog = OperationDialog(_Stub())
    assert dialog.tabs is None
    assert _form_labels(dialog.layout().itemAt(0).layout()) == ["A", "B"]
    dialog.deleteLater()


GRADIENT_MAP_TABS = ["Blend", "Position", "Output", "Palette range"]


def test_gradient_map_puts_its_rows_above_and_in_four_tabs(qapp):
    from ops_fixtures import rgba_doc
    from PyQt5.QtWidgets import QFormLayout

    from daubed.ops.gradient_map import GradientMapOperation

    dialog = OperationDialog(GradientMapOperation(), rgba_doc())
    form = dialog.layout().itemAt(0).layout()
    above = ["Map by", "Ramp from", "Gradient"]
    assert _form_labels(form) == above
    # The preset row spans the form's first row, so its width never adds to
    # the label column's, and it carries its own caption for the combo.
    assert form.itemAt(0, QFormLayout.SpanningRole).widget() is dialog.preset_row
    assert dialog.preset_row.label.text() == "Preset"
    assert dialog.preset_row.label.buddy() is dialog.preset_row.combo
    assert _tab_texts(dialog) == GRADIENT_MAP_TABS
    pages = [_form_labels(dialog.tabs.widget(i).layout()) for i in range(dialog.tabs.count())]
    assert pages == [
        ["Blending", "Smooth", "Steps", "Step count", "Reverse"],
        ["Black point", "White point", "Offset", "Wrap", "Repeat", "Mirror"],
        ["Alpha", "Mix"],
        ["First entry", "Last entry"],
    ]
    dialog.deleteLater()


def test_a_short_palette_opens_with_palette_range_unmarked_and_first_marks_it(qapp):
    """`indexed_doc()` has 8 entries, so Last entry shows 7 where its default
    255 would also show 7. Positive control: reddens if the marker compares
    against the raw default."""
    from ops_fixtures import indexed_doc

    from daubed.ops.gradient_map import SOURCE_PALETTE, GradientMapOperation

    operation = GradientMapOperation()
    operation.set_option("source", SOURCE_PALETTE)
    dialog = OperationDialog(operation, indexed_doc())
    last = dialog._resettable["last"][1]
    assert last.value() == len(indexed_doc().palette) - 1
    assert _tab_texts(dialog) == GRADIENT_MAP_TABS
    first = dialog._resettable["first"][1]
    assert first.isEnabled()
    first.setValue(2)
    assert _tab_texts(dialog)[3] == "Palette range *"
    first.setValue(0)
    assert _tab_texts(dialog) == GRADIENT_MAP_TABS
    dialog.deleteLater()


def test_moving_first_marks_the_palette_range_tab(qapp):
    """No document, so the range is in use at its full 0..255 default."""
    from daubed.ops.gradient_map import SOURCE_PALETTE, GradientMapOperation

    operation = GradientMapOperation()
    operation.set_option("source", SOURCE_PALETTE)
    dialog = OperationDialog(operation)
    assert _tab_texts(dialog) == GRADIENT_MAP_TABS
    first = dialog._resettable["first"][1]
    assert first.isEnabled()
    first.setValue(3)
    assert _tab_texts(dialog)[3] == "Palette range *"
    first.setValue(0)
    assert _tab_texts(dialog) == GRADIENT_MAP_TABS
    dialog.deleteLater()


def test_restore_defaults_resets_a_field_on_a_tab_not_shown(qapp):
    from ops_fixtures import rgba_doc

    from daubed.ops.gradient_map import GradientMapOperation

    operation = GradientMapOperation()
    operation.set_option("mix", 40)
    dialog = OperationDialog(operation, rgba_doc())
    mix = dialog._resettable["mix"][1]
    assert dialog.tabs.currentIndex() == 0 and mix.value() == 40
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.RestoreDefaults).click()
    assert mix.value() == 100
    assert dialog.values()["mix"] == 100
    dialog.deleteLater()


def _choose_preset(dialog, name) -> None:
    combo = dialog.preset_row.combo
    index = combo.findText(name)
    assert index >= 0
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def test_a_preset_holding_steps_marks_blend_and_restore_defaults_clears_it(qapp, preset_dir):
    """Positive control: reddens if `_apply_preset` stops refreshing the
    marks, since a preset shows its values without reporting edits."""
    from ops_fixtures import rgba_doc

    from daubed import preset_store
    from daubed.ops.gradient_map import GradientMapOperation

    preset_store.save("Banded", "gradient_map", {"steps": "flat"}, preset_dir)
    dialog = OperationDialog(GradientMapOperation(), rgba_doc())
    assert _tab_texts(dialog) == GRADIENT_MAP_TABS
    _choose_preset(dialog, "Banded")
    assert _tab_texts(dialog) == ["Blend *", *GRADIENT_MAP_TABS[1:]]
    dialog._restore_defaults()
    assert _tab_texts(dialog) == GRADIENT_MAP_TABS
    dialog.deleteLater()


def test_an_edit_marks_its_tab_and_setting_it_back_unmarks(qapp):
    from ops_fixtures import rgba_doc

    from daubed.ops.gradient_map import GradientMapOperation

    dialog = OperationDialog(GradientMapOperation(), rgba_doc())
    mix = dialog._resettable["mix"][1]
    mix.spin.setValue(30)
    assert _tab_texts(dialog) == ["Blend", "Position", "Output *", "Palette range"]
    mix.spin.setValue(100)
    assert _tab_texts(dialog) == GRADIENT_MAP_TABS
    dialog.deleteLater()


@pytest.mark.parametrize("indexed", [False, True], ids=["truecolour", "indexed"])
def test_a_stored_multiply_marks_output_only_where_it_is_shown(qapp, indexed):
    """At open. On indexed the field shows the Keep that Multiply is coerced
    to, so the tab has nothing off default to hide."""
    from ops_fixtures import indexed_doc, rgba_doc

    from daubed.ops.gradient_map import GradientMapOperation

    operation = GradientMapOperation()
    operation.set_option("alpha", "multiply")
    dialog = OperationDialog(operation, indexed_doc() if indexed else rgba_doc())
    assert (_tab_texts(dialog)[2] == "Output *") is not indexed
    dialog.deleteLater()


def test_the_base_stops_drawing_is_none_and_the_bar_draws_the_default(qapp):
    from daubed.core.gradient_map import RampDrawing
    from daubed.ops.metallize import MetallizeOperation
    from daubed.ui.gradient_stops_field import OptionGradientField

    assert _Stub().stops_drawing("gradient", {}, None) is None
    dialog = OperationDialog(MetallizeOperation())
    bar = dialog.findChildren(OptionGradientField)[0]._bar
    assert bar._drawing == RampDrawing()
    dialog.deleteLater()


def _gradient_map_bar(values: dict, document=None):
    from daubed.ops.gradient_map import GradientMapOperation
    from daubed.ui.gradient_stops_field import OptionGradientField

    operation = GradientMapOperation()
    for name, value in values.items():
        operation.set_option(name, value)
    dialog = OperationDialog(operation, document)
    bar = dialog.findChildren(OptionGradientField)[0]._bar
    bar.resize(272, bar.height())
    return dialog, bar


def _bar_rgb(bar, position) -> np.ndarray:
    image = bar.grab().toImage()
    colour = image.pixelColor(round(bar.x_for(position)), round(bar._bar_rect().center().y()))
    return np.array([colour.red(), colour.green(), colour.blue()])


@pytest.mark.parametrize("interpolation", ["linear", "oklab"])
def test_the_gradient_bar_repaints_in_the_blending_chosen_in_its_combo(qapp, interpolation):
    """Positive control: reddens if `_set_value` stops asking the
    operation's `stops_drawing`, since the bar keeps its sRGB midpoint."""
    from daubed.core.gradient_map import evaluate_ramp

    stops = ((0, (255, 0, 0)), (255, (0, 0, 255)))
    dialog, bar = _gradient_map_bar({"gradient": stops})
    srgb = _bar_rgb(bar, 128)
    combo = dialog._resettable["interpolation"][1]
    combo.setCurrentIndex(combo.findData(interpolation))
    drawn = _bar_rgb(bar, 128)
    expected = evaluate_ramp(stops, [128], interpolation)[0, :3].astype(int)
    assert np.abs(drawn - srgb).max() > 30
    assert np.abs(drawn - expected).max() <= 3
    dialog.deleteLater()


def test_setting_flat_bands_draws_the_bar_flat_within_each_band(qapp):
    """Four bands centred on 0, 85, 170 and 255: 60 and 110 share the second."""
    dialog, bar = _gradient_map_bar({})
    assert (_bar_rgb(bar, 60) != _bar_rgb(bar, 110)).any()
    combo = dialog._resettable["steps"][1]
    combo.setCurrentIndex(combo.findData("flat"))
    assert (_bar_rgb(bar, 60) == _bar_rgb(bar, 110)).all()
    assert (_bar_rgb(bar, 60) != _bar_rgb(bar, 20)).any()
    dialog.deleteLater()


@pytest.mark.parametrize("alpha", ["gradient", "multiply"])
@pytest.mark.parametrize("indexed", [False, True], ids=["truecolour", "indexed"])
def test_the_gradient_bar_shows_alpha_only_where_the_image_takes_it(qapp, indexed, alpha):
    """A stored alpha mode that takes the gradient's draws a checker behind
    translucent stops on truecolour, and opaque on indexed, where the
    operation coerces it to Keep. Reddens if the hook reads stored values."""
    from ops_fixtures import indexed_doc, rgba_doc

    red = ((0, (255, 0, 0, 40)), (255, (255, 0, 0, 40)))
    document = indexed_doc() if indexed else rgba_doc()
    dialog, bar = _gradient_map_bar({"gradient": red, "alpha": alpha}, document)
    assert (tuple(_bar_rgb(bar, 128)) == (255, 0, 0)) is indexed
    dialog.deleteLater()


def _shown_gradient_map_dialog(pick=None):
    """A real, shown and active Gradient Map dialog, and its stops field."""
    from ops_fixtures import rgba_doc

    from daubed.ops.gradient_map import GradientMapOperation
    from daubed.ui.gradient_stops_field import OptionGradientField

    dialog = OperationDialog(GradientMapOperation(), rgba_doc(), pick=pick)
    dialog.show()
    dialog.activateWindow()
    assert QTest.qWaitForWindowActive(dialog)
    return dialog, dialog.findChildren(OptionGradientField)[0]


def test_tab_reaches_the_stops_bar_from_the_row_above_and_leaves_on_the_next(qapp):
    dialog, field = _shown_gradient_map_dialog()
    source = dialog._resettable["source"][1]
    source.setFocus()
    QApplication.processEvents()
    assert QApplication.focusWidget() is source
    QTest.keyClick(source, Qt.Key_Tab)
    assert QApplication.focusWidget() is field._bar
    QTest.keyClick(field._bar, Qt.Key_Tab)
    assert QApplication.focusWidget() is field._colour
    dialog.close()
    dialog.deleteLater()


@pytest.mark.parametrize("key", [Qt.Key_Return, Qt.Key_Enter], ids=["return", "enter"])
def test_return_in_a_stop_box_lands_the_value_and_keeps_the_dialog_open(qapp, key):
    """Revert: drop the field's event filter. The box ignores Return after
    committing, so the dialog's default button accepts the whole dialog."""
    dialog, field = _shown_gradient_map_dialog()
    box = field._position_box
    assert box.accessibleName() == "Position"
    field._bar.select(0)
    box.setFocus()
    QApplication.processEvents()
    box.selectAll()
    QTest.keyClicks(box, "40")
    QTest.keyClick(box, key)
    assert field.value()[0][0] == 40
    assert dialog.isVisible()
    assert dialog.result() == 0
    dialog.close()
    dialog.deleteLater()


def test_the_focused_stops_bar_outlines_its_ramp_in_the_highlight(qapp):
    dialog, field = _shown_gradient_map_dialog()
    bar = field._bar
    rect = bar._bar_rect()
    corner = (round(rect.left()), round(rect.center().y()))
    highlight = bar.palette().highlight().color().rgb()
    field._colour.setFocus()
    QApplication.processEvents()
    assert bar.grab().toImage().pixelColor(*corner).rgb() != highlight
    bar.setFocus()
    QApplication.processEvents()
    assert bar.grab().toImage().pixelColor(*corner).rgb() == highlight
    dialog.close()
    dialog.deleteLater()


@pytest.mark.parametrize(
    ("key", "modifier"),
    [(Qt.Key_Return, Qt.NoModifier), (Qt.Key_Enter, Qt.KeypadModifier)],
    ids=["return", "enter"],
)
def test_enter_on_the_focused_stops_bar_opens_its_colour_and_keeps_the_dialog_open(
    qapp, monkeypatch, key, modifier
):
    """Positive control: reddens if the bar leaves Enter unaccepted, since the
    dialog's default button then takes the key and accepts the dialog."""
    asked: list = []

    def fake_get_colour(initial, _parent, _title, _options):
        asked.append(initial.getRgb())
        return QColor(1, 2, 3)

    monkeypatch.setattr(
        "daubed.ui.option_fields.QColorDialog.getColor", staticmethod(fake_get_colour)
    )
    dialog, field = _shown_gradient_map_dialog()
    bar = field._bar
    bar.setFocus()
    QApplication.processEvents()
    assert QApplication.focusWidget() is bar
    QTest.keyClick(bar, key, modifier)
    assert asked == [(0, 0, 0, 255)]
    assert field.value()[0] == (0, (1, 2, 3))
    assert dialog.isVisible()
    assert dialog.result() != QDialog.Accepted
    dialog.close()
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Stop sources and the landing histogram, through the dialog
# ----------------------------------------------------------------------


def test_the_base_offers_no_stop_sources_and_no_histogram(qapp):
    """Metallize answers neither, so its field lists only the verbs and keeps
    its height with a document open."""
    from ops_fixtures import rgba_doc

    from daubed.ops.metallize import MetallizeOperation
    from daubed.ui.gradient_stops_field import OptionGradientField

    assert _Stub().stops_sources("gradient", {}, None) == ()
    assert _Stub().stops_histogram("gradient", {}, rgba_doc(), {}) is None
    dialog = OperationDialog(MetallizeOperation(), rgba_doc())
    field = dialog.findChildren(OptionGradientField)[0]
    assert field._source_actions == [] and field._strip.isHidden()
    dialog.deleteLater()


def _gradient_map_dialog(document, **stored):
    from daubed.ops.gradient_map import GradientMapOperation
    from daubed.ui.gradient_stops_field import OptionGradientField

    operation = GradientMapOperation()
    for name, value in stored.items():
        operation.set_option(name, value)
    dialog = OperationDialog(operation, document)
    return dialog, dialog.findChildren(OptionGradientField)[0]


def test_the_palette_verb_takes_the_range_as_one_undo_step(qapp):
    from ops_fixtures import indexed_doc

    from daubed.core.gradient_map import canonical_stops, palette_ramp_stops

    document = indexed_doc()
    dialog, field = _gradient_map_dialog(document, first=1, last=6)
    menu = field._stops_button.menu()
    (action,) = field._source_actions
    assert menu.actions().index(action) < menu.actions().index(field._spread_action)
    assert action.isEnabled() and action.text() == "Stops from Palette Entries 1 to 6"
    before = field.value()
    action.trigger()
    expected = canonical_stops(palette_ramp_stops(document.palette, 1, 6))
    assert field.value() == expected and dialog._values["gradient"] == expected
    field.undo()
    assert field.value() == before and dialog._values["gradient"] == before
    dialog.deleteLater()


def test_the_palette_verb_is_greyed_with_its_reason_on_truecolour(qapp):
    from ops_fixtures import rgba_doc

    from daubed.ops.gradient_map import PALETTE_ON_TRUECOLOUR_REASON

    dialog, field = _gradient_map_dialog(rgba_doc())
    (action,) = field._source_actions
    assert not action.isEnabled()
    assert action.toolTip() == PALETTE_ON_TRUECOLOUR_REASON
    before = field.value()
    action.trigger()
    assert field.value() == before
    dialog.deleteLater()


def test_a_thirty_two_entry_range_copies_in_full(qapp):
    """Over the old cap of 16, so it needs the raised one end to end."""
    from ops_fixtures import indexed_doc

    from daubed.core.gradient_map import palette_ramp_stops
    from daubed.core.palette import Palette

    entries = np.zeros((32, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(32) * 8
    entries[:, 1] = 255 - np.arange(32) * 8
    entries[:, 3] = 255
    document = indexed_doc(Palette(entries=entries))
    dialog, field = _gradient_map_dialog(document, first=0, last=31)
    field._source_actions[0].trigger()
    assert len(field.value()) == 32
    assert field.value() == palette_ramp_stops(document.palette, 0, 31)
    dialog.deleteLater()


def test_the_verb_names_the_new_range_after_first_changes(qapp):
    """Positive control: reddens if `_set_value` stops refreshing the
    sources, since the verb would still name and copy the opening range."""
    from ops_fixtures import indexed_doc

    from daubed.core.gradient_map import palette_ramp_stops
    from daubed.ops.gradient_map import SOURCE_PALETTE

    document = indexed_doc()
    dialog, field = _gradient_map_dialog(document, source=SOURCE_PALETTE)
    assert field._source_actions[0].text() == "Stops from Palette Entries 0 to 7"
    dialog._resettable["first"][1].setValue(2)
    (action,) = field._source_actions
    assert action.text() == "Stops from Palette Entries 2 to 7"
    combo = dialog._resettable["source"][1]
    combo.setCurrentIndex(combo.findData("stops"))
    action.trigger()
    assert dialog._values["gradient"] == palette_ramp_stops(document.palette, 2, 7)
    dialog.deleteLater()


def _position_count_spy(monkeypatch) -> list:
    import daubed.core.histogram as histogram

    calls: list = []
    real = histogram.position_histogram

    def counting(document, positions_of, **kwargs):
        calls.append(positions_of)
        return real(document, positions_of, **kwargs)

    monkeypatch.setattr(histogram, "position_histogram", counting)
    return calls


def test_the_landing_strip_follows_offset_and_counts_once_per_channel(qapp, monkeypatch):
    """An Offset edit re-places the count without taking it again; a Map by
    edit counts a channel the first time it is chosen, and never again."""
    from ops_fixtures import rgba_doc

    from daubed.core.gradient_map import Placement, landing_histogram

    calls = _position_count_spy(monkeypatch)
    dialog, field = _gradient_map_dialog(rgba_doc(w=13, h=9))
    assert len(calls) == 1 and not field._strip.isHidden()
    opening = field._strip.counts.copy()
    assert opening.sum() > 0
    dialog._resettable["offset"][1].spin.setValue(40)
    assert len(calls) == 1
    assert np.array_equal(field._strip.counts, landing_histogram(opening, Placement(offset=40)))
    assert not np.array_equal(field._strip.counts, opening)
    # A reset re-places the same count too, and one already at default does nothing.
    dialog.reset_buttons["offset"].click()
    assert len(calls) == 1
    assert np.array_equal(field._strip.counts, opening)
    dialog.reset_buttons["offset"].click()
    assert len(calls) == 1
    channel = dialog._resettable["channel"][1]
    for name in ("red", "luma", "red", "hue", "red"):
        channel.setCurrentIndex(channel.findData(name))
    assert len(calls) == 3
    dialog.deleteLater()


def test_with_no_document_there_is_no_strip_and_no_source(qapp, monkeypatch):
    calls = _position_count_spy(monkeypatch)
    dialog, field = _gradient_map_dialog(None)
    assert field._strip.isHidden() and field._source_actions == []
    assert calls == []
    dialog.deleteLater()


def test_the_strip_adds_its_own_height_and_nothing_else(qapp):
    """A document shows the strip; with none the field is as tall as it was."""
    from ops_fixtures import rgba_doc

    from daubed.ui.gradient_stops_field import LandingStrip

    plain, plain_field = _gradient_map_dialog(None)
    shown, shown_field = _gradient_map_dialog(rgba_doc())
    assert (
        shown_field.sizeHint().height() - plain_field.sizeHint().height() == LandingStrip.HEIGHT
    )
    plain.deleteLater()
    shown.deleteLater()


# ----------------------------------------------------------------------
# Pick Colour from Image, through the dialog
# ----------------------------------------------------------------------


@pytest.fixture
def pick_offered(monkeypatch):
    """Mock only native capture: offscreen cannot acquire X11 grabs."""
    from daubed.ui import modal_pick

    monkeypatch.setattr(modal_pick, "picking_supported", lambda: True)
    held = set()

    def grab(kind):
        def set_grab(window, enabled):
            key = (window, kind)
            (held.add if enabled else held.remove)(key)
            return True
        return set_grab

    monkeypatch.setattr(QWindow, "setMouseGrabEnabled", grab("mouse"))
    monkeypatch.setattr(QWindow, "setKeyboardGrabEnabled", grab("keyboard"))
    yield held
    assert not held


def _pick_action(field):
    from daubed.ui.gradient_stops_field import PICK_LABEL

    found = [a for a in field._stops_button.menu().actions() if a.text() == PICK_LABEL]
    return found[0] if found else None


def test_the_dialog_offers_pick_only_when_handed_a_pick(qapp, pick_offered):
    from ops_fixtures import rgba_doc

    from daubed.ops.gradient_map import GradientMapOperation
    from daubed.ui.gradient_stops_field import OptionGradientField

    for pick, offered in ((None, False), (lambda point: (1, 2, 3), True)):
        dialog = OperationDialog(GradientMapOperation(), rgba_doc(), pick=pick)
        field = dialog.findChildren(OptionGradientField)[0]
        assert (_pick_action(field) is not None) is offered
        dialog.deleteLater()


def test_the_dialog_offers_no_pick_offscreen_unforced(qapp):
    from ops_fixtures import rgba_doc

    from daubed.ops.gradient_map import GradientMapOperation
    from daubed.ui.gradient_stops_field import OptionGradientField

    dialog = OperationDialog(GradientMapOperation(), rgba_doc(), pick=lambda point: (1, 2, 3))
    assert _pick_action(dialog.findChildren(OptionGradientField)[0]) is None
    dialog.deleteLater()


def test_a_pick_through_the_dialog_recolours_the_stop_as_one_step(qapp, pick_offered):
    dialog, field = _shown_gradient_map_dialog(pick=lambda point: (10, 20, 30))
    _pick_action(field).trigger()
    window = dialog.windowHandle()
    assert pick_offered == {(window, "mouse"), (window, "keyboard")}
    local = QPointF(-20, -20)
    point = QPointF(dialog.mapToGlobal(local.toPoint()))
    QApplication.sendEvent(window, QMouseEvent(
        QEvent.MouseButtonPress, local, point, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
    ))
    assert field.value()[0] == (0, (10, 20, 30))
    assert dialog.values()["gradient"] == field.value()
    assert len(field._undo) == 1
    assert not pick_offered and not field.picking
    assert dialog.isVisible()
    dialog.close()
    dialog.deleteLater()


def test_escape_during_a_pick_cancels_it_and_keeps_the_dialog_open(qapp, pick_offered):
    """Positive control: reddens if the field leaves Esc unaccepted, since
    `QDialog` then takes the key and rejects, losing every edit."""
    dialog, field = _shown_gradient_map_dialog(pick=lambda point: (10, 20, 30))
    finished: list = []
    dialog.finished.connect(finished.append)
    _pick_action(field).trigger()
    window = dialog.windowHandle()
    assert (window, "keyboard") in pick_offered
    QTest.keyClick(window, Qt.Key_Escape)
    assert not field.picking
    assert not pick_offered
    assert dialog.isVisible()
    assert finished == []
    dialog.close()
    dialog.deleteLater()


def test_closing_the_dialog_mid_pick_releases_the_grabs(qapp, pick_offered):
    dialog, field = _shown_gradient_map_dialog(pick=lambda point: (10, 20, 30))
    _pick_action(field).trigger()
    assert (dialog.windowHandle(), "mouse") in pick_offered
    dialog.reject()
    assert not field.picking
    assert not pick_offered
    dialog.deleteLater()


def _three_layer_rgba_doc():
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    rng = np.random.default_rng(11)
    layers = []
    for index in range(3):
        pixels = rng.integers(0, 256, size=(6, 8, 4), dtype=np.uint8)
        layers.append(Layer(pixels=pixels, name=f"L{index}"))
    document = Document(size=Size(8, 6), kind=PixelKind.RGBA8, layers=layers)
    document.active_index = 1
    return document


def _levels():
    from daubed.ops.levels import LevelsOperation
    from daubed.ui.levels_dialog import LevelsDialog

    operation = LevelsOperation()
    operation.set_option("rgb_out_white", 200)
    return LevelsDialog, operation


def _hue_saturation():
    from daubed.ops.hue_saturation import HueSaturationOperation
    from daubed.ui.hue_saturation_dialog import HueSaturationDialog

    operation = HueSaturationOperation()
    operation.set_option("hue", 30)
    return HueSaturationDialog, operation


def _blur():
    return OperationDialog, BlurOperation()


@pytest.mark.parametrize(
    "make", [_blur, _levels, _hue_saturation], ids=["generated", "levels", "hue_saturation"]
)
def test_a_dialog_given_layers_previews_every_one_and_without_them_the_active_one(qapp, make):
    """A run over the selected layers previews on all of them, so the dialog
    hands `layers=` through to its spec; without it the spec is the active
    layer's alone, as before."""
    from daubed.core.preview import LayersPreview

    document = _three_layer_rgba_doc()
    uids = [layer.uid for layer in document.layers]

    cls, operation = make()
    specs = []
    dialog = cls(operation, document, None, preview=specs.append, layers=[0, 2])
    assert isinstance(specs[-1], LayersPreview)
    assert [part.layer_uid for part in specs[-1].parts] == [uids[0], uids[2]]
    dialog.deleteLater()

    cls, operation = make()
    specs = []
    dialog = cls(operation, document, None, preview=specs.append)
    assert specs[-1] is not None and not isinstance(specs[-1], LayersPreview)
    assert specs[-1].layer_uid == uids[1]
    dialog.deleteLater()


class _StubUnits(Operation):
    """A degree slider, a percent box, a plain number, an option greyed by
    state and an unbuilt one, for where each number's unit is drawn."""

    name = "stub_units"
    title = "Stub Units"
    menu = "adjustments"
    status_tip = "A stub exercising units beside the boxes."

    GREY = "Greyed while Angle is negative."

    def options_schema(self):
        return (
            IntOption("angle", "Angle", -180, 180, 0, suffix=" deg", slider=True),
            IntOption("amount", "Amount", 0, 100, 50, suffix=" %"),
            IntOption("count", "Count", 1, 9, 3),
            FloatOption("scale", "Scale", 0.0, 8.0, 1.0, suffix=" px"),
            IntOption("later", "Later", 0, 9, 1, suffix=" %", unbuilt_reason="Not built yet."),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        if name == "amount" and self.option("angle") < 0:
            return OptionState(False, self.option(name), reason=self.GREY)
        return super().option_state(name, document)

    def apply(self, document, values) -> bool:
        return False


def _unit_rows(dialog):
    """`{option name: (number box, unit label)}` for every number row."""
    from daubed.ui.option_fields import ValueResetRow

    rows = {}
    for row in dialog.findChildren(ValueResetRow):
        if row.unit_label is not None:
            rows[row.field] = (row.field, row.unit_label)
    for field in dialog.findChildren(OptionSliderField):
        rows[field] = (field.spin, field.unit_label)
    return rows


def test_a_number_dialog_draws_units_beside_the_boxes_not_in_them(qapp):
    from PyQt5.QtWidgets import QSizePolicy

    from daubed.ui.option_fields import ValueResetRow

    dialog = OperationDialog(_StubUnits())
    rows = list(_unit_rows(dialog).values())
    texts = sorted(label.text() for _box, label in rows)
    assert texts == ["", "%", "%", "deg", "px"]
    assert all(box.suffix() == "" for box, _label in rows)
    # One width, so the boxes before them keep a shared right edge.
    widths = {label.minimumWidth() for _box, label in rows}
    assert len(widths) == 1 and widths.pop() > 0
    # A slider row carries its unit once, inside the field, not again on the row.
    slider = dialog.findChildren(OptionSliderField)[0]
    slider_row = slider.parent()
    assert isinstance(slider_row, ValueResetRow) and slider_row.unit_label is None
    # A bare box is held at its hint width, so the unit hugs the number.
    bare = [r for r in dialog.findChildren(ValueResetRow) if r.unit_label is not None]
    assert len(bare) == 4
    assert all(r.field.sizePolicy().horizontalPolicy() == QSizePolicy.Fixed for r in bare)
    dialog.deleteLater()


def test_a_greyed_number_greys_its_unit(qapp):
    dialog = OperationDialog(_StubUnits())
    angle = dialog.findChildren(OptionSliderField)[0]
    later_box, later_unit = next(
        (box, label) for box, label in _unit_rows(dialog).values()
        if label.text() == "%" and not box.isEnabled()
    )
    # Unbuilt: greyed from the start, before any row existed to follow it.
    assert not later_unit.isEnabled()
    amount_box, amount_unit = next(
        (box, label) for box, label in _unit_rows(dialog).values()
        if label.text() == "%" and box is not later_box
    )
    assert amount_unit.isEnabled()
    angle.setValue(-10)
    assert not amount_box.isEnabled() and not amount_unit.isEnabled()
    angle.setValue(10)
    assert amount_box.isEnabled() and amount_unit.isEnabled()
    assert amount_unit.toolTip() == amount_box.toolTip()
    dialog.deleteLater()


def _bleed_sprite():
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    pixels = np.zeros((10, 12, 4), dtype=np.uint8)
    pixels[3:7, 4:8] = (200, 40, 90, 255)
    return Document(
        size=Size(12, 10), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _whole(spec, document):
    from daubed.core.geometry import Rect

    return spec.render(Rect(0, 0, document.size.w, document.size.h))


def test_bleed_edges_dialog_offers_a_checked_preview_only_reveal(qapp):
    """The reveal reaches the preview and never `values()`, so OK commits a
    bleed with alpha untouched. Revert: drop the key from `_push_preview`,
    and the toggle no longer changes the render."""
    from daubed.ops.base import PREVIEW_REVEAL
    from daubed.ops.bleed_edges import BleedEdgesOperation

    document = _bleed_sprite()
    specs = []
    dialog = OperationDialog(BleedEdgesOperation(), document, None, preview=specs.append)
    box = dialog.reveal_box
    assert box is not None and box.isChecked() and box.isEnabled()
    assert box.text() == BleedEdgesOperation.preview_reveal[0]
    revealed = _whole(specs[-1], document)
    assert (revealed[2, 5, 3] == 255) and revealed[2, 5, :3].tolist() == [200, 40, 90]

    box.setChecked(False)
    hidden = _whole(specs[-1], document)
    assert hidden[2, 5, 3] == 0
    assert np.array_equal(hidden[:, :, :3], revealed[:, :, :3])

    box.setChecked(True)
    dialog.preview_box.setChecked(False)
    # Greyed but kept, so it comes back as it was.
    assert specs[-1] is None and not box.isEnabled() and box.isChecked()
    dialog.preview_box.setChecked(True)
    assert box.isEnabled() and _whole(specs[-1], document)[2, 5, 3] == 255
    assert PREVIEW_REVEAL not in dialog.values()


def test_bleed_edges_dialog_shows_its_note_above_the_form(qapp):
    from daubed.ops.bleed_edges import BleedEdgesOperation

    dialog = OperationDialog(BleedEdgesOperation(), _bleed_sprite(), None, preview=[].append)
    assert dialog.note_label is not None
    assert dialog.note_label.text() == BleedEdgesOperation.dialog_note
    assert dialog.layout().itemAt(0).widget() is dialog.note_label
    labels = [entry.label for entry in dialog._help_entries()]
    assert BleedEdgesOperation.preview_reveal[0] in labels


def test_an_operation_without_a_reveal_or_note_builds_neither(qapp):
    from ops_fixtures import rgba_doc

    dialog = OperationDialog(BlurOperation(), rgba_doc(), None, preview=[].append)
    assert dialog.reveal_box is None and dialog.note_label is None


@pytest.mark.parametrize("accepted", [True, False])
def test_bleed_edges_through_the_window_never_lands_the_reveal(window, monkeypatch, accepted):
    """OK with the reveal checked commits a plain bleed, alpha byte-identical;
    Cancel clears the preview and leaves the layer alone. Revert: have
    `values()` carry the reveal key, `apply` honour it and the window stop
    filtering values to the schema (a second guard), and alpha fails."""
    from daubed.ops.bleed_edges import BleedEdgesOperation

    document = _bleed_sprite()
    window._adopt_document(document, None, append=True)
    before = document.layers[0].pixels.copy()
    expected = _bleed_sprite()
    BleedEdgesOperation().apply(expected, {"distance": 4})
    previews = []
    real_preview = window._set_operation_preview
    monkeypatch.setattr(
        window, "_set_operation_preview", lambda spec: (previews.append(spec), real_preview(spec))
    )

    def exec_(dialog):
        assert dialog.reveal_box.isChecked()
        dialog._set_value("distance", 4)
        return QDialog.Accepted if accepted else QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", exec_)
    window._run_operation("bleed_edges")

    assert previews and previews[-1] is None
    pixels = window.document.layers[0].pixels
    assert np.array_equal(pixels[:, :, 3], before[:, :, 3])
    if accepted:
        assert np.array_equal(pixels, expected.layers[0].pixels)
    else:
        assert np.array_equal(pixels, before)


def test_without_a_preview_the_reveal_is_neither_built_nor_explained(qapp):
    from ops_fixtures import indexed_doc

    from daubed.ops.bleed_edges import BleedEdgesOperation

    dialog = OperationDialog(BleedEdgesOperation(), indexed_doc(), None, preview=[].append)
    assert dialog.preview_box is None and dialog.reveal_box is None
    labels = [entry.label for entry in dialog._help_entries()]
    assert BleedEdgesOperation.preview_reveal[0] not in labels
