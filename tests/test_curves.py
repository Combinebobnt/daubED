"""The Curves operation: its modes on a real document, its Alpha refusal on
an indexed one, and the preview seam it is the first consumer of.

`tests/test_tone_curve.py` owns the arithmetic. What is checked here is the
shell around it: which space an edit runs in, what is recorded, what the
dialog is told to grey, and the negative half of the preview (that having one
up moves nothing anything else can see).
"""

from __future__ import annotations

import numpy as np
import pytest
from ops_fixtures import indexed_doc, rgba_doc

from daubed.core.flatten import flatten_rgba
from daubed.core.geometry import Rect
from daubed.core.preview import preview_for, previewed_window
from daubed.core.selection import Selection
from daubed.core.tone_curve import ALPHA_MODE, IDENTITY, MODE_CHANNELS, default_curves
from daubed.ops.curves import ALPHA_ON_INDEXED_REASON, CurvesOperation, default_value
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
from daubed.render.compositor import document_fingerprint


def _value(mode="rgb", style="line", **curves) -> dict:
    channels = default_curves()
    channels.update(curves)
    return {"mode": mode, "style": style, "channels": channels}


DARKEN = ((0, 0), (128, 64), (255, 255))


# ----------------------------------------------------------------------
# Registration and schema
# ----------------------------------------------------------------------


def test_curves_declares_exactly_one_compound_option():
    schema = CurvesOperation().options_schema()
    assert len(schema) == 1
    assert schema[0].name == "curve"


def test_the_default_is_every_channel_at_the_identity():
    value = default_value()
    assert value["mode"] == "rgb"
    assert set(value["channels"].values()) == {IDENTITY}


def test_curves_is_registered_under_adjustments():
    from daubed.ops import MENU_ADJUSTMENTS, OPERATIONS

    assert OPERATIONS["curves"] is CurvesOperation
    assert CurvesOperation.menu == MENU_ADJUSTMENTS


# ----------------------------------------------------------------------
# Availability and the Alpha refusal
# ----------------------------------------------------------------------


def test_a_selection_on_an_indexed_document_is_refused_with_a_reason():
    document = indexed_doc()
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = CurvesOperation().availability(document)
    assert not availability.enabled
    assert availability.reason == SELECTION_ON_INDEXED_REASON


def test_alpha_mode_is_greyed_on_an_indexed_document_and_names_its_reason():
    """The positive control for alpha mode.

    An indexed palette's alpha column is its tRNS chunk, so a curve over it
    would rewrite which entries are transparent.
    """
    operation = CurvesOperation()
    state = operation.option_state("curve", indexed_doc())
    assert state.enabled
    assert state.disabled_choices == ((ALPHA_MODE, ALPHA_ON_INDEXED_REASON),)
    assert "transparency chunk" in ALPHA_ON_INDEXED_REASON


def test_nothing_is_greyed_on_a_truecolour_document():
    state = CurvesOperation().option_state("curve", rgba_doc())
    assert state.disabled_choices == ()


def test_a_stored_alpha_mode_is_shown_as_the_default_mode_on_an_indexed_document():
    """Greying the entry is only half of it: a combo still reading Alpha
    while the operation was about to run something else is the
    widget-that-lies failure `OptionState` exists to prevent."""
    operation = CurvesOperation()
    operation.set_option("curve", _value(mode=ALPHA_MODE))
    assert operation.option("curve")["mode"] == ALPHA_MODE
    assert operation.option_state("curve", indexed_doc()).value["mode"] == "rgb"


def test_a_stored_alpha_mode_is_not_what_an_indexed_apply_runs():
    """The path `option_state` alone does not cover: `OperationDialog` seeds
    its working copy from the *stored* values and only overwrites a key a
    field reports an edit on, so accepting without touching the mode combo
    hands back the alpha the widget never displayed."""
    operation = CurvesOperation()
    document = indexed_doc()
    before_alpha = np.array(document.palette.entries)[:, 3].copy()
    operation.apply(document, {"curve": _value(mode=ALPHA_MODE, red=DARKEN, alpha=DARKEN)})
    np.testing.assert_array_equal(np.array(document.palette.entries)[:, 3], before_alpha)


# ----------------------------------------------------------------------
# Apply: which space, and what is recorded
# ----------------------------------------------------------------------


def test_an_identity_curve_records_nothing():
    for document in (indexed_doc(), rgba_doc()):
        assert CurvesOperation().apply(document, {"curve": _value()}) is False
        assert not document.history.can_undo


def test_an_indexed_apply_edits_the_palette_and_leaves_the_indices_alone():
    document = indexed_doc()
    indices = document.layers[0].pixels.copy()
    before = np.array(document.palette.entries).copy()

    assert CurvesOperation().apply(document, {"curve": _value(red=DARKEN)}) is True
    np.testing.assert_array_equal(document.layers[0].pixels, indices)
    entries = np.array(document.palette.entries)
    assert not np.array_equal(entries[:, 0], before[:, 0])
    np.testing.assert_array_equal(entries[:, 1:], before[:, 1:])


def test_an_indexed_apply_preserves_the_palette_length_and_trns():
    document = indexed_doc()
    length, trns = len(document.palette), document.palette.trns_length
    CurvesOperation().apply(document, {"curve": _value(red=DARKEN, green=DARKEN, blue=DARKEN)})
    assert len(document.palette) == length
    assert document.palette.trns_length == trns


def test_a_truecolour_apply_leaves_alpha_alone_in_a_colour_mode():
    document = rgba_doc()
    alpha = document.layers[0].pixels[:, :, 3].copy()
    assert CurvesOperation().apply(document, {"curve": _value(red=DARKEN)}) is True
    np.testing.assert_array_equal(document.layers[0].pixels[:, :, 3], alpha)


def test_alpha_mode_rewrites_alpha_and_leaves_colour_alone():
    document = rgba_doc()
    rgb = document.layers[0].pixels[:, :, :3].copy()
    alpha = document.layers[0].pixels[:, :, 3].copy()
    value = {"curve": _value(mode=ALPHA_MODE, alpha=DARKEN)}
    assert CurvesOperation().apply(document, value) is True
    np.testing.assert_array_equal(document.layers[0].pixels[:, :, :3], rgb)
    assert not np.array_equal(document.layers[0].pixels[:, :, 3], alpha)


def test_an_apply_records_one_undoable_step():
    document = rgba_doc()
    CurvesOperation().apply(document, {"curve": _value(red=DARKEN)})
    assert document.history.can_undo
    before = document.layers[0].pixels.copy()
    document.history.undo(document)
    assert not np.array_equal(document.layers[0].pixels, before)


# ----------------------------------------------------------------------
# The preview seam
# ----------------------------------------------------------------------


def test_alpha_mode_previews_through_the_alpha_hook_and_not_the_colour_one():
    """An `RgbTransform` never sees alpha, so the colour hook stays None in
    Alpha mode and the alpha hook answers instead."""
    operation = CurvesOperation()
    values = {"curve": _value(mode=ALPHA_MODE, alpha=DARKEN)}
    assert operation.preview_transform(values, rgba_doc()) is None
    assert operation.preview_alpha_transform(values, rgba_doc()) is not None


@pytest.mark.parametrize("mode", ["rgb", "luminosity", "hsv", "cmyk"])
def test_a_colour_mode_sets_no_alpha_transform(mode):
    values = {"curve": _value(mode=mode, red=DARKEN)}
    assert CurvesOperation().preview_alpha_transform(values, rgba_doc()) is None


def test_a_stored_alpha_mode_previews_no_alpha_on_an_indexed_document():
    """`_effective` has already left Alpha mode there, the same as `apply`."""
    values = {"curve": _value(mode=ALPHA_MODE, alpha=DARKEN)}
    operation = CurvesOperation()
    assert operation.preview_alpha_transform(values, indexed_doc()) is None
    assert operation.preview_transform(values, indexed_doc()) is not None


@pytest.mark.parametrize("selected", [False, True], ids=["whole", "selection"])
@pytest.mark.parametrize("style", ["line", "spline"])
def test_an_alpha_mode_preview_renders_what_applying_for_real_produces(style, selected):
    operation = CurvesOperation()
    values = {"curve": _value(mode=ALPHA_MODE, style=style, alpha=DARKEN)}
    selection = Selection.from_rect(Rect(1, 1, 3, 2)) if selected else None
    document = rgba_doc()
    document.selection = selection
    rect = Rect(0, 0, document.size.w, document.size.h)
    previewed = previewed_window(document, preview_for(operation, values, document), rect)

    applied = rgba_doc()
    applied.selection = selection
    assert operation.apply(applied, values)
    np.testing.assert_array_equal(
        previewed, flatten_rgba(applied.layers, applied.size, rect=rect)
    )


@pytest.mark.parametrize("mode", ["rgb", "luminosity", "hsv", "cmyk"])
def test_every_colour_mode_offers_a_transform(mode):
    operation = CurvesOperation()
    document = rgba_doc()
    curves = {name: DARKEN for name, _ in MODE_CHANNELS[mode]}
    transform = operation.preview_transform(
        {"curve": _value(mode=mode, **curves)}, document
    )
    assert transform is not None
    sample = np.array([[10, 120, 240]], dtype=np.uint8)
    assert transform(sample).shape == sample.shape


@pytest.mark.parametrize("mode", ["rgb", "luminosity", "hsv", "cmyk"])
def test_a_preview_renders_what_applying_for_real_produces(mode):
    """The half that makes a preview trustworthy: the picture the user judges
    the result from has to *be* the result."""
    operation = CurvesOperation()
    values = {"curve": _value(mode=mode, red=DARKEN, luminosity=DARKEN, hue=DARKEN, cyan=DARKEN)}
    document = rgba_doc()
    rect = Rect(0, 0, document.size.w, document.size.h)
    previewed = previewed_window(document, preview_for(operation, values, document), rect)

    applied = rgba_doc()
    CurvesOperation().apply(applied, values)
    np.testing.assert_array_equal(
        previewed, flatten_rgba(applied.layers, applied.size, rect=rect)
    )


def test_a_preview_moves_nothing_anything_else_can_see():
    """The positive control for preview, and it is a negative one: while a
    preview is up, the layer revision, the document revision, the undo count
    and the fingerprint are all exactly where they were.

    There is no restore step to check, because nothing is ever written.
    """
    operation = CurvesOperation()
    document = rgba_doc()
    layer = document.layers[document.active_index]
    before = (
        layer.revision,
        document.revision,
        len(document.history.undo_items()),
        document_fingerprint(document),
    )

    spec = preview_for(operation, {"curve": _value(red=DARKEN)}, document)
    assert spec is not None
    previewed_window(document, spec, Rect(0, 0, document.size.w, document.size.h))

    assert (
        layer.revision,
        document.revision,
        len(document.history.undo_items()),
        document_fingerprint(document),
    ) == before


def test_an_operation_with_no_preview_hook_still_yields_none():
    """A stub rather than a registered operation, since the registered ones
    opt in to previewing one by one."""
    from daubed.ops.base import Operation

    class _NoHooks(Operation):
        name = "no_hooks"

        def apply(self, document, values) -> bool:
            return False

    assert preview_for(_NoHooks(), {"brightness": 40}, rgba_doc()) is None


# ----------------------------------------------------------------------
# The live-preview wiring: the generated dialog pushes, and the window clears
# ----------------------------------------------------------------------


def _pushes(document):
    """Open a Curves `OperationDialog` against a spy, and hand back both."""
    from daubed.ui.operation_dialog import OperationDialog

    seen: list = []
    dialog = OperationDialog(CurvesOperation(), document, None, preview=seen.append)
    return dialog, seen


def test_the_dialog_pushes_a_preview_the_moment_it_opens(qapp):
    """The fields open on the operation's last-used values, not its defaults,
    so a preview that waited for the first edit would leave the canvas
    disagreeing with the controls beside it."""
    dialog, seen = _pushes(rgba_doc())
    assert len(seen) == 1
    assert seen[0] is not None


def test_an_edit_pushes_a_fresh_preview(qapp):
    dialog, seen = _pushes(rgba_doc())
    field = dialog._resettable["curve"][1]
    field.curve_changed.emit(_value(red=DARKEN))
    assert len(seen) == 2
    assert seen[-1] is not seen[0]


def test_restore_defaults_pushes_a_preview_of_its_own(qapp):
    """The path no field change signal fires on: `_restore_defaults` writes
    `_values` directly, so a preview left to the fields would keep showing
    the values the user just discarded."""
    dialog, seen = _pushes(rgba_doc())
    dialog._restore_defaults()
    assert len(seen) == 2
    assert seen[-1] is not None


def test_cancelling_an_edited_curve_restores_the_canvas_and_records_nothing(
    window, qapp, tmp_path, monkeypatch
):
    """A real control-point edit reaches the canvas while the dialog is up;
    Cancel must put back the unedited picture and leave no undo item."""
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication, QDialog

    from daubed.io import png_doc
    from daubed.ui.operation_dialog import OperationDialog
    from tests.display_oracle import assert_display_matches
    from tests.test_canvas_widget import render_to_image

    path = tmp_path / "truecolour.png"
    png_doc.save(rgba_doc(w=24, h=16), path)
    window.load_path(path)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    document = window.document
    pixels = document.layers[0].pixels.copy()
    qapp.processEvents()
    before = render_to_image(window.canvas)
    during = []

    def edit_then_cancel(self):
        self._resettable["curve"][1].curve_changed.emit(_value(red=DARKEN))
        qapp.processEvents()
        during.append(render_to_image(window.canvas))
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", edit_then_cancel)
    window.run_operation("curves")
    qapp.processEvents()

    assert during[0] != before, "the edit never reached the canvas"
    assert window.canvas.preview is None
    assert render_to_image(window.canvas) == before
    np.testing.assert_array_equal(document.layers[0].pixels, pixels)
    assert document.history.undo_items() == ()
    assert_display_matches(window.canvas._item._compositor._buffer.array, document)


def test_a_dialog_with_no_preview_callable_pushes_nothing(qapp):
    """The 3-argument construction every caller but `run_operation` uses."""
    from daubed.ui.operation_dialog import OperationDialog

    OperationDialog(CurvesOperation(), rgba_doc(), None)  # must not raise


def test_the_generated_dialog_meets_the_custom_dialog_contract():
    """So `run_operation` can open either kind through one path and clear the
    preview in one `finally`."""
    import inspect

    from daubed.ui.operation_dialog import OperationDialog

    parameters = inspect.signature(OperationDialog.__init__).parameters
    assert parameters["preview"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["preview"].default is None
    assert parameters["document"].default is None
    assert parameters["parent"].default is None
