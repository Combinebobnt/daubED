"""Image > Color Profile: the tag it shows, what it offers, and the window
recording the choice as one undo step.

The dialog's `exec_` is patched in every window test here: an unpatched modal
dialog would block the offscreen run.
"""

from __future__ import annotations

import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core import color_profile as cp
from daubed.core.color_profile import ColorProfile
from daubed.core.document import Document, SourceInfo
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.ui.color_profile_dialog import CONVERT_TIP, ColorProfileDialog
from daubed.ui.command_registry import by_id
from tests import icc_fixture

P3_ICC = icc_fixture.p3_profile()
P3 = ColorProfile(icc=P3_ICC)
TRANSPARENT = 5


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:] + "."


@pytest.fixture
def dialog_for(qapp):
    made = []

    def build(profile):
        dialog = ColorProfileDialog(profile)
        made.append(dialog)
        return dialog

    yield build
    for dialog in made:
        dialog.deleteLater()


# ----------------------------------------------------------------------
# The dialog
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "profile, tag",
    [
        (None, "Untagged (shown as sRGB)"),
        (cp.SRGB_TAG, "sRGB"),
        (P3, f"Display P3 (embedded profile, {len(P3_ICC)} bytes)"),
        (ColorProfile(gamma=45455), "Gamma 2.2 only"),
        (ColorProfile(iccp_payload=b"broken\x00\x00xx"), "Unreadable profile"),
    ],
)
def test_the_dialog_names_the_tag(dialog_for, profile, tag):
    assert dialog_for(profile).tag_label.text() == tag


def test_convert_is_offered_for_a_p3_tag_with_its_tip(dialog_for):
    dialog = dialog_for(P3)
    assert dialog.convert_button.isEnabled()
    assert dialog.convert_button.toolTip() == CONVERT_TIP
    assert dialog.convert_reason.isHidden()


@pytest.mark.parametrize(
    "profile, reason",
    [
        (None, cp.NOTHING_TO_CONVERT_UNTAGGED),
        (cp.SRGB_TAG, cp.NOTHING_TO_CONVERT_SRGB),
        (ColorProfile(gamma=55556), cp.CANNOT_CONVERT_CHUNKS_ONLY),
        (ColorProfile(iccp_payload=b"broken\x00\x00xx"), cp.CANNOT_CONVERT_UNREADABLE),
    ],
)
def test_a_greyed_convert_says_why(dialog_for, profile, reason):
    """A gamma-only tag is greyed with `conversion_refusal`'s sentence.

    Revert: enable the button whatever `convert_unavailable` says.
    """
    dialog = dialog_for(profile)
    assert not dialog.convert_button.isEnabled()
    assert dialog.convert_reason.text() == sentence(reason)
    assert not dialog.convert_reason.isHidden()
    assert dialog.convert_button.toolTip() == sentence(reason)


def test_the_assign_choice_already_in_force_is_greyed(dialog_for):
    untagged = dialog_for(None)
    assert not untagged.untagged_button.isEnabled()
    assert untagged.srgb_button.isEnabled()
    srgb = dialog_for(cp.SRGB_TAG)
    assert srgb.untagged_button.isEnabled()
    assert not srgb.srgb_button.isEnabled()


def test_each_button_reads_back_its_choice(dialog_for):
    dialog = dialog_for(P3)
    dialog.untagged_button.click()
    assert dialog.result() == QDialog.Accepted
    assert dialog.choice() == ("assign", None)

    dialog = dialog_for(P3)
    dialog.srgb_button.click()
    assert dialog.choice() == ("assign", cp.SRGB_TAG)

    dialog = dialog_for(P3)
    dialog.convert_button.click()
    assert dialog.choice() == ("convert", None)

    dialog = dialog_for(P3)
    dialog.reject()
    assert dialog.choice() is None


def test_an_rgb_icc_file_is_assigned(dialog_for, tmp_path, monkeypatch):
    path = tmp_path / "p3.icc"
    path.write_bytes(P3_ICC)
    dialog = dialog_for(None)
    monkeypatch.setattr(dialog, "ask_icc_path", lambda: str(path))
    dialog.icc_button.click()
    assert dialog.choice() == ("assign", P3)


def test_a_refused_icc_file_keeps_the_dialog_open_with_the_reason(
    dialog_for, tmp_path, monkeypatch
):
    path = tmp_path / "cmyk.icc"
    path.write_bytes(icc_fixture.header_only_profile(b"CMYK"))
    dialog = dialog_for(None)
    monkeypatch.setattr(dialog, "ask_icc_path", lambda: str(path))
    dialog.icc_button.click()
    assert dialog.choice() is None
    assert dialog.result() != QDialog.Accepted
    assert not dialog.refusal_label.isHidden()
    assert dialog.refusal_label.text() == sentence(
        cp.ICC_FILE_NOT_RGB.format(space="CMYK")
    )


def test_a_cancelled_or_missing_icc_file_assigns_nothing(dialog_for, tmp_path, monkeypatch):
    dialog = dialog_for(None)
    monkeypatch.setattr(dialog, "ask_icc_path", lambda: "")
    dialog.icc_button.click()
    assert dialog.choice() is None and dialog.refusal_label.isHidden()

    monkeypatch.setattr(dialog, "ask_icc_path", lambda: str(tmp_path / "gone.icc"))
    dialog.icc_button.click()
    assert dialog.choice() is None
    assert dialog.refusal_label.text().startswith("Cannot read ")


# ----------------------------------------------------------------------
# The window
# ----------------------------------------------------------------------


@pytest.fixture
def answer(monkeypatch):
    """Stand in for `exec_`: record the tag the dialog opened on, then press
    `button` (None closes it)."""
    state = SimpleNamespace(seen=[], button=None)

    def fake_exec(dialog):
        state.seen.append(dialog.tag_label.text())
        if state.button is None:
            dialog.reject()
        else:
            getattr(dialog, state.button).click()
        return dialog.result()

    monkeypatch.setattr(ColorProfileDialog, "exec_", fake_exec)
    return state


def p3_rgba_document() -> Document:
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    pixels[...] = (200, 120, 80, 77)
    iccp = b"Display P3\x00\x00" + zlib.compress(P3_ICC)
    document = Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels)],
        color_profile=ColorProfile(icc=P3_ICC, icc_name="Display P3", iccp_payload=iccp),
        source=SourceInfo(
            color_type=6, bit_depth=8, chunk_order=("iCCP",), ancillary=(("iCCP", iccp),)
        ),
        warnings=[cp.TAGGED_WARNING.format(description="Display P3")],
    )
    document.validate()
    return document


def p3_indexed_document() -> Document:
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[2] = (240, 0, 0, 255)
    entries[3] = (250, 0, 0, 255)
    entries[TRANSPARENT] = (40, 50, 60, 0)
    pixels = np.array([[2, 3], [TRANSPARENT, 1]], dtype=np.uint8)
    return Document(
        size=Size(2, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=Palette(entries=entries, trns_length=TRANSPARENT + 1),
        color_profile=P3,
    )


def test_the_command_is_registered_unbound_and_sits_in_the_image_menu(window):
    row = by_id()["image-color-profile"]
    assert (row.label, row.default) == ("Color Profile...", "")
    action = window._actions["image-color-profile"]
    assert action.shortcut().isEmpty()
    assert action.statusTip()


def test_the_command_is_greyed_with_nothing_open(window):
    """Revert: drop it from `_update_document_actions`' open-document list."""
    action = window._actions["image-color-profile"]
    assert not action.isEnabled()
    window._adopt_document(p3_rgba_document(), None)
    assert action.isEnabled()


def test_convert_from_the_window_is_one_step_with_its_result_line(window, answer):
    document = p3_rgba_document()
    window._adopt_document(document, None)
    answer.button = "convert_button"

    window._actions["image-color-profile"].trigger()

    assert answer.seen == [f"Display P3 (embedded profile, {len(P3_ICC)} bytes)"]
    assert document.color_profile is None
    assert document.history.undo_description == "Convert to sRGB"
    assert window.status_message == "Converted to sRGB."
    assert window.windowTitle().startswith("*")
    assert cp.TAGGED_WARNING.format(description="Display P3") not in document.warnings

    window.undo()
    assert document.color_profile.description == "Display P3"
    assert np.array_equal(document.layers[0].pixels[0, 0], (200, 120, 80, 77))


def test_an_indexed_convert_reports_its_collisions(window, answer):
    document = p3_indexed_document()
    window._adopt_document(document, None)
    answer.button = "convert_button"

    window._actions["image-color-profile"].trigger()

    assert window.status_message == cp.SrgbConversion(indexed=True, collisions=2).message
    assert window.status_message.startswith("Converted the palette to sRGB; 2 palette")
    assert np.array_equal(
        document.layers[0].pixels, np.array([[2, 3], [TRANSPARENT, 1]], dtype=np.uint8)
    )


def test_assign_from_the_window_is_one_step_and_changes_no_colour(window, answer):
    document = p3_rgba_document()
    window._adopt_document(document, None)
    pixels = document.layers[0].pixels.copy()
    answer.button = "untagged_button"

    window._actions["image-color-profile"].trigger()

    assert document.color_profile is None
    assert document.source.ancillary == ()
    assert np.array_equal(document.layers[0].pixels, pixels)
    assert document.history.undo_description == "Assign Color Profile"
    assert window.status_message == "Removed the colour profile tag; no colour changed."
    assert window.windowTitle().startswith("*")

    window.undo()
    assert document.color_profile.description == "Display P3"
    assert [n for n, _ in document.source.ancillary] == ["iCCP"]


def test_assign_srgb_says_what_it_tagged(window, answer):
    window._adopt_document(p3_rgba_document(), None)
    answer.button = "srgb_button"
    window._actions["image-color-profile"].trigger()
    assert window.status_message == "Tagged as sRGB; no colour changed."


def test_close_records_nothing(window, answer):
    document = p3_rgba_document()
    window._adopt_document(document, None)
    window._actions["image-color-profile"].trigger()
    assert answer.seen
    assert not document.history.can_undo
    assert document.color_profile.description == "Display P3"


def test_the_canvas_shows_the_converted_colours_and_their_undo_and_redo(window, qapp, answer):
    """The layers keep their uids through Convert at a fresh revision, so the
    canvas must still redraw from the new pixels rather than a cache keyed on
    the old ones. Two layers, the top one partly transparent."""
    from tests.display_oracle import assert_display_matches
    from tests.test_canvas_widget import render_to_image

    size = Size(12, 10)
    ys, xs = np.mgrid[0 : size.h, 0 : size.w]
    bottom = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    bottom[..., 0], bottom[..., 1], bottom[..., 2] = 255 - xs * 20, ys * 25, 90
    bottom[..., 3] = 255
    top = np.zeros_like(bottom)
    top[2:8, 1:5] = (40, 230, 60, 180)
    document = Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=bottom, name="Bottom"), Layer(pixels=top, name="Top")],
        color_profile=P3,
    )
    window._adopt_document(document, None)
    window.show()
    qapp.processEvents()
    answer.button = "convert_button"

    def check_display():
        render_to_image(window.canvas)
        assert_display_matches(window.canvas._item._compositor._buffer.array, document)

    check_display()
    commands_before = document.layers[0].pixels.copy()
    window.show_color_profile()
    assert not np.array_equal(document.layers[0].pixels, commands_before)
    check_display()
    window._actions["edit-undo"].trigger()
    np.testing.assert_array_equal(document.layers[0].pixels, commands_before)
    check_display()
    window._actions["edit-redo"].trigger()
    assert not np.array_equal(document.layers[0].pixels, commands_before)
    check_display()


def test_an_armed_convert_from_the_window_undoes_and_redoes_as_one_step(window, answer):
    """An indexed P3 image opened as truecolour: Convert also converts the
    palette it saves back into, and one Undo puts both back."""
    from daubed.core.history import commands

    document = p3_indexed_document()
    commands.convert_to_rgba(document, restore_on_save=True)
    document.history.clear()
    window._adopt_document(document, None)
    pixels, former = document.layers[0].pixels.copy(), document.former_palette
    answer.button = "convert_button"

    window._actions["image-color-profile"].trigger()

    assert window.status_message == (
        "Converted to sRGB; 2 remembered palette entries that differed now share a colour."
    )
    converted = document.former_palette
    assert converted is not former
    assert document.history.undo_description == "Convert to sRGB"

    window.undo()
    np.testing.assert_array_equal(document.layers[0].pixels, pixels)
    assert document.former_palette is former
    assert document.color_profile == P3
    assert not document.history.can_undo

    window._actions["edit-redo"].trigger()
    assert document.former_palette is converted
    assert document.color_profile is None
    assert not np.array_equal(document.layers[0].pixels, pixels)


def test_the_layer_thumbnail_follows_a_convert_and_its_undo(window, qapp, answer):
    """The thumbnail cache keys on uid and revision, so a converted layer
    sharing both with the one it replaced would keep its old picture.

    Revert: build the converted layers with `keep_uid=True`; the thumbnail
    still shows the unconverted colour.
    """
    from daubed.ui.layers_panel import LayersPanel

    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    pixels[...] = (240, 0, 0, 255)
    pixels[:, :5] = (20, 200, 40, 255)
    document = Document(
        size=Size(16, 16),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Only")],
        color_profile=P3,
    )
    window._adopt_document(document, None)
    panel = window.layers_panel

    def thumbnail(of_panel):
        of_panel.render_pending()
        item = of_panel.list.item(of_panel._row_for(document.active_index))
        box = of_panel.thumbnail_box
        return item.icon().pixmap(box, box).toImage()

    def fresh():
        reference = LayersPanel(box=panel.thumbnail_box)
        try:
            reference.set_document(document)
            return thumbnail(reference)
        finally:
            reference.deleteLater()

    before = thumbnail(panel)
    assert before == fresh()
    answer.button = "convert_button"
    window._actions["image-color-profile"].trigger()
    after = thumbnail(panel)
    assert after == fresh()
    assert after != before
    window._actions["edit-undo"].trigger()
    assert thumbnail(panel) == fresh() == before
