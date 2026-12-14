"""The theme editor dialog on its own: seeding, editing, the preview and what
it hands back. Saving it from Settings is in `test_settings_dialog.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QDialog

from daubed import theme_store
from daubed.ui import theme_editor, themes
from daubed.ui.theme import apply_theme
from daubed.ui.theme_editor import CONTRAST_HEADING, ThemeEditorDialog


def _light_colours() -> dict[str, str]:
    return themes.colours_of(themes.LIGHT.palette())


def _canvas() -> dict[str, str]:
    return themes.canvas_colours_of(themes.LIGHT_CANVAS)


@pytest.fixture
def editor(qapp):
    dialog = ThemeEditorDialog("Mine", _light_colours(), _canvas())
    yield dialog
    dialog.close()
    dialog.deleteLater()


def type_hex(editor, key: str, text: str) -> None:
    """Replace `key`'s hex field text by typing, as a user does, then leave
    the field."""
    field = editor.hex_fields[key]
    field.selectAll()
    QTest.keyClicks(field, text)
    field.editingFinished.emit()


@pytest.mark.parametrize(
    "colours",
    [_light_colours, lambda: dict(themes._MIST_COLOURS)],
    ids=["light-built-by-fusion", "mist-hand-written"],
)
def test_each_field_shows_the_seed(qapp, colours):
    seed = colours()
    dialog = ThemeEditorDialog("Seeded", seed, _canvas())
    try:
        shown = {key: dialog.hex_fields[key].text() for key in theme_store.COLOUR_KEYS}
        assert shown == seed
        canvas = {key: dialog.hex_fields[key].text() for key in theme_store.CANVAS_KEYS}
        assert canvas == _canvas()
        assert dialog.name_edit.text() == "Seeded"
    finally:
        dialog.deleteLater()


def test_every_key_has_a_plain_label(editor):
    assert tuple(theme_editor.COLOUR_LABELS) == theme_store.COLOUR_KEYS
    assert tuple(theme_editor.CANVAS_LABELS) == theme_store.CANVAS_KEYS
    assert theme_editor.COLOUR_LABELS["highlight"] == "Selected text background"


def test_the_editor_opens_at_the_size_it_declares(editor, qapp):
    """A minimum over the declared size would silently override it, as the
    Settings dialog's own size test explains."""
    editor.show()
    qapp.processEvents()
    hint = editor.minimumSizeHint()
    assert hint.width() <= theme_editor.DEFAULT_SIZE[0]
    assert hint.height() <= theme_editor.DEFAULT_SIZE[1]
    assert (editor.width(), editor.height()) == theme_editor.DEFAULT_SIZE


def test_what_the_fields_show_survives_a_save_and_read(editor, tmp_path):
    type_hex(editor, "window", "#123456")
    type_hex(editor, "checker_dark", "abcdef")
    file = editor.result_file()
    assert file.stem == "" and file.path == Path()

    kept = theme_store.save(file, tmp_path / "themes", known=[])
    read = theme_store.read(kept.path)

    assert read.name == "Mine"
    assert read.colours == {
        key: editor.hex_fields[key].text() for key in theme_store.COLOUR_KEYS
    }
    assert read.canvas == {
        key: editor.hex_fields[key].text() for key in theme_store.CANVAS_KEYS
    }
    assert read.colours["window"] == "#123456"
    assert read.canvas["checker_dark"] == "#abcdef"


def test_the_preview_follows_an_edit(editor):
    """Compared by `.rgb()`: a palette role and a hex colour can be the same
    colour in different specs, and `QColor ==` compares the spec."""
    type_hex(editor, "window", "#123456")
    type_hex(editor, "tooltip_base", "#654321")
    assert editor.preview.palette().color(QPalette.Window).rgb() == QColor("#123456").rgb()
    tip = editor.preview_tooltip.palette().color(QPalette.Window)
    assert tip.rgb() == QColor("#654321").rgb()


def test_each_rows_controls_are_named_for_their_row(editor):
    labels = {**theme_editor.COLOUR_LABELS, **theme_editor.CANVAS_LABELS}
    names = set()
    for key, label in labels.items():
        button, field = editor.colour_buttons[key], editor.hex_fields[key]
        assert label in button.accessibleName() and label in field.accessibleName()
        names |= {button.accessibleName(), field.accessibleName()}
    assert len(names) == 2 * len(labels)


def test_the_preview_widgets_follow_an_edit_under_a_themed_app(qapp):
    """The app's style sheet stops a parent's palette at its children, so an
    unthemed run passes even when the field, list and link keep the app's
    colours. Themed first, as the running program always is."""
    apply_theme(qapp, themes.STEEL.name)
    dialog = ThemeEditorDialog("Mine", _light_colours(), _canvas())
    try:
        type_hex(dialog, "base", "#00ff00")
        type_hex(dialog, "link", "#ff8800")
        green = QColor("#00ff00").rgb()
        assert dialog.preview_field.palette().color(QPalette.Base).rgb() == green
        assert dialog.preview_list.palette().color(QPalette.Base).rgb() == green
        # Painted, not the palette role: rich text ignores the label's Link role.
        label = dialog.preview_link
        label.resize(label.sizeHint())
        image = label.grab().toImage()
        orange = sum(
            1
            for y in range(image.height())
            for x in range(image.width())
            if QColor(image.pixel(x, y)).getRgb()[:3] == (0xFF, 0x88, 0x00)
        )
        assert orange > 0
    finally:
        dialog.close()
        dialog.deleteLater()


def test_the_canvas_strip_paints_the_edited_backdrop(editor):
    type_hex(editor, "backdrop", "#203040")
    strip = editor.canvas_preview
    strip.resize(200, 72)
    image = strip.grab().toImage()
    assert QColor(image.pixel(1, 1)).rgb() == QColor("#203040").rgb()


def test_a_contrast_note_shows_for_unreadable_text_and_not_for_a_built_in(editor):
    assert editor.contrast_note.isHidden()
    type_hex(editor, "text", editor.value("base"))
    assert not editor.contrast_note.isHidden()
    assert editor.contrast_note.text().startswith(CONTRAST_HEADING)
    assert "Text: 1.00:1" in editor.contrast_note.text()
    # Advisory only, as on import.
    assert editor.save_button.isEnabled()


@pytest.mark.parametrize("bad", ["#12345", "zzzzzz"])
def test_an_unreadable_hex_entry_changes_nothing_and_holds_save(editor, bad):
    before = editor.value("window")
    type_hex(editor, "window", bad)
    assert editor.value("window") == before
    assert editor.is_invalid("window")
    assert not editor.save_button.isEnabled()
    assert editor.result_file().colours["window"] == before

    type_hex(editor, "window", "a0b0c0")
    assert editor.value("window") == "#a0b0c0"
    assert not editor.is_invalid("window")
    assert editor.save_button.isEnabled()


def test_save_is_greyed_while_the_name_is_blank(editor):
    assert editor.save_button.isEnabled()
    editor.name_edit.setText("   ")
    assert not editor.save_button.isEnabled()
    editor.name_edit.setText("  Back  ")
    assert editor.save_button.isEnabled()
    assert editor.result_file().name == "Back"


@pytest.mark.parametrize("field", ["hex", "name"])
def test_enter_in_a_field_commits_it_and_leaves_the_editor_open(editor, qapp, field):
    """Shown, because the button box makes Save the default button only then."""
    editor.show()
    qapp.processEvents()
    assert editor.save_button.isDefault()
    edit = editor.hex_fields["window"] if field == "hex" else editor.name_edit
    edit.setFocus()
    qapp.processEvents()
    assert editor.focusWidget() is edit
    edit.selectAll()
    QTest.keyClicks(edit, "a0b0c0")
    QTest.keyClick(edit, Qt.Key_Return)
    assert editor.isVisible()
    assert editor.result() != QDialog.Accepted
    if field == "hex":
        assert editor.value("window") == "#a0b0c0"
        assert edit.text() == "#a0b0c0"
    else:
        assert editor.name() == "a0b0c0"


def test_the_name_is_capped_at_what_a_theme_file_keeps(qapp):
    dialog = ThemeEditorDialog("x" * 100, _light_colours(), _canvas())
    try:
        assert len(dialog.name_edit.text()) == theme_store.MAX_NAME_LENGTH
    finally:
        dialog.deleteLater()


def test_the_colour_button_uses_the_picker_and_drops_its_alpha(
    editor, monkeypatch
):
    asked = []
    answers = [(1, 2, 3, 77), None]

    def picker(parent, rgba, title, *, swatches=None):
        asked.append((rgba, title, swatches))
        return answers.pop(0)

    monkeypatch.setattr(theme_editor, "ask_colour", picker)
    editor._swatches = swatches = object()
    editor.colour_buttons["link"].click()

    assert editor.value("link") == "#010203"
    assert editor.hex_fields["link"].text() == "#010203"
    assert asked[0][1] == "Link" and asked[0][2] is swatches
    assert asked[0][0][3] == 255

    editor.colour_buttons["link"].click()
    assert editor.value("link") == "#010203"


@pytest.mark.parametrize("accepted", [True, False])
def test_edit_theme_returns_the_file_or_none(qapp, monkeypatch, accepted):
    def answer(dialog):
        type_hex(dialog, "window", "#0f0f0f")
        return QDialog.Accepted if accepted else QDialog.Rejected

    monkeypatch.setattr(ThemeEditorDialog, "exec_", answer)
    result = theme_editor.edit_theme(None, "New theme", "Mine", _light_colours(), _canvas())
    if accepted:
        assert result.name == "Mine"
        assert result.colours["window"] == "#0f0f0f"
    else:
        assert result is None


def test_a_greyed_save_says_why(editor):
    from daubed.ui.theme_editor import SAVE_NEEDS_HEX, SAVE_NEEDS_NAME

    assert editor.save_button.isEnabled() and editor.save_button.toolTip() == ""
    key = next(iter(editor.hex_fields))
    type_hex(editor, key, "nonsense")
    assert editor.save_button.toolTip() == SAVE_NEEDS_HEX
    editor.name_edit.setText("")
    assert not editor.save_button.isEnabled()
    assert editor.save_button.toolTip() == SAVE_NEEDS_NAME
