"""The Keyboard Shortcuts window: the text it builds, and the tree/filter
it shows.

`shortcuts_text` is plain-text-builder-only (no `QApplication` needed), so
tests of it stay free of the `qapp` fixture the way `test_diagnostics.py`'s
text tests do.
"""

from PyQt5.QtWidgets import QApplication, QDialogButtonBox, QTreeWidget

from daubed.ui import command_registry
from daubed.ui.shortcuts_window import ShortcutsDialog, shortcuts_text


def _sections():
    return command_registry.shortcut_rows(command_registry.defaults())


def _all_rows(sections):
    return [row for section in sections for row in section.rows]


def test_the_text_lists_every_command_under_its_section():
    sections = _sections()
    text = shortcuts_text(sections)
    for section in sections:
        assert section.title in text
        for row in section.rows:
            assert row.label in text


def test_the_text_says_unbound_rather_than_leaving_a_key_blank():
    sections = _sections()
    text = shortcuts_text(sections)
    row = next(row for row in _all_rows(sections) if row.id == "view-grid")
    assert row.sequences == ("", "")
    lines = [line for line in text.splitlines() if line.startswith(row.label + ":")]
    assert len(lines) == 1
    assert lines[0] == f"{row.label}: Unbound"


def test_the_size_keys_are_listed_under_tools_with_their_brackets():
    tools = next(section for section in _sections() if section.title == "Tools")
    by_id = {row.id: row for row in tools.rows}
    assert (by_id["tool-size-decrease"].label, by_id["tool-size-decrease"].sequences) == (
        "Decrease Tool Size", ("[", "")
    )
    assert (by_id["tool-size-increase"].label, by_id["tool-size-increase"].sequences) == (
        "Increase Tool Size", ("]", "")
    )
    text = shortcuts_text(_sections())
    assert "Decrease Tool Size: [" in text.splitlines()
    assert "Increase Tool Size: ]" in text.splitlines()


def test_a_cycle_group_names_its_partners_in_the_text():
    """The regression test for the `action.shortcut()` trap this module's
    docstring names: a cycle group's line must carry `cycles with` and every
    other member's short label, matching the wording
    `main_window._show_tool_keys_in_panel` already uses on its tooltip."""
    text = shortcuts_text(_sections())
    lines = [line for line in text.splitlines() if line.startswith("Select Tool")]
    assert len(lines) == 1
    line = lines[0]
    assert "cycles with" in line
    for other in ("Ellipse", "Lasso", "Wand"):
        assert other in line


def _tree_rows(tree: QTreeWidget):
    rows = []
    for i in range(tree.topLevelItemCount()):
        section_item = tree.topLevelItem(i)
        for j in range(section_item.childCount()):
            rows.append(section_item.child(j))
    return rows


def _visible(tree: QTreeWidget):
    return [item for item in _tree_rows(tree) if not item.isHidden()]


def test_the_tree_shows_a_row_for_every_command(qapp):
    dialog = ShortcutsDialog(None, command_registry.defaults())
    rows = _tree_rows(dialog._tree)
    assert len(rows) == len(command_registry.commands())
    dialog.close()


def test_the_shortcut_column_does_not_waste_width_on_a_short_key_string(qapp):
    """The eyes-on ask, decided 2026-09-07: `stretchLastSection`
    is `QHeaderView`'s own default and, being the *last* section, stretched
    column 1 out to match column 0 even though every shortcut this program
    has is short text ("Ctrl+Shift+X"). Turned off, with column 1 sized to
    content instead, reclaiming the wasted width for column 0's own
    "(cycles with ...)" labels (241px to 357px measured). Still short of
    the 460px the single longest label needs, a known, accepted residual,
    not something this fix eliminates outright. Verified
    red-then-green against restoring `stretchLastSection` to its Qt
    default. Asserted as "as wide as its content", not a pixel cap, so a
    longer key string (Place Text's two keys) does not trip it."""
    dialog = ShortcutsDialog(None, command_registry.defaults())
    dialog.show()
    QApplication.instance().processEvents()
    tree = dialog._tree
    assert tree.columnWidth(1) < tree.columnWidth(0)
    assert tree.columnWidth(1) == max(tree.sizeHintForColumn(1), tree.header().sectionSizeHint(1))
    dialog.close()


def test_the_filter_narrows_by_command_name(qapp):
    """A substring filter, so "New" also matches "New Group..." (the
    document-groups command added alongside File > New): both legitimately
    contain the filter text, and neither is a false positive."""
    dialog = ShortcutsDialog(None, command_registry.defaults())
    dialog._filter_edit.setText("New")
    visible_labels = {item.text(0) for item in _visible(dialog._tree)}
    assert visible_labels == {"New...", "New Group..."}
    dialog.close()


def test_the_filter_narrows_by_key(qapp):
    dialog = ShortcutsDialog(None, command_registry.defaults())
    dialog._filter_edit.setText("ctrl+o")
    visible_labels = {item.text(0) for item in _visible(dialog._tree)}
    assert visible_labels == {"Open..."}
    dialog.close()


def test_the_filter_narrows_by_section(qapp):
    """The section is matched as well as the columns, the rule the Keybinds
    tab shares: "Undo" carries no "edit" of its own and still shows."""
    dialog = ShortcutsDialog(None, command_registry.defaults())
    dialog._filter_edit.setText("edit")
    visible_labels = {item.text(0) for item in _visible(dialog._tree)}
    assert {"Undo", "Redo"} <= visible_labels
    assert "Open..." not in visible_labels
    dialog.close()


def test_the_filter_survives_a_refresh(qapp):
    """Reduce `refresh` to rebuild-only (drop the save/reapply) and this goes
    red: the tree un-narrows back to every row, even though the filter box
    still visibly holds the text. The discriminating assertion is on the
    visible row set, not on the box's text, because the box is never cleared
    either way."""
    dialog = ShortcutsDialog(None, command_registry.defaults())
    dialog._filter_edit.setText("New")
    # "New Group..." also matches, the same substring reason
    # `test_the_filter_narrows_by_command_name` documents.
    assert {item.text(0) for item in _visible(dialog._tree)} == {"New...", "New Group..."}

    dialog.refresh(command_registry.defaults())

    assert dialog._filter_edit.text() == "New"
    assert {item.text(0) for item in _visible(dialog._tree)} == {"New...", "New Group..."}
    dialog.close()


def test_copy_puts_every_command_on_the_clipboard_even_while_filtered(qapp):
    dialog = ShortcutsDialog(None, command_registry.defaults())
    dialog._filter_edit.setText("New")

    buttons = dialog.findChild(QDialogButtonBox)
    copy_button = next(
        b for b in buttons.buttons()
        if buttons.buttonRole(b) == QDialogButtonBox.ActionRole
    )
    copy_button.click()

    clipboard_text = QApplication.clipboard().text()
    assert clipboard_text == shortcuts_text(_sections())
    for row in _all_rows(_sections()):
        assert row.label in clipboard_text
    dialog.close()


TILING_LISTED = ["Tiling: None", "Tiling: Horizontal", "Tiling: Vertical", "Tiling: Both"]


# Control: `shortcut_rows` taking `command.label` lists bare "Horizontal": red.
def test_the_tiling_modes_are_listed_with_their_submenu_in_front(qapp):
    """Their menu text names only the choice, so the list names the group too,
    in the View section, and a search for the group finds all four."""
    view = next(section for section in _sections() if section.title == "View")
    modes = ("view-tile-none", "view-tile-h", "view-tile-v", "view-tile-both")
    assert [row.label for row in view.rows if row.id in modes] == TILING_LISTED
    lines = shortcuts_text(_sections()).splitlines()
    assert "Tiling: Horizontal: Unbound" in lines
    assert "Horizontal: Unbound" not in lines

    dialog = ShortcutsDialog(None, command_registry.defaults())
    dialog._filter_edit.setText("tiling:")
    assert [item.text(0) for item in _visible(dialog._tree)] == TILING_LISTED
    dialog.close()
