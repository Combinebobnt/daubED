"""The document strip's right-click menus, driven through the real widget.

Every test here raises the menu the way a user does: a context-menu event on
the strip's own canvas, at a position taken from the canvas's own
`_cell_rects()`, through the signal the window is actually wired to. The popup
call is intercepted so the menu comes back unshown, because an item's *effect*
is the thing worth asserting and a menu's shape is not: an entry that exists,
reads correctly and does nothing passes every structural assertion there is.

**Nothing here calls `exec_` or `popup` for real.** An unpatched modal under
the offscreen platform aborts the pytest process rather than failing a test,
taking the whole run down and reading as a crash somewhere else entirely.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QDir
from PyQt5.QtGui import QContextMenuEvent
from PyQt5.QtWidgets import QMenu

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ui import main_window as main_window_module

SIZE = Size(8, 6)

#: Not 0 (the transparent entry) and not 1 (what the fixture is filled with),
#: so a moved piece is visible in the saved bytes as itself.
PAINT_INDEX = 2


def _document() -> Document:
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]],
        dtype=np.uint8,
    )
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ones((SIZE.h, SIZE.w), np.uint8), name="Background")],
        palette=Palette(entries=entries, trns_length=4),
    )


@pytest.fixture
def no_popup(monkeypatch):
    """Intercept the popup and hand back every menu the window raised.

    Patched on `QMenu` itself rather than on `MainWindow`, so the window's own
    `_show_document_menu` runs unaltered: the connection, the build and the
    popup call are all exercised, only the modal is not.
    """
    raised: list[QMenu] = []

    def capture(self, *args, **kwargs):
        raised.append(self)
        return None

    monkeypatch.setattr(QMenu, "exec_", capture, raising=False)
    return raised


def _open(window, path):
    png_doc.save(_document(), path)
    assert window.load_path(path)
    return window._docset[-1]


def _paint(entry, x: int, y: int) -> None:
    """One recorded pixel edit, so the entry is dirty and the change is
    visible in whatever gets written to disk."""
    layer = entry.document.layers[0]
    before = layer.clone_content()
    layer.pixels[y, x] = PAINT_INDEX
    layer.touch()
    commands.record_snapshot(entry.document, before, 0, description="Pencil")


def _cells(window):
    return list(window.document_strip._content._cell_rects())


def _right_click(window, pos) -> QContextMenuEvent:
    canvas = window.document_strip._content
    event = QContextMenuEvent(
        QContextMenuEvent.Mouse, pos, canvas.mapToGlobal(pos)
    )
    canvas.contextMenuEvent(event)
    return event


def _menu_for_entry(window, no_popup, entry) -> QMenu:
    """Raise the real menu on the cell standing for `entry`."""
    cell = next(
        cell
        for cell in _cells(window)
        if cell.kind == "document" and cell.entry is entry
    )
    _right_click(window, cell.box.center())
    assert len(no_popup) == 1, "the strip raised no menu"
    return no_popup[-1]


def _menu_for_chip(window, no_popup, name: str) -> QMenu:
    cell = next(
        cell
        for cell in _cells(window)
        if cell.kind == "chip" and cell.group_name == name
    )
    _right_click(window, cell.box.center())
    assert len(no_popup) == 1, "the strip raised no menu"
    return no_popup[-1]


def _item(menu: QMenu, text: str):
    for action in menu.actions():
        if action.text() == text:
            return action
    raise AssertionError(f"{text!r} is not in {[a.text() for a in menu.actions()]}")


def _labels(menu: QMenu) -> list[str]:
    return [a.text() for a in menu.actions() if not a.isSeparator()]


#: The five items gated on the clicked entry already being in a group. Add
#: Image to Group is deliberately not among them: it is gated on the entry
#: having a path at all, which is the opposite asymmetry, and a mapping that
#: greyed everything would break the one item a user in that state wants.
IN_GROUP_ITEMS = [
    "Remove Image from Group",
    "Rename Group...",
    "Delete Group",
    "Close Group",
    "Collapse Group",
]


# ----------------------------------------------------------------------
# Aiming: the clicked entry, never the active one
# ----------------------------------------------------------------------


def test_a_group_command_acts_on_the_clicked_entry_not_the_active_one(
    window, no_popup, tmp_path
):
    """The discriminating shape: the **non-active** entry is in a group and
    the active one is not. Both in the same group would pass even if the
    command silently retargeted itself at the active document.
    """
    grouped = _open(window, tmp_path / "grouped.png")
    loose = _open(window, tmp_path / "loose.png")
    window.document_groups.add("Imps", paths=[tmp_path / "grouped.png"])
    window.document_strip.refresh(
        window._docset, window.canvas.compositor, False, groups=window.document_groups
    )
    assert window._docset.active is loose

    menu = _menu_for_entry(window, no_popup, grouped)
    for text in IN_GROUP_ITEMS:
        assert _item(menu, text).isEnabled(), text
    _item(menu, "Remove Image from Group").trigger()

    assert window.document_groups.group_for_path(grouped.path) is None
    assert window._docset.active is loose
    assert window.document_groups["Imps"] is not None


def test_the_menu_is_raised_at_the_click_and_the_click_activates_nothing(
    window, tmp_path, monkeypatch
):
    """Where on screen the menu is asked to appear, and that raising it
    leaves the active document where it was, before any item is chosen."""
    raised = []
    monkeypatch.setattr(
        QMenu, "exec_", lambda self, *args: raised.append(args), raising=False
    )
    clicked = _open(window, tmp_path / "clicked.png")
    active = _open(window, tmp_path / "active.png")
    cell = next(cell for cell in _cells(window) if cell.entry is clicked)
    pos = cell.box.center()

    _right_click(window, pos)

    canvas = window.document_strip._content
    assert raised == [(canvas.mapToGlobal(pos),)]
    assert window._docset.active is active


def test_the_clicked_entrys_own_state_decides_what_is_greyed(
    window, no_popup, tmp_path
):
    """The negative of the same shape, and **both halves of it**: the active
    entry is in a group and the clicked one is not, so the five group items
    must be dead and Add Image to Group must be live. Asserting only the dead
    half passes under a mapping that greys everything.
    """
    grouped = _open(window, tmp_path / "grouped.png")
    loose = _open(window, tmp_path / "loose.png")
    window.document_groups.add("Imps", paths=[tmp_path / "grouped.png"])
    window.activate_document(window._docset.index_of(grouped))
    window.document_strip.refresh(
        window._docset, window.canvas.compositor, False, groups=window.document_groups
    )
    assert window._docset.active is grouped

    menu = _menu_for_entry(window, no_popup, loose)

    for text in IN_GROUP_ITEMS:
        assert not _item(menu, text).isEnabled(), text
    assert _item(menu, "Add Image to Group").isEnabled()


def test_the_add_image_to_group_row_carries_its_own_status_tip(
    window, no_popup, tmp_path
):
    """The row is the submenu's `menuAction()`, and only that action's tip
    reaches the status bar; one set on the `QMenu` itself never shows."""
    entry = _open(window, tmp_path / "loose.png")
    menu = _menu_for_entry(window, no_popup, entry)
    assert _item(menu, "Add Image to Group").statusTip().startswith(
        "Put this image in"
    )


def test_an_untitled_entry_greys_everything_that_needs_a_path(
    window, no_popup, tmp_path
):
    """An untitled document has nothing for a group to remember and no folder
    to show, but it can still be saved, saved-as and closed."""
    _open(window, tmp_path / "titled.png")
    window.new_file()
    untitled = window._docset[-1]
    assert untitled.path is None
    window.document_strip.refresh(
        window._docset, window.canvas.compositor, False, groups=window.document_groups
    )

    menu = _menu_for_entry(window, no_popup, untitled)

    for text in [*IN_GROUP_ITEMS, "Add Image to Group", "Copy Path",
                 "Open Containing Folder"]:
        assert not _item(menu, text).isEnabled(), text
    for text in ("Save", "Save As...", "Close"):
        assert _item(menu, text).isEnabled(), text


def _two_member_group(window, tmp_path):
    first = _open(window, tmp_path / "first.png")
    second = _open(window, tmp_path / "second.png")
    window.document_groups.add(
        "Imps", paths=[tmp_path / "first.png", tmp_path / "second.png"]
    )
    window.document_strip.refresh(
        window._docset, window.canvas.compositor, False, groups=window.document_groups
    )
    return first, second


def test_removing_one_member_leaves_the_other_grouped(window, no_popup, tmp_path):
    """The strip's cells, which the brackets are drawn from, agree with the
    model: only the clicked image leaves the run."""
    first, second = _two_member_group(window, tmp_path)

    menu = _menu_for_entry(window, no_popup, first)
    _item(menu, "Remove Image from Group").trigger()

    assert window.document_groups.group_for_path(first.path) is None
    assert window.document_groups.group_for_path(second.path).name == "Imps"
    names = {cell.entry.uid: cell.group_name for cell in _cells(window)}
    assert names == {first.uid: None, second.uid: "Imps"}


@pytest.mark.parametrize(
    "label", ["Remove Image from Group", "Rename Group...", "Delete Group"]
)
def test_a_group_change_asks_the_strip_to_repaint(
    window, no_popup, tmp_path, monkeypatch, label
):
    """The brackets are drawn from the live groups on each paint, so they
    follow the model only once the strip is asked to paint again."""
    first, _second = _two_member_group(window, tmp_path)
    monkeypatch.setattr(
        window, "_prompt_for_group_name", lambda *args, **kwargs: "Imps renamed"
    )
    canvas = window.document_strip._content
    repaints = []
    original = canvas.update
    monkeypatch.setattr(
        canvas, "update", lambda *args: (repaints.append(args), original(*args))[1]
    )

    menu = _menu_for_entry(window, no_popup, first)
    _item(menu, label).trigger()

    assert repaints, "the strip was never asked to repaint"


def test_a_reorder_between_building_the_menu_and_triggering_it_still_bites(
    window, no_popup, tmp_path
):
    """Why the strip's menu signals carry a `uid`. Several items on this menu
    reorder the set themselves, so an index captured when the menu was built
    can name a different document by the time an item fires.
    """
    first = _open(window, tmp_path / "first.png")
    second = _open(window, tmp_path / "second.png")
    third = _open(window, tmp_path / "third.png")

    menu = _menu_for_entry(window, no_popup, first)
    window.reorder_documents([third.uid], first.uid)
    assert list(window._docset) == [third, first, second]

    _item(menu, "Close").trigger()

    assert list(window._docset) == [third, second]


# ----------------------------------------------------------------------
# Save and Save As, on an entry that is not the active one
# ----------------------------------------------------------------------


def test_saving_the_clicked_entry_leaves_the_active_document_alone(
    window, no_popup, tmp_path
):
    """Both halves: the active entry is the same one afterwards, **and** the
    clicked entry is the one that actually got written. A test asserting only
    that a file appeared passes under a Save that wrote the active document to
    the active path and never touched the clicked entry at all.
    """
    clicked = _open(window, tmp_path / "clicked.png")
    active = _open(window, tmp_path / "active.png")
    _paint(clicked, 1, 1)
    assert not clicked.document.history.is_clean
    assert window._docset.active is active

    menu = _menu_for_entry(window, no_popup, clicked)
    _item(menu, "Save").trigger()

    assert window._docset.active is active
    assert clicked.document.history.is_clean
    assert png_doc.load(clicked.path).layers[0].pixels[1, 1] == PAINT_INDEX


def test_saving_the_active_thumbnail_lands_its_floating_piece_first(
    window, no_popup, tmp_path
):
    """The fixture is the **active** thumbnail, and that is the whole point: a
    tool is only ever live on the document on screen, and activating an entry
    that is already active is a no-op, so the active cell is the only one that
    can reach Save with a floating piece still held. Without a commit of its
    own the lift is written to the file and the piece is not, so the moved
    pixels are simply gone.
    """
    entry = _open(window, tmp_path / "sprite.png")
    entry.document.layers[0].pixels[3, 3] = PAINT_INDEX
    commands.set_selection(entry.document, Selection.from_rect(Rect(2, 2, 3, 3)))
    window._after_selection_change()
    window.select_tool("move")
    context = window.canvas.tool_context()
    tool = window.canvas.tool
    window.canvas._stroking = True
    tool.on_press(context, 3, 3)
    tool.on_move(context, 4, 3)
    assert window.canvas.tool_is_live
    assert window._docset.active is entry

    menu = _menu_for_entry(window, no_popup, entry)
    _item(menu, "Save").trigger()

    assert png_doc.load(entry.path).layers[0].pixels[3, 4] == PAINT_INDEX


def test_save_as_on_the_clicked_entry_writes_it_and_restores_the_active_one(
    window, no_popup, tmp_path, monkeypatch
):
    clicked = _open(window, tmp_path / "clicked.png")
    active = _open(window, tmp_path / "active.png")
    _paint(clicked, 2, 2)
    destination = tmp_path / "elsewhere.png"
    monkeypatch.setattr(
        main_window_module,
        "ask_save_image_path",
        lambda *args, **kwargs: (str(destination), "PNG image (*.png)"),
    )

    menu = _menu_for_entry(window, no_popup, clicked)
    _item(menu, "Save As...").trigger()

    assert window._docset.active is active
    assert clicked.path == destination
    assert png_doc.load(destination).layers[0].pixels[2, 2] == PAINT_INDEX


# ----------------------------------------------------------------------
# The two genuinely new commands
# ----------------------------------------------------------------------


def test_copy_path_puts_the_clicked_entrys_path_on_the_clipboard(
    window, no_popup, tmp_path, qapp
):
    clicked = _open(window, tmp_path / "clicked.png")
    _open(window, tmp_path / "active.png")
    qapp.clipboard().setText("something else")

    menu = _menu_for_entry(window, no_popup, clicked)
    _item(menu, "Copy Path").trigger()

    assert qapp.clipboard().text() == str(clicked.path)


def test_open_containing_folder_opens_the_folder_never_the_file(
    window, no_popup, tmp_path, monkeypatch
):
    """The directory, deliberately: handing the desktop the file itself opens
    whatever is registered for the extension, which for an image is very often
    another editor.
    """
    opened = []
    monkeypatch.setattr(
        main_window_module.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened.append(url.toLocalFile()) or True),
    )
    clicked = _open(window, tmp_path / "clicked.png")
    _open(window, tmp_path / "active.png")

    menu = _menu_for_entry(window, no_popup, clicked)
    _item(menu, "Open Containing Folder").trigger()

    # A file URL's local path is `/`-separated on every platform.
    assert opened == [QDir.fromNativeSeparators(str(tmp_path))]


# ----------------------------------------------------------------------
# The chip menu, which has no entry behind it at all
# ----------------------------------------------------------------------


def _closed_group(window, tmp_path, name="Imps"):
    """A group whose every member is on disk and none of them open.

    The member is named after the group: a second closed group sharing one
    file would have an open member the moment the first one's was opened, and
    a group with an open member is represented by that member's own cell
    rather than by a chip.
    """
    member = tmp_path / f"{name.lower()}-member.png"
    png_doc.save(_document(), member)
    window.document_groups.add(name, paths=[member])
    window.document_strip.refresh(
        window._docset, window.canvas.compositor, False, groups=window.document_groups
    )
    return member


def test_a_closed_groups_chip_raises_a_menu_with_open_group_live(
    window, no_popup, tmp_path
):
    """Nothing here reads an `OpenDocument`: a fully-closed group has none,
    and this chip is the only place in the strip it is reachable from."""
    _open(window, tmp_path / "open.png")
    _closed_group(window, tmp_path)

    menu = _menu_for_chip(window, no_popup, "Imps")

    # "Collapse Group" rather than "Expand Group": this group is closed but
    # not collapsed, and the label reads the stored flag, which those two
    # states carry independently of each other.
    assert _labels(menu) == [
        "Open Group",
        "Collapse Group",
        "Rename Group...",
        "Delete Group",
        "Close Group",
    ]
    assert _item(menu, "Open Group").isEnabled()


def test_open_group_on_a_chip_actually_opens_the_closed_member(
    window, no_popup, tmp_path
):
    _open(window, tmp_path / "open.png")
    member = _closed_group(window, tmp_path)
    assert window._docset.find_by_path(member) is None

    menu = _menu_for_chip(window, no_popup, "Imps")
    _item(menu, "Open Group").trigger()

    assert window._docset.find_by_path(member) is not None


def test_a_collapsed_but_fully_open_groups_chip_greys_open_group(
    window, no_popup, tmp_path
):
    """A chip appears for this group too, and there is nothing left to open
    behind it, so an ungated Open Group would be a live item doing nothing."""
    member = tmp_path / "member.png"
    _open(window, member)
    window.document_groups.add("Imps", paths=[member])
    window.document_groups.set_collapsed("Imps", True)
    window.document_strip.refresh(
        window._docset, window.canvas.compositor, False, groups=window.document_groups
    )

    menu = _menu_for_chip(window, no_popup, "Imps")

    assert not _item(menu, "Open Group").isEnabled()


def test_the_expand_collapse_item_says_which_way_it_goes(window, no_popup, tmp_path):
    """Read from the group's own `collapsed` flag rather than fixed: a chip is
    shown for a collapsed group and for a fully-closed expanded one alike, so
    one label cannot be right for both.
    """
    member = tmp_path / "member.png"
    _open(window, member)
    window.document_groups.add("Imps", paths=[member])
    window.document_groups.set_collapsed("Imps", True)
    window.document_strip.refresh(
        window._docset, window.canvas.compositor, False, groups=window.document_groups
    )

    collapsed_menu = _menu_for_chip(window, no_popup, "Imps")
    assert _labels(collapsed_menu)[1] == "Expand Group"

    no_popup.clear()
    window.document_groups.set_collapsed("Imps", False)
    _closed_group(window, tmp_path, name="Ogres")
    expanded_menu = _menu_for_chip(window, no_popup, "Ogres")
    assert _labels(expanded_menu)[1] == "Collapse Group"


def test_a_chips_expand_item_actually_expands_the_group(window, no_popup, tmp_path):
    member = tmp_path / "member.png"
    _open(window, member)
    window.document_groups.add("Imps", paths=[member])
    window.document_groups.set_collapsed("Imps", True)
    window.document_strip.refresh(
        window._docset, window.canvas.compositor, False, groups=window.document_groups
    )

    menu = _menu_for_chip(window, no_popup, "Imps")
    _item(menu, "Expand Group").trigger()

    assert window.document_groups["Imps"].collapsed is False


def test_renaming_from_a_chip_needs_no_entry_behind_it(
    window, no_popup, tmp_path, monkeypatch
):
    """A fully-closed group has no open document to resolve a path from, so a
    path-taking rename could not reach it at all."""
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getText",
        lambda *args, **kwargs: ("Ogres", True),
    )
    _open(window, tmp_path / "open.png")
    _closed_group(window, tmp_path)

    menu = _menu_for_chip(window, no_popup, "Imps")
    _item(menu, "Rename Group...").trigger()

    assert window.document_groups["Imps"] is None
    assert window.document_groups["Ogres"] is not None


# ----------------------------------------------------------------------
# Empty area
# ----------------------------------------------------------------------


def test_a_right_click_past_the_last_cell_raises_no_menu(window, no_popup, tmp_path):
    from PyQt5.QtCore import QPoint

    _open(window, tmp_path / "one.png")
    last = _cells(window)[-1].box

    event = _right_click(window, QPoint(last.right() + 24, last.center().y()))

    assert no_popup == []
    # Unaccepted, so it reaches the toolbar behind the strip and the window's
    # own show/hide-toolbars menu appears instead of nothing at all.
    assert event.isAccepted() is False
