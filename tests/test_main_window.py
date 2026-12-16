"""The window shell: menus, document lifecycle, and the status readouts.

Structure and wiring only: appearance is unverifiable from a headless test run
(AGENTS.md's "Testing").
"""

import json
import re
import weakref
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtCore import QT_VERSION_STR, QCoreApplication, QDir, QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import (
    QColor,
    QFontMetrics,
    QHelpEvent,
    QImage,
    QKeySequence,
    QMouseEvent,
    QStatusTipEvent,
)
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QDialog,
    QDockWidget,
    QLabel,
    QMenu,
    QMessageBox,
    QTabBar,
    QToolBar,
    QToolTip,
)

from daubed.core.document import Document
from daubed.core.favourites import CAPACITY, FavouriteColours
from daubed.core.geometry import Point, Rect, Size, bounding_rect_of_mask
from daubed.core.history import commands
from daubed.core.history import stack as history_stack
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection, SelectionMode, combined, pack_mask
from daubed.core.selection_json import mask_to_polygon_json
from daubed.core.transform import PointF, Quad
from daubed.io import (
    avif_doc,
    bmp_doc,
    formats,
    gif_doc,
    jpeg_doc,
    palette_io,
    picture_doc,
    png_chunks,
    png_codec,
    png_doc,
    svg_doc,
)
from daubed.io.ext_chunks import build_grab
from daubed.render.compositor import DocumentCompositor
from daubed.render.viewport import ZOOM_STEPS
from daubed.tools import TOOL_CLASSES
from daubed.tools.base import Handles, IntOption, Tool
from daubed.tools.move import MoveTool
from daubed.ui import command_registry, main_window, prompts
from daubed.ui import settings as settings_module
from daubed.ui.colour_dock import COLOUR_DOCK_OBJECT_NAME, FAVOURITE_GESTURES_TIP
from daubed.ui.colour_wheel_dock import COLOUR_WHEEL_OBJECT_NAME
from daubed.ui.document_strip import (
    DOCUMENT_STRIP_OBJECT_NAME,
    MAX_THUMBNAIL_BOX,
    MIN_THUMBNAIL_BOX,
    NO_DOCUMENTS_TEXT,
)
from daubed.ui.history_panel import HISTORY_PANEL_OBJECT_NAME
from daubed.ui.jpeg_save_dialog import JpegSaveDialog
from daubed.ui.layers_panel import LAYERS_PANEL_OBJECT_NAME
from daubed.ui.layers_panel import MAX_THUMBNAIL_BOX as MAX_LAYER_THUMBNAIL_BOX
from daubed.ui.main_window import (
    ACTION_ICONS,
    ANIMATION_BLENDING_CLAUSE,
    ANIMATION_SINGLE_FRAME_WARNING,
    ANIMATION_WARNING,
    AUTHOR,
    COPYRIGHT_YEAR,
    CURSOR_ON_COPY_TIP,
    CURSOR_POSITION_TIP,
    DEFAULT_WINDOW_SIZE,
    FLATTEN_WARNING,
    NO_EMPTY_TO_CUT_TO,
    REDO_HELD_BY_PIECE,
    REDO_HELD_BY_TYPING,
    REDO_TIP,
    SAVE_REFUSED_TITLE,
    STATUS_MESSAGE_FLOOR,
    TOOLBAR_OBJECT_NAME,
    UNBUILT_HELP_ACTIONS,
    UNBUILT_LAYER_ACTIONS,
    VERSION,
    MainWindow,
    _save_losses_message,
    _save_refusal_message,
    block_to_image,
    image_to_block,
    plain_text_tooltip,
    wrapped_text_tooltip,
)
from daubed.ui.new_image_dialog import NewImageDialog
from daubed.ui.palette_preview_dock import PALETTE_PREVIEW_OBJECT_NAME
from daubed.ui.reference_dock import REFERENCE_OBJECT_NAME
from daubed.ui.settings import DEFAULT_FAVOURITE_ROWS, TOOL_ICON_SIZES, WindowSettings
from daubed.ui.sheet_dialog import SheetSliceDialog
from daubed.ui.sprite_check_dock import SPRITE_CHECK_OBJECT_NAME
from daubed.ui.theme import apply_theme
from daubed.ui.toolbars import OPTIONS_STRIP_OBJECT_NAME
from daubed.ui.tools_panel import TOOLS_PANEL_OBJECT_NAME
from daubed.ui.webp_save_dialog import WebpSaveDialog
from tests import png_fixtures
from tests.dds_fixtures import dds
from tests.test_drops import UNCLAIMED_EXTENSION
from tests.test_palette_io import MALFORMED_PALETTE_PNGS
from tests.test_settings import UNWRITABLE_CAUSES

#: The whole menu bar. Every menu ships, including the four with nothing
#: behind them yet: a program whose menu bar grows a menu at a time tells
#: the reader nothing about where it is going.
ALL_MENUS = [
    "&File",
    "&Edit",
    "&View",
    "&Image",
    "&Layers",
    "&Window",
    "&Adjustments",
    "Effe&cts",
    "&Macros",
    "&Help",
]

#: Every action that is disabled because the feature does not exist, as
#: opposed to disabled because nothing is open. Asserted as an explicit list so
#: a live action cannot silently become a dead one: the failure this catches
#: is a control that stops working and nobody notices, which is exactly what a
#: greyed-out menu is good at hiding.
PERMANENTLY_DISABLED = [
    # Cut, Copy and Paste left this list when moving pixels was built, which
    # is what answered the "where does a paste land" question that had kept
    # them here well after Select All and Deselect left. All three are
    # now gated on the document (a selection for the first two, something
    # held for the third), so the test below has to arrange for that state
    # honestly rather than excuse them.
    #
    # The eight whole-image geometry commands left this list the same way:
    # `document.selection` covers Crop to Selection (arranged for below, the
    # same as Cut and Copy), and the other seven need only a document open.
    *UNBUILT_LAYER_ACTIONS,
    # Help is the last menu, so its own placeholders go at the end of
    # this ordered list, not wherever `UNBUILT_HELP_ACTIONS` happens to sit.
    *[text for text, _ in UNBUILT_HELP_ACTIONS],
]


#: Menu entries whose disabled state says something about the *document*
#: rather than about the build, so the exact-equality assertion below must not
#: read them as unbuilt features.
#:
#: The fixture has one indexed image, so Convert to Indexed is greyed.
#: "No recent files" is a placeholder for an empty recent-files list.
#:
#: Invert Colours, Brightness / Contrast... and Hue / Saturation... are
#: excused for the same shape of reason: the fixture below selects
#: everything on an indexed document, and a selection on an indexed document
#: is exactly what their `availability` refuses (A1's settled
#: indexed-plus-selection greying), so they read as disabled here for a
#: document fact, not for being unbuilt.
#:
#: Blur... is a stronger form of the same shape: it refuses on any indexed
#: document, selection or not, because averaging would invent a colour
#: between palette entries. The fixture below loads an indexed sample, so
#: Blur reads as disabled here for that document fact too.
EXCUSED_FROM_THE_DISABLED_SET = {
    "No recent files",
    # The fixture window has no settings, so there is no stored list to clear:
    # an empty store is a session fact.
    "&Clear Recent Files",
    # Same shape as "No recent files": a submenu placeholder built once, at
    # construction, before any document was open, and never revisited since
    # nothing here drives the submenu's own `aboutToShow`.
    "No open image to add",
    # Built once, at construction, before the test's own "Test Group" group
    # existed (so it correctly read "no groups" then); nothing here drives
    # the Open Group submenu's own `aboutToShow` to refresh it afterwards.
    "No groups to open",
    # Needs two or more images selected in the strip, and the fixture below
    # has one: greyed for a selection fact, not unbuilt.
    "Deselect Other &Images",
    "Close Selected &Images",
    # The Macros menu's placeholder while no macro is saved, and every test
    # starts with an empty macros directory. Rebuilt whenever the menu opens.
    "No macros recorded",
    "No recipes saved",
    # The Scripts submenu's placeholder, for the same reason: every test
    # starts with an empty scripts folder. Reread whenever the submenu opens.
    "No scripts found",
    # A palette edit refuses a selection, and the fixture below selects all on
    # an indexed sample to keep Deselect honest: greyed for a document fact.
    "Color Lookup...",
    # Single-layer images only, and the test below opens a three-layer one so
    # the layer commands are live: greyed for a document fact, not unbuilt.
    "S&lice into Layers...",
    # The sample carries no sprite origin, so there is nothing to copy, and
    # every window starts with nothing copied to apply: document and session
    # facts, not unbuilt.
    "Copy Sprite Offsets",
    "Apply Sprite Offsets",
    # Square images only, and the sample is 8x6: a quarter-turned layer would
    # not fit the canvas, so both read as disabled here for a document fact.
    "Rotate Layer 90 Clockwise",
    "Rotate Layer 90 Anticlockwise",
    "Convert to Truecolour",
    "Convert to Indexed",
    # Needs two or more layers selected, and Merge Layer Down beside it needs
    # one: the conversions' shape, never both enabled, so no fixture clears it.
    "Merge Selec&ted Layers",
    # The sample has no layer group to ungroup.
    "&Ungroup Layers",
    # The fixture selects pixels on an indexed document.
    "Channel Mixer...",
    "Match Colours...",
    "Shift to Target...",
    "Alpha from Layer...",
    "Luma / Alpha...",
    "Colour to Alpha...",
    # Truecolour-only, and the fixture below selects all on an indexed
    # sample: an indexed pixel cannot be selected by a fraction.
    "&Feather Selection...",
    # Nothing has run over several images in this test, so there is no run
    # to undo or redo across them: greyed for a history fact, not unbuilt.
    "Undo Across Images",
    "Redo Across Images",
    # Lit only while the Text tool holds typed text, and the fixture types
    # none: greyed for a tool fact. Its enabled state is pinned in
    # `test_place_text_lands_typed_text_without_deselecting`.
    "Place Te&xt",
    # Both need a previous stand-alone adjustment or effect.
    "Repeat Last Effect",
    "Reopen Last Effect...",
    # Same reason as "Convert to Indexed" beside it: truecolour-only, and the
    # fixture below loads an indexed sample, so it reads as disabled here for
    # a document fact. `test_editing_window.py` asserts the real gating.
    "Save Back as Indexed",
    "Invert Colours",
    "Brightness / Contrast...",
    "Hue / Saturation...",
    # The palette views need a 256-colour palette, and the fixture's has
    # three: greyed for a document fact, not unbuilt.
    "Light Previe&w",
    "Palette Cy&cle",
    # Apply Colormap bakes those views' light rows, under the same rule.
    "Apply Colormap...",
    # The four recolouring adjustments are the same shape as the three
    # above: each refuses a selection on an indexed document, and this test
    # selects all before collecting the set, so each reads as disabled for a
    # document fact rather than an unbuilt one.
    "Colorize...",
    "Tint...",
    "Sepia...",
    "Greyscale",
    "Greyscale Mix...",
    # Color Balance is one more whole-palette recolour of the same shape.
    "Color Balance...",
    "Exposure...",
    "Shadows/Highlights...",
    "Vibrance...",
    "White Balance...",
    # Curves is the same shape once more: its four colour modes are a
    # whole-palette recolour, so it refuses a selection on an indexed
    # document for a document fact rather than for being unbuilt.
    "Curves...",
    # Gradient Map is one more whole-palette recolour of the same shape.
    "Gradient Map...",
    # And Metallize, built on Gradient Map's ramp.
    "Metallize...",
    # Levels likewise: a whole-palette recolour on an indexed document, so
    # the fixture's select-all greys it for a document fact.
    "Levels...",
    # Posterize likewise: on an indexed document it bands the palette, so it
    # refuses a selection for a document fact rather than for being unbuilt.
    "Posterize...",
    # And Auto Level, the same shape as Levels: a whole-palette stretch on an
    # indexed document, so the fixture's select-all greys it for a document fact.
    "Auto Level",
    # And Auto Contrast, Auto Level's sibling with one shared table.
    "Auto Contrast",
    # And Auto Level and Midtones, the same stretch with per-channel gammas.
    "Auto Level and Midtones",
    # Same shape again, one column over: both alpha adjustments rewrite the
    # whole palette's alpha, so each refuses a selection on an indexed
    # document for a document fact rather than for being unbuilt.
    "Set All Alpha to Max",
    "Alpha Threshold...",
    # Truecolour-only, the same document fact `Blur...` is excused for below:
    # an indexed pixel is either the transparent index or a colour, so it has
    # nowhere to hold a bled colour under a transparent pixel.
    "Bleed Edges...",
    "Blur...",
    "Box Blur...",
    "Local Contrast...",
    "Vignette...",
    "Motion Blur...",
    "Oil Paint...",
    "Pastel...",
    "Radial Blur...",
    "Reduce Noise...",
    "Surface Blur...",
    "Zoom Blur...",
    # Truecolour-only for the same reason again: partial alpha is its whole
    # output, and an indexed pixel cannot hold a fraction.
    "Feather Alpha...",
    # Quantize refuses an indexed document unconditionally (there is no
    # palette to quantise *onto*: the pixels are already indices of their
    # own), the same document-state reason `Blur...` is excused for above,
    # not an unbuilt one.
    "Quantize",
    "Dither...",
    "RGB Split...",
    # Truecolour-only, the same document fact `Blur...` is excused for: an
    # unsharp mask amplifies the difference between neighbouring colours and
    # lands between palette entries, so it refuses any indexed document.
    "Sharpen...",
    # Same shape once more: smoothing a stair-step averages between two
    # palette entries, so it refuses any indexed document too.
    "Anti-alias...",
    # And again: a glow is a blur plus a screen, so both halves average
    # between palette entries. Truecolour only, greyed on this fixture.
    "Glow...",
    # And Emboss: the relief invents greys and shades between palette
    # entries, so it refuses any indexed document, greyed on this fixture.
    "Emboss...",
    # Relight changes every colour continuously: truecolour only.
    "Relight...",
    # Frames of an indexed image share one palette, so no frame can take a
    # hue or a place on a gradient of its own: refused on this indexed fixture
    # for a document fact. Frame Jitter is not excused: this fixture has three
    # visible frames.
    "Gradient Map per Frame...",
    "Hue Shift per Frame...",
    # The fixture's select-all leaves nothing outside the selection to copy
    # from, so Smart Fill refuses it for a document fact, not an unbuilt one.
    "Smart Fill...",
    # Frame View is off on this fixture's still image, and these six only
    # act in Frame View: a view fact, not an unbuilt one.
    "Onion S&kin",
    "&First Frame",
    "P&revious Frame",
    "&Next Frame",
    "&Last Frame",
    "Pla&y Animation",
}


def walk_actions(menu_or_bar):
    """Every action reachable from a menu bar, submenus included."""
    for action in menu_or_bar.actions():
        submenu = action.menu()
        if isinstance(submenu, QMenu):
            yield from walk_actions(submenu)
        elif not action.isSeparator():
            yield action


@pytest.fixture(autouse=True)
def _clean_system_clipboard(qapp):
    """The system clipboard is a shared, cross-test resource `qapp` does not
    reset: it persists for the life of the session-scoped QApplication.
    Paste's enabled state reads it (`system_clipboard_has_image`), so without
    this, a leftover image from an earlier test would silently enable Paste in
    a test that expects it disabled, and the failure would depend on run
    order. Cleared before *and* after: before, so this test does not inherit
    another's leftovers; after, so it does not leave its own for the next one.
    """
    qapp.clipboard().clear()
    yield
    qapp.clipboard().clear()


@pytest.fixture
def settings(tmp_path):
    """A WindowSettings over a file of this test's own.

    Never the default constructor: a session-shared file lets one test's saved
    layout leak into the next, and the real config directory is not writable in
    every environment this suite runs in.
    """
    from PyQt5.QtCore import QSettings

    return WindowSettings(
        QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat)
    )


@pytest.fixture
def persistent_window(qapp, settings, prompt):
    win = MainWindow(settings=settings)
    yield win
    # A test that left the recorder answering CANCEL would otherwise have its
    # window refuse to close here: `closeEvent` is guarded, so teardown would
    # queue `deleteLater` on a widget that is still open and still holds a
    # document.
    prompt.answer = prompts.Decision.DISCARD
    win.close()
    win.deleteLater()


def test_shared_folder_edge_follows_backdrop_on_installed_action(persistent_window, qapp):
    from PyQt5.QtCore import QSize
    from PyQt5.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap

    from daubed.ui.themes import contrast_ratio

    action = persistent_window._actions['file-open']
    button = persistent_window.toolbar.widgetForAction(action)
    assert button.defaultAction() is action
    original = qapp.palette()
    palette = QPalette(original)
    palette.setColor(QPalette.ButtonText, QColor('black'))
    for role in (QPalette.Window, QPalette.Button, QPalette.Highlight):
        palette.setColor(role, QColor('white'))
    keys = []
    try:
        for face in ('white', 'black', 'white'):
            palette.setColor(QPalette.Base, QColor(face))
            qapp.setPalette(palette)
            qapp.processEvents()
            for icon, mode, background in ((action.icon(), QIcon.Normal, face),
                                           (action.icon(), QIcon.Active, 'white'),
                                           (button.icon(), QIcon.Normal, 'white'),
                                           (button.icon(), QIcon.Active, 'white')):
                tile = QPixmap(16, 16)
                tile.fill(QColor(background))
                painter = QPainter(tile)
                painter.drawPixmap(0, 0, icon.pixmap(QSize(16, 16), mode))
                painter.end()
                # The folder's upper-right edge, not a bright pixel inside its face.
                edge = tile.toImage().pixelColor(14, 5)
                assert contrast_ratio(edge, QColor(background)) >= 3, (face, mode, background)
            keys.append(action.icon().cacheKey())
        assert keys[0] == keys[2]
    finally:
        qapp.setPalette(original)


@pytest.mark.parametrize('surface', ['menu', 'toolbar', 'layers'])
def test_local_palette_repaints_installed_edge(persistent_window, qapp, surface):
    from PyQt5.QtCore import QSize
    from PyQt5.QtGui import QColor, QPainter, QPalette, QPixmap
    from PyQt5.QtWidgets import QMenu

    from daubed.ui.themes import contrast_ratio

    action = persistent_window._actions['view-zoom-in']
    if surface == 'menu':
        widget = next(w for w in action.associatedWidgets() if isinstance(w, QMenu))
        owner, role, point = action, QPalette.Base, (7, 3)
    elif surface == 'toolbar':
        widget = persistent_window.toolbar.widgetForAction(action)
        owner, role, point = widget, QPalette.Window, (7, 3)
    else:
        widget = persistent_window.layers_panel.add_button
        owner, role, point = widget, QPalette.Button, (7, 4)

    palette = widget.palette()
    palette.setColor(QPalette.ButtonText, QColor('black'))
    keys = []
    for face in ('white', 'black', 'white'):
        palette.setColor(role, QColor(face))
        widget.setPalette(palette)
        qapp.processEvents()
        tile = QPixmap(16, 16)
        tile.fill(QColor(face))
        painter = QPainter(tile)
        painter.drawPixmap(0, 0, owner.icon().pixmap(QSize(16, 16)))
        painter.end()
        assert contrast_ratio(tile.toImage().pixelColor(*point), QColor(face)) >= 3
        keys.append(owner.icon().cacheKey())
    assert keys[0] == keys[2]


def test_checked_grid_uses_the_highlighted_recess_not_the_row_colour(persistent_window):
    from PyQt5.QtGui import QColor, QIcon, QPalette
    from PyQt5.QtWidgets import QStyleFactory

    from daubed.ui.themes import ASH

    action = persistent_window._actions["view-grid"]
    menu = next(w for w in action.associatedWidgets() if isinstance(w, QMenu))
    style = QStyleFactory.create("Fusion")
    style.setParent(menu)
    menu.setStyle(style)
    palette = ASH.palette()
    # Force the plain checked recess dark, so Active/On cannot fall back to Normal/On.
    palette.setColor(QPalette.Button, QColor("black"))
    keys = []
    for face in ("#3d6a99", "#ffffff", "#3d6a99"):
        palette.setColor(QPalette.Highlight, QColor(face))
        menu.setPalette(palette)
        icon = action.icon()
        # The top of the grid's frame, not the accent in its centre. On Ash a
        # highlighted plain row needs light ink, but the checked cell needs dark.
        off = icon.pixmap(16, 16, QIcon.Active, QIcon.Off).toImage().pixelColor(7, 2)
        on = icon.pixmap(16, 16, QIcon.Active, QIcon.On).toImage().pixelColor(7, 2)
        plain_on = icon.pixmap(16, 16, QIcon.Normal, QIcon.On).toImage().pixelColor(7, 2)
        assert off.alpha() == on.alpha() == plain_on.alpha() > 160
        assert (off.lightness() > 225) == (face != "#ffffff")
        assert on.lightness() < 32
        assert plain_on.lightness() > 225
        keys.append(icon.cacheKey())
    assert keys[0] != keys[1] and keys[0] == keys[2]


def test_fit_button_keeps_its_surface_ink_when_the_action_changes(persistent_window):
    from PyQt5.QtGui import QColor, QIcon, QPalette

    win = persistent_window
    action = win._actions["view-zoom-fit"]
    menu = next(w for w in action.associatedWidgets() if isinstance(w, QMenu))
    toolbar = win.toolbar.widgetForAction(action)
    button = win._fit_button
    assert button.defaultAction() is toolbar.defaultAction() is action
    for widget, face in ((menu, "white"), (toolbar, "black"), (button, "white")):
        palette = widget.palette()
        for role in (QPalette.Base, QPalette.Window, QPalette.Button, QPalette.Highlight):
            palette.setColor(role, QColor(face))
        palette.setColor(QPalette.ButtonText, QColor("black"))
        widget.setPalette(palette)
    palette = button.palette()
    keys = []
    for face in ("white", "black", "white"):
        palette.setColor(QPalette.Button, QColor(face))
        button.setPalette(palette)
        # Compare the upper-left arrow's outer edge on all three consumers.
        for owner, light in ((button, face == "black"), (toolbar, True), (action, False)):
            edge = owner.icon().pixmap(16, 16, QIcon.Normal).toImage().pixelColor(1, 2)
            assert (edge.lightness() > 200) == light
        key = button.icon().cacheKey()
        action.setText(action.text() + "!")
        assert button.icon().cacheKey() == key
        keys.append(key)
    assert keys[0] != keys[1] and keys[0] == keys[2]


def test_fit_button_resolves_pressed_face_and_restores_raised_ink(persistent_window):
    from PyQt5.QtGui import QColor, QPalette
    from PyQt5.QtWidgets import QProxyStyle, QStyle

    class OppositeFaces(QProxyStyle):
        def drawComplexControl(self, control, option, painter, widget=None):
            if control == QStyle.CC_ToolButton:
                face = "black" if option.state & QStyle.State_Sunken else "white"
                painter.fillRect(option.rect, QColor(face))
            else:
                super().drawComplexControl(control, option, painter, widget)

    button = persistent_window._fit_button
    button.defaultAction().setEnabled(True)
    palette = button.palette()
    palette.setColor(QPalette.ButtonText, QColor("black"))
    palette.setColor(QPalette.Button, QColor("white"))
    button.setPalette(palette)
    style = OppositeFaces("Fusion")
    style.setParent(button)
    button.setStyle(style)

    def edge():
        return button.icon().pixmap(16, 16).toImage().pixelColor(1, 2).lightness()

    assert edge() < 125
    QTest.mousePress(button, Qt.LeftButton, pos=button.rect().center())
    try:
        assert button.isDown()
        assert edge() > 200
    finally:
        QTest.mouseRelease(button, Qt.LeftButton, pos=button.rect().center())
    assert edge() < 125


def test_theme_switch_forces_layer_thumbnails_only_once(persistent_window, monkeypatch):
    panel = persistent_window.layers_panel
    forced = []
    monkeypatch.setattr(panel, 'sync_thumbnails', lambda force=False: forced.append(force))
    persistent_window._apply_window_theme('ash')
    assert forced.count(True) == 1


def _indexed_document(layers: int = 1) -> Document:
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(
                pixels=np.arange(48, dtype=np.uint8).reshape(6, 8) % 3,
                name=f"Layer {n}",
            )
            for n in range(layers)
        ],
        palette=Palette(entries=entries, trns_length=3),
    )


@pytest.fixture
def sample_png(tmp_path):
    path = tmp_path / "sample.png"
    png_doc.save(_indexed_document(), path)
    return path


def _square_opaque_document() -> Document:
    """Opaque and 1:1, so a composited thumbnail fills its box exactly with
    no `KeepAspectRatio` letterboxing to account for in a pixel-count check."""
    pixels = np.empty((32, 32, 4), dtype=np.uint8)
    pixels[:, :, 0] = 200
    pixels[:, :, 1] = 40
    pixels[:, :, 2] = 40
    pixels[:, :, 3] = 255
    return Document(
        size=Size(32, 32), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


@pytest.fixture
def square_sample_png(tmp_path):
    path = tmp_path / "square.png"
    png_doc.save(_square_opaque_document(), path)
    return path


def _document_transparent_at_two() -> Document:
    """Like `_indexed_document`, but with the transparent entry away from 0.

    The fixture above has index 0 transparent, which is also where an untouched
    palette selection sits, so it cannot tell "the second entry was seeded
    from the transparent index" from "nothing was seeded at all". No pixel uses
    index 2 either, so a right-drag landing there cannot be a coincidence.
    """
    entries = np.array(
        [
            [0, 0, 0, 255],
            [255, 0, 0, 255],
            [0, 0, 0, 0],
            [0, 0, 255, 255],
        ],
        dtype=np.uint8,
    )
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.arange(48, dtype=np.uint8).reshape(6, 8) % 2, name="L0")
        ],
        palette=Palette(entries=entries, trns_length=3),
    )


@pytest.fixture
def transparent_two_png(tmp_path):
    path = tmp_path / "transparent-two.png"
    png_doc.save(_document_transparent_at_two(), path)
    return path


def give_extra_layers(window, count: int = 1, active: int = 0):
    """PNG has no layers, so a multi-layer document cannot come off disk, and
    the stack operations need one to act on."""
    document = window.document
    for n in range(count):
        document.add_layer(
            Layer(pixels=np.zeros((6, 8), dtype=np.uint8), name=f"Upper {n}"),
            index=n + 1,
        )
    document.active_index = active
    window._update_document_actions()
    return document


# ----------------------------------------------------------------------
# Shell
# ----------------------------------------------------------------------


def test_the_window_builds_with_no_document(window):
    assert window.document is None
    assert window.windowTitle() == "daubED"
    assert window.centralWidget() is window.canvas


def test_the_whole_menu_bar_is_present(window):
    """This deliberately replaced an earlier assertion that only File and View
    existed. The reasoning did not change (a control must never advertise
    capability the program lacks), but the way it is met did: an unbuilt menu
    now ships greyed and named rather than absent, so the menu bar describes
    the program's shape instead of its current progress."""
    titles = [action.text() for action in window.menuBar().actions()]
    assert titles == ALL_MENUS


def _view_submenus(window):
    """The View menu's own submenus, by their label, from the menu itself."""
    view = window.menuBar().actions()[2].menu()
    return {
        a.text(): a.menu() for a in view.actions() if isinstance(a.menu(), QMenu)
    }


def _labels(menu):
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def test_the_view_menu_exposes_the_zoom_and_visibility_commands(window):
    view = window.menuBar().actions()[2].menu()
    assert _labels(view) == [
        "Zoom &In",
        "Zoom &Out",
        "&Actual Size",
        "&Fit to Window",
        "&Zoom To...",
        "C&entre Image",
        "Pixel &Grid",
        "&Rulers",
        "Ruler &Steps",
        "Aspect-Corrected &View",
        "Pi&xel Aspect",
        "&Mirror",
        "&Tiling",
        "A&nimation",
        "Palette &Display",
        "&Panels",
        "Toolbar &Labels",
        "&Colour Readout",
    ]
    submenus = _view_submenus(window)
    assert _labels(submenus["Ruler &Steps"]) == [
        "&Decimal (1, 2, 5, 10)",
        "&Powers of Two (2, 4, 8, 16)",
    ]
    assert _labels(submenus["Pi&xel Aspect"]) == [
        "&320x200 on 4:3   (1.2 tall)",
        "&256x224 on 4:3   (1.17 wide)",
        "&160x200 on 4:3   (1.67 wide)",
        "&Custom...",
    ]
    assert _labels(submenus["&Mirror"]) == [
        "Mirror &Horizontally",
        "Mirror V&ertically",
        "Centre &Mirror Lines",
    ]
    assert _labels(submenus["&Tiling"]) == [
        "&None",
        "Hori&zontal",
        "&Vertical",
        "&Both",
        "Show Tile &Copies",
        "No &Overpainting",
        "Tiling &Settings...",
    ]
    assert _labels(submenus["A&nimation"]) == [
        "Frame &View",
        "Onion S&kin",
        "&First Frame",
        "P&revious Frame",
        "&Next Frame",
        "&Last Frame",
        "Pla&y Animation",
    ]
    assert _labels(submenus["Palette &Display"]) == [
        "Light Previe&w",
        "Palette Cy&cle",
        "&Default Palette Order",
    ]
    assert _labels(submenus["&Panels"]) == [
        "Show &Toolbar",
        "Show Tool &Options",
        "&Wrap Tool Options",
        "Show &Document Strip",
        "Tools",
        "Colours",
        "History",
        "Layers",
        "Colour Wheel",
        "Palette Preview",
        "Sprite Check",
        "Reference",
        "Open Reference I&mage...",
        "&Reset Panel Layout",
    ]


def test_the_view_menu_mnemonics_are_unique(window):
    """The top level and each of its grouping submenus. A dock toggle has no
    mnemonic (its text is the dock's flipping title), so those rows are left
    out rather than counted as a clash."""
    view = window.menuBar().actions()[2].menu()
    submenus = _view_submenus(window)
    for menu in (
        view,
        submenus["Ruler &Steps"],
        submenus["Pi&xel Aspect"],
        submenus["&Mirror"],
        submenus["&Tiling"],
        submenus["A&nimation"],
        submenus["Palette &Display"],
        submenus["&Panels"],
    ):
        texts = [t for t in _labels(menu) if "&" in t]
        keys = [t[t.index("&") + 1].lower() for t in texts]
        assert len(set(keys)) == len(keys), (menu.title(), keys)
    assert len([t for t in _labels(view) if "&" in t]) == 18


def test_the_image_menu_mnemonics_are_unique(window):
    """Offset and Sprite Offsets once both took O, so Alt+I, O only moved the
    highlight between them. Rows with no mnemonic are left out, not counted."""
    image = next(
        a.menu() for a in window.menuBar().actions() if a.text() == "&Image"
    )
    palette = next(a.menu() for a in image.actions() if a.text() == "&Palette")
    for menu in (image, palette):
        texts = [t for t in _labels(menu) if "&" in t]
        keys = [t[t.index("&") + 1].lower() for t in texts]
        assert len(set(keys)) == len(keys), (menu.title(), keys)
    marked = {t.replace("&", "") for t in _labels(image) if "&" in t}
    assert {"Offset...", "Sprite Offsets..."} <= marked


def test_every_view_submenu_carries_a_status_tip(window):
    """`test_every_action_carries_a_status_tip` walks into a submenu and so
    never checks the submenu's own row, which is what the pointer rests on."""
    missing = [
        text for text, menu in _view_submenus(window).items()
        if not menu.menuAction().statusTip()
    ]
    assert missing == []
    assert len(_view_submenus(window)) == 9


def _menu_bar_submenus(window):
    """Every submenu reachable from the menu bar, nested ones included, as
    `(path, menu)`, leaving out category submenus holding only operations:
    their labels come from each operation's `category`, so no fixed sentence
    fits them. One led by a dialog row (Colour, for one) is walked and needs a tip."""
    operation_actions = set(window._operation_actions.values())
    found = []

    def walk(menu, path):
        for action in menu.actions():
            submenu = action.menu()
            if not isinstance(submenu, QMenu):
                continue
            rows = [a for a in submenu.actions() if not a.isSeparator()]
            if rows and all(a in operation_actions for a in rows):
                continue
            found.append((f"{path} > {action.text()}", submenu))
            walk(submenu, f"{path} > {action.text()}")

    for top in window.menuBar().actions():
        walk(top.menu(), top.text())
    return found


def test_every_menu_bar_submenu_carries_a_status_tip(window):
    """The View menu's check above, for every menu: a tip set on the `QMenu`
    itself never reaches the status bar, only its row's `menuAction()` tip."""
    submenus = _menu_bar_submenus(window)
    missing = [path for path, menu in submenus if not menu.menuAction().statusTip()]
    assert missing == []
    paths = [path for path, _menu in submenus]
    for expected in (
        "&File > Open &Recent",
        "&Image > &Palette",
        "&Window > &Add Image to Group",
        "&Window > &Open Group",
        "&Macros > &Scripts",
        "&Adjustments > Colour > Apply Recolour &Recipe",
    ):
        assert expected in paths, (expected, paths)


def test_the_view_submenus_stay_open_with_nothing_loaded(window):
    """With no image every Animation row is greyed, and the submenu staying
    enabled is what lets each greyed row's status tip say why."""
    assert not window._actions["frame-play"].isEnabled()
    closed = [
        text for text, menu in _view_submenus(window).items()
        if not (menu.isEnabled() and menu.menuAction().isEnabled())
    ]
    assert closed == []


def test_resting_on_a_view_submenu_row_shows_its_tip(window, qapp):
    """End to end for the test above: Qt shows the row's `menuAction()` tip
    and never the `QMenu`'s own. Shown, since a hidden menu takes no hover."""
    view = window.menuBar().actions()[2].menu()
    animation = _view_submenus(window)["A&nimation"]
    window.show()
    try:
        window.menuBar().setActiveAction(view.menuAction())
        qapp.processEvents()
        window.statusBar().clearMessage()
        view.setActiveAction(animation.menuAction())
        qapp.processEvents()
        assert window.status_message == animation.menuAction().statusTip()
        assert window.status_message.startswith("Show one layer")
    finally:
        animation.hide()
        view.hide()
        window.menuBar().setActiveAction(None)
        window.hide()


def test_resting_on_the_open_recent_row_shows_its_tip(window, qapp):
    """The same end-to-end check outside the View menu, on a row that once
    carried its tip on the `QMenu` and so showed an empty bar."""
    file_menu = window.menuBar().actions()[0].menu()
    recent = window._recent_menu
    window.show()
    try:
        window.menuBar().setActiveAction(file_menu.menuAction())
        qapp.processEvents()
        window.statusBar().clearMessage()
        file_menu.setActiveAction(recent.menuAction())
        qapp.processEvents()
        assert window.statusBar().currentMessage() == "Reopen a recently opened image."
    finally:
        recent.hide()
        file_menu.hide()
        window.menuBar().setActiveAction(None)
        window.hide()


#: Every registered command the View menu carries, by id. Written out rather
#: than read from the registry, so a row lost or doubled by a move shows here.
VIEW_MENU_COMMANDS = (
    "view-zoom-in",
    "view-zoom-out",
    "view-zoom-actual",
    "view-zoom-fit",
    "view-zoom-to",
    "view-centre",
    "view-grid",
    "view-rulers",
    "view-pixel-aspect",
    "view-wrap-tool-options",
    "view-mirror-h",
    "view-mirror-v",
    "view-mirror-centre",
    "view-tile-none",
    "view-tile-h",
    "view-tile-v",
    "view-tile-both",
    "view-tiling",
    "view-tile-no-overpaint",
    "view-tile-settings",
    "view-frames",
    "view-onion-skin",
    "frame-first",
    "frame-prev",
    "frame-next",
    "frame-last",
    "frame-play",
    "view-light-preview",
    "view-palette-cycle",
    "view-reset-panels",
)


def test_each_view_command_is_reachable_from_the_view_menu_exactly_once(window):
    view = window.menuBar().actions()[2].menu()
    reachable = list(walk_actions(view))
    for key in VIEW_MENU_COMMANDS:
        action = window._actions[key]
        assert sum(a is action for a in reachable) == 1, key
    for widget in (
        window.toolbar, window.options_strip, window.document_strip, *window.panels
    ):
        toggle = widget.toggleViewAction()
        assert sum(a is toggle for a in reachable) == 1, toggle.text()


def test_every_action_carries_a_status_tip(window):
    """Including the disabled ones, especially the disabled ones. Qt routes
    these to the status bar for free, so a greyed item can say why it is
    greyed at the moment someone points at it."""
    missing = [a.text() for a in walk_actions(window.menuBar()) if not a.statusTip()]
    assert missing == []


#: Actions Qt builds itself, whose wiring is Qt's rather than ours. `receivers`
#: refuses to report on an action not created from Python, so they are named
#: here instead of skipped silently: a skip nobody enumerates is where a
#: genuinely unwired action would hide.
#: `sample_png` is indexed, so the merged colour dock's toggle reads "Palette"
#: rather than "Colours" here: one toggle action for the one dock, titled
#: for whichever page the open document actually uses.
QT_PROVIDED_ACTIONS = {
    "Show &Toolbar",
    "Show Tool &Options",
    "Show &Document Strip",
    "Tools",
    "Palette",
    "History",
    "Layers",
    "Colour Wheel",
    "Palette Preview",
    "Sprite Check",
    "Reference",
}


def test_every_enabled_action_is_connected_to_something(window, sample_png):
    """An enabled action with no receiver is a button that does nothing, which
    is worse than a disabled one because it gives no reason."""
    window.load_path(sample_png)
    unreportable = set()
    for action in walk_actions(window.menuBar()):
        if not action.isEnabled():
            continue
        try:
            count = action.receivers(action.triggered)
        except RuntimeError:
            unreportable.add(action.text())
            continue
        assert count > 0, action.text()
    # Qt 5.15.2 (the last Windows wheel) answers for its own actions instead
    # of refusing, and reports them connected; a stale name still fails where
    # Qt refuses, which is everywhere else.
    accepted = [QT_PROVIDED_ACTIONS]
    if QT_VERSION_STR == "5.15.2":
        accepted.append(set())
    assert unreportable in accepted


def test_the_disabled_set_is_exactly_the_unbuilt_features(window, sample_png):
    """With a three-layer document open and the middle layer selected, so
    that actions disabled merely because of what is open (nothing loaded, or
    a layer already at the top of the stack) do not muddle the list.

    The undo of one of those added layers is the same idea one step further:
    Undo and Redo are now disabled by an *empty history* rather than by being
    unbuilt, so the document has to be left mid-stack (something to undo and
    something to redo) for this list to mean what it says.

    **A second, throwaway document is opened first**, so Next/Previous Image
    are enabled by having somewhere to cycle to, the same "arrange it
    honestly" answer this test already gives Deselect: they are gated on
    `len(docset) >= 2` rather than on a document being open at all, and one
    document would put them in this list for a document-state fact, not for
    being unbuilt. `load_path` appends and activates, so the sample stays the
    active document every assertion below reads.
    """
    window.new_file()
    window.load_path(sample_png)
    # Document groups: Remove/Rename/Delete Group are gated on the
    # active document actually being in a group, a document-state fact
    # rather than an unbuilt one, so the sample joins one honestly here
    # rather than being excused. New Group is already enabled by the sample
    # having a path.
    window.document_groups.add("Test Group", paths=[sample_png])
    window._update_document_actions()
    give_extra_layers(window, count=2, active=1)
    # Deselect is disabled by *nothing being selected*, which is a fact about
    # the document rather than about the build. Selecting something keeps it
    # out of the list honestly, rather than excusing it the way the two
    # conversions have to be: an excused entry is one that can go dead
    # without anything noticing.
    #
    # **Before the history sequence below, not after.** Selecting is itself a
    # recorded edit, and a new edit clears the redo list, so doing it last
    # would leave Redo disabled and put it in this list.
    window.select_all()
    assert window.document.selection is not None
    # Paste is disabled by an *empty clipboard*, the same kind of fact. Copying
    # is what fills it, and it needs the selection above, which is why this
    # is here rather than at the top. Cut and Copy come live with the selection
    # alone, so the sample's palette having a transparent index is load-bearing
    # for this list and is asserted rather than assumed.
    assert window.document.can_add_blank_layer()
    assert window.copy()
    assert window._actions["edit-paste"].isEnabled()
    # Copy Selection and Paste Selection are the same shape one level down:
    # Copy Selection needs only the selection above, and Paste Selection is
    # disabled by the clipboard not yet holding polygon JSON, which Copy
    # Selection is what supplies. `copy_selection` writes plain text to the
    # system clipboard, which replaces what `copy` put there, but Paste's own
    # enabled state reads the native in-process block first
    # (`_prefer_native_clipboard`), so this does not undo the assertion above.
    assert window.copy_selection()
    assert window._actions["edit-paste-selection"].isEnabled()
    # Two recorded edits and one undo, leaving the stack in its middle.
    #
    # **The layer starts hidden, and that is not incidental.** A visibility
    # toggle was chosen here because it "changes nothing else this list
    # depends on", which stopped being true when Cut arrived: Cut is gated on
    # the active layer being writable, and hidden is not writable. Toggling
    # twice from *visible* and undoing once leaves the layer hidden, which
    # correctly greys Cut and would read as Cut being unbuilt. Starting from
    # hidden lands the same three steps on visible instead. Set directly
    # rather than through a command, the way `give_extra_layers` builds the
    # stack behind the history's back, so it is not one of the two edits.
    window.document.active_layer.visible = False
    window.toggle_layer_visibility()
    window.toggle_layer_visibility()
    window.undo()
    assert window.document.active_layer.visible, "the undo has to land on visible"
    assert window.document.history.can_undo and window.document.history.can_redo
    disabled = [
        a.text()
        for a in walk_actions(window.menuBar())
        if not a.isEnabled() and a.text() not in EXCUSED_FROM_THE_DISABLED_SET
    ]
    assert disabled == PERMANENTLY_DISABLED


def _menu_bar_controls(window):
    return list(walk_actions(window.menuBar()))


def _options_strip_controls(window):
    """The option controls only. `findChildren(QWidget)` would also return the
    labels beside them and a spin box's own internal line edit and buttons,
    and those follow their parent's enabled state without carrying a reason of
    their own, so they would fail this as a matter of course."""
    from daubed.ui.toolbars import OptionComboBox, OptionSpinBox

    return window.options_strip.findChildren((OptionSpinBox, OptionComboBox))


def _tools_panel_controls(window):
    return list(window.tools_panel.buttons.values())


def _favourites_row_controls(window):
    """The row's buttons and the More menu's actions, which grey for their
    own reasons and are reached with the menu shut through a shortcut."""
    dock = window.colour_dock
    return list(dock.favourite_buttons) + list(dock.favourite_actions.values())


def _with_an_indexed_document(window, sample_png):
    """The Brush on an indexed document is what greys an options-strip field:
    there is no dithered-edge choice to make when the palette decides the
    colours, so `Edge` is refused and reads `Stipple`. `sample_png` is
    indexed, which is why it is the fixture used here."""
    window.load_path(sample_png)
    window.select_tool("brush")


def _with_nothing_open(window, sample_png):
    """The Tools panel's greyed state, and **not the one this check was
    written expecting.** The complaint that produced it named the panel's
    "unbuilt rows", but `built_tools()` is now `tuple(TOOL_CLASSES)` and the
    panel's rows are exactly that set, so there is no unbuilt row left to
    grey. What greys the panel today is having no document, which is just as
    much a control that has to say why it cannot be pressed."""
    assert window.document is None


#: Every surface a disabled control can appear on: how to put the window in a
#: state where that surface has something greyed, and how to reach its
#: controls.
#:
#: **The registry is the whole point.** The rule that nothing greyed may
#: advertise a capability without saying why used to be checked by walking
#: `menuBar()`, which was the only surface when it was written. Two more
#: arrived (the tool options strip's refused fields, the Tools panel's rows)
#: and each got its own separate assertion, so a fourth would have needed a
#: fourth. One row here is what a fourth surface costs now.
#:
#: **Arranging per surface rather than once for all three** because they do
#: not grey under the same conditions: the strip needs a document open and the
#: panel needs one closed, so a single shared arrangement could only ever
#: exercise two of the three and would pass vacuously on the third.
DISABLED_REASON_SURFACES = {
    "menu bar": (_with_an_indexed_document, _menu_bar_controls),
    "tool options strip": (_with_an_indexed_document, _options_strip_controls),
    "tools panel": (_with_nothing_open, _tools_panel_controls),
    "favourites row": (_with_nothing_open, _favourites_row_controls),
}


@pytest.mark.parametrize("surface", sorted(DISABLED_REASON_SURFACES))
def test_every_disabled_control_says_why_it_is_disabled(
    window, sample_png, surface
):
    """One check over every surface, replacing three that each knew about one.

    **A greyed control that cannot say why is the defect this exists for**: it
    is indistinguishable from a control that has stopped working, and unlike
    an enabled one it cannot be clicked to find out. Qt routes a `statusTip`
    to the status bar on hover and a `toolTip` to a tip beside the pointer,
    so either satisfies the rule; having neither does not.
    """
    arrange, reach = DISABLED_REASON_SURFACES[surface]
    arrange(window, sample_png)
    controls = reach(window)
    disabled = [control for control in controls if not control.isEnabled()]
    # Vacuous otherwise: a surface with nothing greyed on it would pass this
    # while saying nothing at all, and would go on passing after the reasons
    # were deleted.
    assert disabled, f"{surface} has nothing disabled to check"
    silent = [
        control
        for control in disabled
        if not (control.statusTip() or control.toolTip())
    ]
    assert silent == [], f"{surface}: greyed with no reason given"


def test_the_surface_registry_covers_every_surface_the_window_builds(
    window, sample_png
):
    """The registry's own guard. It is a hand-written list, so the failure it
    invites is a fourth surface that simply never joins it, and that failure is
    silent: the three named ones go on passing.

    Checked against the window's own attributes rather than against a second
    hand-written list, which would drift the same way.
    """
    covered = {"menuBar", "options_strip", "tools_panel", "colour_dock"}
    assert set(DISABLED_REASON_SURFACES) == {
        "menu bar",
        "tool options strip",
        "tools panel",
        "favourites row",
    }
    for name in covered:
        assert getattr(window, name, None) is not None, (
            f"{name} is registered but the window no longer has it"
        )


def test_document_actions_are_disabled_until_something_is_open(window, sample_png):
    close = window._actions["file-close"]
    zoom_in = window._actions["view-zoom-in"]
    assert close.isEnabled() is False
    assert zoom_in.isEnabled() is False
    window.load_path(sample_png)
    assert close.isEnabled() is True
    assert zoom_in.isEnabled() is True
    window.close_file()
    assert close.isEnabled() is False


# ----------------------------------------------------------------------
# Layers menu
# ----------------------------------------------------------------------


def test_no_layer_operation_is_waiting_on_anything_now(window, sample_png):
    """One list drives both this menu and the Layers panel. Two lists would
    drift, and the failure mode of drift is a control that quietly destroys a
    layer with no way back.

    The list is empty: Add, Duplicate and Delete came off it when they shipped
    under the "this build has no Save" safety net, and Merge Down comes off it
    with the undo stack that replaces that net. The seam stays, and this is
    what keeps it honest: whatever goes on the list must still be disabled
    in both places.
    """
    window.load_path(sample_png)
    disabled = {
        a.text() for a in walk_actions(window.menuBar()) if not a.isEnabled()
    }
    assert set(UNBUILT_LAYER_ACTIONS) <= disabled
    assert UNBUILT_LAYER_ACTIONS == ()


def test_add_duplicate_and_delete_are_inert_with_nothing_open(window):
    """An enabled action with no document is the same defect as a menu
    advertising an unbuilt feature, one scope smaller, and calling one anyway
    must not raise out of a Qt slot."""
    for key in ("layer-add", "layer-duplicate", "layer-delete"):
        assert window._actions[key].isEnabled() is False
    window.add_layer()
    window.duplicate_layer()
    window.delete_layer()
    assert window.document is None


def test_duplicate_layer_copies_the_selected_layer(window, sample_png):
    window.load_path(sample_png)
    document = window.document
    original = document.active_layer

    window.duplicate_layer()
    assert len(document.layers) == 2
    copy = document.layers[1]
    assert copy.uid != original.uid
    assert np.array_equal(copy.pixels, original.pixels)
    document.validate()


def test_add_layer_leaves_the_picture_alone(window, sample_png):
    """An empty layer over anything is a no-op on screen. On an indexed
    document that is only true if the fill is the transparent index."""
    from daubed.core.document import save_flatten

    window.load_path(sample_png)
    document = window.document
    before = save_flatten(document)

    window.add_layer()
    assert len(document.layers) == 2
    assert np.array_equal(save_flatten(document), before)
    document.validate()


def test_delete_layer_gates_at_the_last_layer(window, sample_png):
    window.load_path(sample_png)
    document = give_extra_layers(window, count=1)
    assert window._actions["layer-delete"].isEnabled() is True

    window.delete_layer()
    assert len(document.layers) == 1
    assert window._actions["layer-delete"].isEnabled() is False

    window.delete_layer()  # inert rather than raising
    assert len(document.layers) == 1
    document.validate()


def test_a_panel_stack_edit_updates_the_menus_enablement(window, sample_png):
    """The panel can now change how many layers there are, and Delete is gated
    on exactly that. Without the wiring the menu keeps the enablement it had
    before the panel's edit: a live Delete Layer down to the last layer,
    which then refuses."""
    window.load_path(sample_png)
    assert window._actions["layer-delete"].isEnabled() is False

    window.layers_panel.duplicate_layer()
    assert window._actions["layer-delete"].isEnabled() is True

    window.layers_panel.delete_layer()
    assert window._actions["layer-delete"].isEnabled() is False


def test_add_layer_is_greyed_with_a_reason_on_a_palette_with_no_empty_colour(
    window, sample_png
):
    """No index means "empty" in such a palette, so the command explains
    itself rather than filling with index 0 and painting over everything."""
    from daubed.core.palette import Palette
    from daubed.ui.main_window import NO_TRANSPARENT_INDEX

    window.load_path(sample_png)
    opaque = np.array(
        [[0, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    window.document.palette = Palette(entries=opaque, trns_length=None)
    window._update_document_actions()

    action = window._actions["layer-add"]
    assert action.isEnabled() is False
    assert action.statusTip() == NO_TRANSPARENT_INDEX

    window.add_layer()  # inert rather than raising
    assert len(window.document.layers) == 1


def test_toggling_visibility_changes_the_layer_and_keeps_it_valid(
    window, sample_png
):
    window.load_path(sample_png)
    layer = window.document.active_layer
    assert layer.visible is True
    window.toggle_layer_visibility()
    assert layer.visible is False
    window.document.validate()


def test_arrowing_through_blend_modes_and_toggling_visibility_redraws_and_undoes_each(
    window, qapp
):
    """Through the Layers panel's own controls on two different truecolour
    layers, the top one covering only part of the canvas: every Down in the
    blend combo and the visibility tick is one undo step, the display matches
    the flattened picture after each, and undoing them one at a time walks
    back through the same states.

    Revert: drop the dirty rect `_acknowledge_field` adds for the layer's
    coverage. The acknowledged change then redraws nothing and goes stale.
    """
    from tests.display_oracle import assert_display_matches
    from tests.test_canvas_widget import render_to_image

    size = Size(12, 10)
    ys, xs = np.mgrid[0 : size.h, 0 : size.w]
    bottom = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    bottom[..., 0], bottom[..., 1], bottom[..., 2] = xs * 20, ys * 25, 90
    bottom[..., 3] = 255
    top = np.zeros_like(bottom)
    top[2:8, 3:10, 0], top[2:8, 3:10, 1], top[2:8, 3:10, 2] = 230, 60, 150 + ys[2:8, 3:10]
    top[2:8, 3:10, 3] = 180
    document = Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=bottom, name="Bottom"), Layer(pixels=top, name="Top")],
    )
    document.active_index = 1
    window._adopt_document(document, None)
    window.show()
    qapp.processEvents()

    def check_display():
        render_to_image(window.canvas)
        assert_display_matches(window.canvas._item._compositor._buffer.array, document)

    layer = document.layers[1]
    history = document.history
    blend = window.layers_panel.blend
    check_display()
    states = [(layer.blend_mode, layer.visible)]
    while blend.currentIndex() < blend.count() - 1:
        before = len(history.undo_items())
        QTest.keyClick(blend, Qt.Key_Down)
        assert layer.blend_mode is blend.currentData()
        assert len(history.undo_items()) == before + 1
        states.append((layer.blend_mode, layer.visible))
        check_display()
    assert {mode for mode, _ in states} == set(BlendMode)

    row = window.layers_panel.list.item(0)
    assert row.text() == "Top"
    row.setCheckState(Qt.Unchecked)
    assert layer.visible is False
    assert len(history.undo_items()) == len(states)
    states.append((layer.blend_mode, layer.visible))
    check_display()

    for expected in reversed(states[:-1]):
        window._actions["edit-undo"].trigger()
        qapp.processEvents()
        assert (layer.blend_mode, layer.visible) == expected
        check_display()
    assert history.undo_items() == ()


def test_renaming_a_layer_goes_through_the_model(window, sample_png, monkeypatch):
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QInputDialog.getText", lambda *a, **k: ("Sky", True)
    )
    window.load_path(sample_png)
    window.rename_layer()
    assert window.document.active_layer.name == "Sky"


def test_a_cancelled_rename_changes_nothing(window, sample_png, monkeypatch):
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QInputDialog.getText", lambda *a, **k: ("Sky", False)
    )
    window.load_path(sample_png)
    before = window.document.active_layer.name
    window.rename_layer()
    assert window.document.active_layer.name == before


def test_raise_and_lower_move_the_layer_and_gate_at_the_ends(window, sample_png):
    window.load_path(sample_png)
    document = give_extra_layers(window)
    assert window._actions["layer-lower"].isEnabled() is False
    assert window._actions["layer-raise"].isEnabled() is True

    bottom = document.layers[0]
    window.raise_layer()
    assert document.layers[1] is bottom
    assert window._actions["layer-raise"].isEnabled() is False
    assert window._actions["layer-lower"].isEnabled() is True
    document.validate()


def test_a_layer_operation_bumps_the_revision(window, sample_png):
    """A missed bump leaves the compositor's fingerprint unchanged, so the
    canvas shows stale pixels, which is worse than a redundant flatten."""
    window.load_path(sample_png)
    document = give_extra_layers(window)
    before = document.revision
    window.toggle_layer_visibility()
    assert document.revision > before


# ----------------------------------------------------------------------
# Toolbar
# ----------------------------------------------------------------------


def test_the_toolbar_shares_action_objects_with_the_menus(window):
    """Identity, not text equality. Three separate actions would have three
    enabled states and three checked states to keep in step, and they would
    eventually disagree, most visibly on the pixel grid toggle, where the
    button and the menu tick would say different things about one canvas."""
    on_toolbar = {a for a in window.toolbar.actions() if not a.isSeparator()}
    for key in (
        "file-open",
        "file-close",
        "view-zoom-in",
        "view-zoom-out",
        "view-zoom-actual",
        "view-zoom-fit",
        "view-grid",
    ):
        assert window._actions[key] in on_toolbar


def test_the_mirror_toggles_start_off_and_reach_the_canvas_and_the_tool_context(
    window, sample_png
):
    """Window state, off at every launch, pushed to the canvas for the axes
    and read into every tool context, so the next press mirrors."""
    from daubed.core.geometry import NO_SYMMETRY, Symmetry
    from daubed.tools.pencil import PencilTool

    window.load_path(sample_png)
    across, down = window._actions["view-mirror-h"], window._actions["view-mirror-v"]
    assert across.isCheckable() and down.isCheckable()
    assert not across.isChecked() and not down.isChecked()
    assert command_registry.default_for("view-mirror-h") == ("", "")
    assert command_registry.default_for("view-mirror-v") == ("", "")
    assert window.canvas.tool_context().symmetry == NO_SYMMETRY

    across.setChecked(True)
    assert window.canvas.symmetry == Symmetry(horizontal=True)
    down.setChecked(True)
    assert window.canvas.symmetry == Symmetry(horizontal=True, vertical=True)
    across.setChecked(False)
    assert window.canvas.symmetry == Symmetry(vertical=True)
    down.setChecked(False)
    assert window.canvas.symmetry == NO_SYMMETRY

    across.setChecked(True)
    ctx = window.canvas.tool_context()
    assert ctx.symmetry == Symmetry(horizontal=True)
    doc = window._document
    before = doc.layers[0].pixels.copy()
    pencil = PencilTool()
    pencil.on_press(ctx, 1, 2)
    pencil.on_release(ctx, 1, 2)
    changed = np.argwhere(doc.layers[0].pixels != before)
    assert sorted(map(tuple, changed)) == [(2, 1), (2, doc.size.w - 2)]


def test_a_mirror_toggle_reaches_a_pending_shape_at_once(window, sample_png, qapp):
    """Revert: drop the `symmetry_changed` call from `_set_symmetry_flag`. The
    pending rectangle keeps showing one copy until the next move."""
    window.load_path(sample_png)
    window.select_tool("shapes")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 1), (3, 2))
    assert window.canvas.tool_is_live
    alone = window.canvas.floating_block
    assert alone is not None

    window._actions["view-mirror-h"].setChecked(True)
    mirrored = window.canvas.floating_block
    assert mirrored is not alone
    assert mirrored.mask.sum() == 2 * alone.mask.sum()

    window._actions["view-mirror-h"].setChecked(False)
    assert window.canvas.floating_block.mask.sum() == alone.mask.sum()


@pytest.mark.parametrize("key", ["view-mirror-h", "view-tile-h", "view-tile-v"])
def test_a_mirror_toggle_does_not_reach_a_floating_moves_options_changed(
    window, sample_png, qapp, monkeypatch, key
):
    """Revert: route the toggle through `_tool_options_changed`. Move's
    `options_changed` re-announces its resampling fallback, so a toggle over
    a floating piece must not reach it, a tile mode as much as a mirror toggle."""
    from daubed.tools.move import MoveTool

    window.load_path(sample_png)
    window._actions["edit-select-all"].trigger()
    window.select_tool("move")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 1), (2, 1))
    assert isinstance(window.canvas.tool, MoveTool)
    assert window.canvas.tool_is_live
    calls = []
    monkeypatch.setattr(MoveTool, "options_changed", lambda self, ctx: calls.append(ctx))

    # `trigger`, as the menu does: a tile mode is a radio in an exclusive group.
    window._actions[key].trigger()
    assert calls == []


def _live_preview(window):
    """What a live tool shows: its floating block, and the layer a gradient
    writes into live."""
    block = window.canvas.floating_block
    shown = None if block is None else (block.origin, block.mask.tobytes())
    return shown, window.document.layers[0].pixels.tobytes()


def _go_live(window, qapp, monkeypatch, tool):
    """`tool` holding content a commit would land, near the left edge."""
    window.select_tool(tool)
    if tool == "text":
        window.canvas.tool.set_option("size", 10)
        _press_and_type(window.canvas, (2, 2), "Hi")
    else:
        _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 1), (5, 3))
    qapp.processEvents()
    assert window.canvas.tool_is_live


# Controls: `set_tile_mode` or `set_tile_no_overpaint` skipping `_symmetry_reaches_live_tool`,
# red (re-run 2026-12-01); `_tiling_settings_command` not forwarding after OK, red at the OK.
@pytest.mark.parametrize("tool", ["shapes", "line", "text", "gradient"])
def test_a_tile_mode_and_a_tiling_settings_ok_reach_a_live_tool_at_once(
    window, qapp, monkeypatch, tool
):
    """At interval 8 on 32x16, tiling mode Horizontal gives the pending
    content (or the live gradient) its copies the moment it changes, and None
    loses them again; a Tiling Settings OK to interval 16 changes them once
    more."""
    from daubed.core.geometry import Symmetry
    from daubed.ui.tiling_dialog import TilingDialog

    window.new_file(Size(32, 16))
    window.canvas.set_symmetry(Symmetry(interval_horizontal=8))
    _go_live(window, qapp, monkeypatch, tool)
    alone = _live_preview(window)

    window._actions["view-tile-h"].trigger()
    tiled = _live_preview(window)
    assert tiled != alone
    window._actions["view-tile-none"].trigger()
    assert _live_preview(window) == alone
    window._actions["view-tile-h"].trigger()
    assert _live_preview(window) == tiled
    # No Overpainting reaches it the same way: its copies go and come back.
    window._actions["view-tile-no-overpaint"].trigger()
    assert _live_preview(window) == alone
    window._actions["view-tile-no-overpaint"].trigger()
    assert _live_preview(window) == tiled

    def exec_(dialog):
        dialog._across.setValue(16)
        return QDialog.Accepted

    monkeypatch.setattr(TilingDialog, "exec_", exec_)
    window._actions["view-tile-settings"].trigger()
    assert window.canvas.symmetry.interval_horizontal == 16
    assert window.canvas.tool_is_live
    assert _live_preview(window) not in (alone, tiled)


def _at_eight_times(window, qapp):
    canvas = window.canvas
    canvas.set_zoom_index(ZOOM_STEPS.index(8.0))
    canvas.center_on_image()
    qapp.processEvents()
    return canvas


def _knob_pos(window, axis, end):
    """The viewport position of one mirror knob's centre."""
    canvas = window.canvas
    for knob_axis, knob_end, rect in canvas._item._mirror_knobs(canvas.scale):
        if (knob_axis, knob_end) == (axis, end):
            return canvas.mapFromScene(rect.center())
    raise AssertionError(f"no {axis}/{end} knob shown")


def _mouse(canvas, kind, pos, button=Qt.NoButton, buttons=Qt.NoButton):
    handler = {
        QEvent.MouseButtonPress: canvas.mousePressEvent,
        QEvent.MouseMove: canvas.mouseMoveEvent,
        QEvent.MouseButtonRelease: canvas.mouseReleaseEvent,
    }[kind]
    handler(QMouseEvent(kind, QPointF(pos), button, buttons, Qt.NoModifier))


def _drag_mirror_knob(window, qapp, axis, end, travel):
    """Drag one knob `travel` device pixels along its line's axis at 8x, where
    eight device pixels are one image pixel, two half pixels."""
    from PyQt5.QtCore import QPoint

    canvas = _at_eight_times(window, qapp)
    start = _knob_pos(window, axis, end)
    finish = start + (QPoint(travel, 0) if axis == "x" else QPoint(0, travel))
    _mouse(canvas, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    _mouse(canvas, QEvent.MouseMove, finish, Qt.NoButton, Qt.LeftButton)
    _mouse(canvas, QEvent.MouseButtonRelease, finish, Qt.LeftButton)


def _second_png(tmp_path):
    """Another 8x6 image: the same size as `sample_png`, so only per-image
    state can keep a moved line from showing on it."""
    path = tmp_path / "second.png"
    png_doc.save(_indexed_document(), path)
    return path


# Control: `_on_mirror_axes_moved` skipping the entry write brings A back
# centred: red.
def test_each_open_image_keeps_its_own_mirror_lines(window, sample_png, tmp_path, qapp):
    """Move a line on A and the status bar says where; B opens centred;
    back on A the moved line returns to the tool context a press reads.
    Centre Mirror Lines, unbound and needing an image, puts A's back, and
    that sticks across a switch."""
    from daubed.core.geometry import CENTRED

    centre = window._actions["view-mirror-centre"]
    assert command_registry.default_for("view-mirror-centre") == ("", "")
    assert not centre.isEnabled() and not centre.isCheckable()
    window.load_path(sample_png)
    assert centre.isEnabled()
    window._actions["view-mirror-h"].setChecked(True)
    window._actions["view-mirror-v"].setChecked(True)
    _drag_mirror_knob(window, qapp, "x", "top", 8)
    assert re.search(r"\bx 5(?![.\d])", window.status_message), window.status_message
    _drag_mirror_knob(window, qapp, "y", "left", -4)
    assert re.search(r"\by 2\.5(?!\d)", window.status_message), window.status_message
    moved = window.canvas.tool_context().symmetry.axes
    assert moved.lines(Size(8, 6)) == (10, 5)

    window.load_path(_second_png(tmp_path))
    assert window.canvas.tool_context().symmetry.axes == CENTRED
    window.activate_document(0)
    assert window.canvas.tool_context().symmetry.axes == moved
    assert window.canvas.symmetry.horizontal and window.canvas.symmetry.vertical

    centre.trigger()
    assert window.canvas.tool_context().symmetry.axes == CENTRED
    window.activate_document(1)
    window.activate_document(0)
    assert window.canvas.tool_context().symmetry.axes == CENTRED


# Control: the drag starting from the stored `x2` rather than from
# `lines(document.size)` jumps the line to the old size's place: red.
def test_a_crop_shows_the_lines_centred_and_its_undo_brings_them_back(
    window, sample_png, qapp
):
    """A moved line belongs to the size it was placed at. After a crop both
    read as centred, and a knob dragged then starts from the centre while
    the other line stays centred; undoing the crop restores the move."""
    window.load_path(sample_png)
    window._actions["view-mirror-h"].setChecked(True)
    window._actions["view-mirror-v"].setChecked(True)
    _drag_mirror_knob(window, qapp, "x", "top", 8)
    # y2 = 5, not the cropped image's centre of 4, so a kept stale y2 shows.
    _drag_mirror_knob(window, qapp, "y", "left", -4)
    assert window.canvas.symmetry.axes.lines(Size(8, 6)) == (10, 5)

    commands.set_selection(window.document, Selection.from_rect(Rect(0, 0, 6, 4)))
    window.crop_to_selection()
    assert window.document.size == Size(6, 4)
    assert window.canvas.tool_context().symmetry.axes.lines(Size(6, 4)) == (6, 4)
    window.undo()
    assert window.document.size == Size(8, 6)
    assert window.canvas.tool_context().symmetry.axes.lines(Size(8, 6)) == (10, 5)

    window.redo()
    assert window.document.size == Size(6, 4)
    _drag_mirror_knob(window, qapp, "x", "top", 8)
    assert window.canvas.tool_context().symmetry.axes.lines(Size(6, 4)) == (8, 4)


# Control: `set_document` leaving the knob drag running writes A's dragged
# line into B's entry: red.
def test_a_document_switch_mid_drag_leaves_the_incoming_lines_alone(
    window, sample_png, tmp_path, qapp
):
    from PyQt5.QtCore import QPoint

    from daubed.core.geometry import CENTRED

    window.load_path(sample_png)
    window.load_path(_second_png(tmp_path))
    window.activate_document(0)
    window._actions["view-mirror-h"].setChecked(True)
    canvas = _at_eight_times(window, qapp)
    start = _knob_pos(window, "x", "top")
    _mouse(canvas, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    window.activate_document(1)
    _mouse(canvas, QEvent.MouseMove, start + QPoint(16, 0), Qt.NoButton, Qt.LeftButton)
    _mouse(canvas, QEvent.MouseButtonRelease, start + QPoint(16, 0), Qt.LeftButton)
    assert window._docset[1].mirror_axes == CENTRED
    assert window._docset[0].mirror_axes == CENTRED
    assert window.canvas.symmetry.axes == CENTRED


# Control: `_mirror_knob_at` without its `cursor_at` check hands the knob a
# press on the Gradient's endpoint, and the line moves instead: red.
def test_a_tool_handle_under_a_knob_takes_the_press(window, sample_png, qapp):
    """A Gradient endpoint dragged out under the vertical line's top knob is
    still the Gradient's to drag, and the line stays put."""
    from PyQt5.QtCore import QPoint

    from daubed.core.geometry import CENTRED

    window.load_path(sample_png)
    window._actions["view-mirror-h"].setChecked(True)
    window.select_tool("gradient")
    canvas = _at_eight_times(window, qapp)
    knob = _knob_pos(window, "x", "top")
    x, y, _ = canvas.image_position(knob)
    inside = canvas.mapFromScene(QPointF(2.5, 2.5))
    _mouse(canvas, QEvent.MouseButtonPress, inside, Qt.LeftButton, Qt.LeftButton)
    _mouse(canvas, QEvent.MouseMove, knob, Qt.NoButton, Qt.LeftButton)
    _mouse(canvas, QEvent.MouseButtonRelease, knob, Qt.LeftButton)
    assert canvas.tool_is_live
    assert (x, y) in canvas.handles.points, "the premise: the endpoint is under the knob"

    _mouse(canvas, QEvent.MouseButtonPress, knob, Qt.LeftButton, Qt.LeftButton)
    _mouse(canvas, QEvent.MouseMove, knob + QPoint(16, 0), Qt.NoButton, Qt.LeftButton)
    _mouse(canvas, QEvent.MouseButtonRelease, knob + QPoint(16, 0), Qt.LeftButton)
    assert canvas.symmetry.axes == CENTRED
    assert (x + 2, y) in canvas.handles.points


def test_the_tile_modes_start_at_none_and_reach_the_canvas_and_the_tool_context(
    window, sample_png
):
    """The tile flags are one radio choice over None, Horizontal, Vertical and
    Both, independent of the mirror pair, ending in a press off the right edge
    that lands at the left."""
    from daubed.core.geometry import NO_SYMMETRY, Symmetry
    from daubed.tools.pencil import PencilTool

    window.load_path(sample_png)
    keys = ("view-tile-none", "view-tile-h", "view-tile-v", "view-tile-both")
    modes = {key: window._actions[key] for key in keys}

    def checked():
        return [key for key, action in modes.items() if action.isChecked()]

    assert all(action.isCheckable() for action in modes.values())
    assert checked() == ["view-tile-none"]
    for key in keys:
        assert command_registry.default_for(key) == ("", "")
    assert window.canvas.symmetry == NO_SYMMETRY

    modes["view-tile-h"].trigger()
    assert window.canvas.symmetry == Symmetry(tile_horizontal=True)
    window._actions["view-mirror-h"].setChecked(True)
    modes["view-tile-both"].trigger()
    assert window.canvas.symmetry == Symmetry(
        horizontal=True, tile_horizontal=True, tile_vertical=True
    )
    modes["view-tile-v"].trigger()
    assert window.canvas.symmetry == Symmetry(horizontal=True, tile_vertical=True)
    assert checked() == ["view-tile-v"]
    window._actions["view-mirror-h"].setChecked(False)
    window.set_tile_mode(True, False)
    assert checked() == ["view-tile-h"]
    ctx = window.canvas.tool_context()
    assert ctx.symmetry == Symmetry(tile_horizontal=True)

    doc = window._document
    before = doc.layers[0].pixels.copy()
    pencil = PencilTool()
    pencil.on_press(ctx, doc.size.w + 1, 2)
    pencil.on_release(ctx, doc.size.w + 1, 2)
    changed = np.argwhere(doc.layers[0].pixels != before)
    assert sorted(map(tuple, changed)) == [(2, 1)]

    modes["view-tile-none"].trigger()
    assert window.canvas.symmetry == NO_SYMMETRY
    assert checked() == ["view-tile-none"]


# Control: `_tiling_settings_command` passing the stroke limit for every tool
# (no `limit=`), red for the Fill and the four mask tools.
@pytest.mark.parametrize(
    "tool, line",
    [
        ("pencil", "copies a dab at this brush size, limit 256."),
        ("fill", "copies a fill, limit 3000."),
        ("shapes", "This tool repeats with no copy limit."),
        ("line", "This tool repeats with no copy limit."),
        ("text", "This tool repeats with no copy limit."),
        ("gradient", "This tool repeats with no copy limit."),
        ("move", "Pick a painting tool to see how many copies a dab makes."),
    ],
)
def test_the_tiling_dialogs_copies_line_follows_the_active_tool(
    window, sample_png, monkeypatch, tool, line
):
    """A stroke counts its dabs at its brush, the Fill its click against its
    own limit, the mask tools have none, and Move paints nothing."""
    from daubed.ui.tiling_dialog import TilingDialog

    window.load_path(sample_png)
    window._actions["view-tile-h"].trigger()
    window.select_tool(tool)
    seen = []

    def exec_(dialog):
        seen.append(dialog.copies_text())
        return QDialog.Rejected

    monkeypatch.setattr(TilingDialog, "exec_", exec_)
    window._actions["view-tile-settings"].trigger()
    assert len(seen) == 1 and line in seen[0], seen


def test_the_tiling_dialog_counts_a_stroke_at_its_brush_size(window, sample_png, monkeypatch):
    """The window hands the dialog the brush's own reach, not zero."""
    from daubed.ui.tiling_dialog import TilingDialog

    window.load_path(sample_png)
    window._actions["view-tile-both"].trigger()
    window.select_tool("brush")
    tool = window.canvas.tool
    tool.set_option("size", 9)
    expected = window.canvas.symmetry.copy_bound(window.document.size, tool.reach())
    assert expected != window.canvas.symmetry.copy_bound(window.document.size, 0)
    seen = []

    def exec_(dialog):
        seen.append(dialog.copies_text())
        return QDialog.Rejected

    monkeypatch.setattr(TilingDialog, "exec_", exec_)
    window._actions["view-tile-settings"].trigger()
    assert len(seen) == 1 and f"Up to {expected} copies a dab" in seen[0], seen


def test_tiling_settings_applies_on_ok_and_not_on_cancel(window, sample_png, monkeypatch):
    """Unbound, through `_add_action`; OK replaces the intervals and shift on
    the canvas's symmetry and leaves the tiling mode, Cancel leaves it all. The
    dialog's copies line counts at the active brush."""
    from daubed.core.geometry import Symmetry
    from daubed.ui.tiling_dialog import TilingDialog

    window.load_path(sample_png)
    assert command_registry.default_for("view-tile-settings") == ("", "")
    action = window._actions["view-tile-settings"]
    assert not action.isCheckable()
    window._actions["view-tile-h"].trigger()
    seen = []

    def answer(verdict):
        def exec_(dialog):
            seen.append(dialog._reach)
            dialog._across.setValue(16)
            dialog._shift.setValue(4)
            return verdict

        return exec_

    monkeypatch.setattr(TilingDialog, "exec_", answer(QDialog.Rejected))
    action.trigger()
    assert window.canvas.symmetry == Symmetry(tile_horizontal=True)

    monkeypatch.setattr(TilingDialog, "exec_", answer(QDialog.Accepted))
    action.trigger()
    assert window.canvas.symmetry == Symmetry(
        tile_horizontal=True, interval_horizontal=16, shift=4
    )
    assert window.canvas.tool_context().symmetry == window.canvas.symmetry
    reach = window.canvas.tool.option("size") // 2
    assert seen == [reach, reach]


# Control: dropping the `tiling_lattice` write from `_tiling_settings_command`
# leaves the store empty after OK: red.
def test_tiling_settings_ok_stores_the_lattice_and_cancel_does_not(
    persistent_window, settings, sample_png, monkeypatch
):
    from daubed.ui.settings import KEY_TILING_LATTICE, TilingLattice
    from daubed.ui.tiling_dialog import TilingDialog

    window = persistent_window
    window.load_path(sample_png)
    action = window._actions["view-tile-settings"]

    def answer(verdict):
        def exec_(dialog):
            dialog._across.setValue(16)
            dialog._shift.setValue(4)
            dialog._count_across.setValue(3)
            return verdict

        return exec_

    monkeypatch.setattr(TilingDialog, "exec_", answer(QDialog.Rejected))
    action.trigger()
    assert settings.backend.contains(KEY_TILING_LATTICE) is False

    monkeypatch.setattr(TilingDialog, "exec_", answer(QDialog.Accepted))
    action.trigger()
    assert settings.tiling_lattice == TilingLattice(16, None, 4, 3)
    assert window.canvas.tool_context().symmetry.count_horizontal == 3


# Control: restoring only `axes` at the switch site (`_rebind_canvas_to`)
# brings A back at the origin: red.
def test_each_open_image_keeps_its_own_lattice_anchor_and_the_store_has_none(
    persistent_window, settings, sample_png, tmp_path, monkeypatch
):
    """OK puts the anchor on the active image only: B opens at the origin,
    back on A its anchor returns to the tool context a press reads, and the
    stored lattice, a habit carried between files, never holds one."""
    from daubed.core.geometry import ORIGIN, LatticeAnchor
    from daubed.ui.settings import KEY_TILING_LATTICE
    from daubed.ui.tiling_dialog import TilingDialog

    window = persistent_window
    window.load_path(sample_png)

    def exec_(dialog):
        dialog._across.setValue(4)
        dialog._anchor_x.setValue(3)
        dialog._anchor_y.setValue(2)
        return QDialog.Accepted

    monkeypatch.setattr(TilingDialog, "exec_", exec_)
    window._actions["view-tile-settings"].trigger()
    placed = LatticeAnchor(3, 2, Size(8, 6))
    assert window._docset.active.lattice_anchor == placed
    assert window.canvas.tool_context().symmetry.anchor == placed
    stored = json.loads(settings.backend.value(KEY_TILING_LATTICE))
    assert stored == {"across": 4}

    window.load_path(_second_png(tmp_path))
    assert window._docset.active.lattice_anchor is ORIGIN
    assert window.canvas.tool_context().symmetry.anchor == ORIGIN
    assert window.canvas.symmetry.interval_horizontal == 4, "the intervals stay global"
    window.activate_document(0)
    assert window.canvas.tool_context().symmetry.anchor == placed
    window.activate_document(1)
    assert window.canvas.tool_context().symmetry.anchor == ORIGIN


# Control: removing the `_apply_tiling_lattice()` call from the startup block
# starts the window at the image size: red.
def test_a_stored_tiling_lattice_is_restored_at_startup_with_tiling_at_none(
    qapp, settings, sample_png, tmp_path
):
    from daubed.ui.settings import KEY_TILING_LATTICE

    settings.backend.setValue(
        KEY_TILING_LATTICE, json.dumps({"across": 16, "shift": 8, "count_down": 2})
    )
    rebuilt = MainWindow(settings=settings)
    try:
        symmetry = rebuilt.canvas.symmetry
        assert symmetry.interval_horizontal == 16
        assert symmetry.interval_vertical is None
        assert symmetry.shift == 8
        assert (symmetry.count_horizontal, symmetry.count_vertical) == (None, 2)
        assert symmetry.tile_horizontal is False
        assert symmetry.tile_vertical is False
        assert not rebuilt._actions["view-tile-h"].isChecked()
        assert not rebuilt._actions["view-tile-v"].isChecked()
        assert rebuilt._actions["view-tile-none"].isChecked()

        # A document switch replaces only the mirror axes, so the lattice stays.
        def lattice():
            s = rebuilt.canvas.symmetry
            return s.interval_horizontal, s.interval_vertical, s.shift, s.count_vertical

        rebuilt.load_path(sample_png)
        rebuilt.load_path(_second_png(tmp_path))
        assert lattice() == (16, None, 8, 2)
        rebuilt.activate_document(0)
        assert lattice() == (16, None, 8, 2)
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


SENTINEL = "sentinel message"
WONT_WRAP_ACROSS = "Left and right edges won't wrap"


def _with_lattice(window, **lattice) -> None:
    window.canvas.set_symmetry(replace(window.canvas.symmetry, **lattice))


def _sentinel(window) -> None:
    window._show_status_message(SENTINEL)


# Control: `set_tile_mode` dropping its `_note_edge_wrap()` call leaves the
# sentinel showing: red (re-run 2026-12-01).
@pytest.mark.parametrize("across", [70, 16])
def test_a_tile_mode_says_when_the_edges_stop_wrapping(window, across):
    window.new_file(Size(64, 64))
    _with_lattice(window, interval_horizontal=across)
    _sentinel(window)
    window._actions["view-tile-h"].trigger()
    if across == 70:
        assert window.status_message.startswith(WONT_WRAP_ACROSS)
        assert window.status_message.endswith(
            "Change it in View > Tiling > Tiling Settings."
        )
    else:
        assert window.status_message == SENTINEL


def test_a_shift_that_misaligns_the_rows_is_named_when_tile_v_goes_on(window):
    window.new_file(Size(64, 64))
    _with_lattice(window, interval_horizontal=16, interval_vertical=16, shift=5)
    window._actions["view-tile-h"].trigger()
    _sentinel(window)
    window._actions["view-tile-both"].trigger()
    assert window.status_message.startswith("Top and bottom edges won't wrap")
    assert "5 px shift" in window.status_message


# Control: making `_note_edge_wrap` speak whenever an axis is unwrapped,
# ignoring the remembered pair, replaces the sentinel: red.
def test_the_edge_note_speaks_on_the_change_not_on_every_edit(window):
    window.new_file(Size(64, 64))
    _with_lattice(window, interval_horizontal=70)
    window._actions["view-tile-h"].trigger()
    assert window.status_message.startswith(WONT_WRAP_ACROSS)
    _sentinel(window)
    window._actions["image-flip-h"].trigger()
    window.undo()
    window._actions["view-tile-both"].trigger()
    assert window.status_message == SENTINEL


def test_the_edge_note_speaks_on_switching_to_an_image_the_interval_misses(window):
    window.new_file(Size(64, 64))
    window.new_file(Size(48, 48))
    window.activate_document(0)
    _with_lattice(window, interval_horizontal=32)
    window._actions["view-tile-h"].trigger()
    for index, speaks in ((1, True), (0, False), (1, True)):
        _sentinel(window)
        window.activate_document(index)
        assert window.status_message.startswith(WONT_WRAP_ACROSS) is speaks, index


def test_the_edge_note_follows_a_resize_and_its_undo_and_redo(window, monkeypatch):
    from daubed.core.geom_ops import Anchor
    from daubed.ui.geometry_dialog import GeometryDialog

    window.new_file(Size(64, 64))
    _with_lattice(window, interval_horizontal=32)
    window._actions["view-tile-h"].trigger()
    monkeypatch.setattr(GeometryDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(GeometryDialog, "result_size", lambda self: Size(48, 48))
    monkeypatch.setattr(GeometryDialog, "anchor_value", lambda self: Anchor.CENTER)
    _sentinel(window)
    window._resize_image_command()
    assert window.status_message.startswith(WONT_WRAP_ACROSS)
    _sentinel(window)
    window.undo()
    assert window.status_message == SENTINEL
    window.redo()
    assert window.status_message.startswith(WONT_WRAP_ACROSS)


def test_tiling_settings_ok_says_when_the_new_interval_misses(window, monkeypatch):
    from daubed.ui.tiling_dialog import TilingDialog

    window.new_file(Size(64, 64))
    window._actions["view-tile-h"].trigger()

    def answer(verdict):
        def exec_(dialog):
            dialog._across.setValue(70)
            return verdict

        return exec_

    _sentinel(window)
    monkeypatch.setattr(TilingDialog, "exec_", answer(QDialog.Rejected))
    window._actions["view-tile-settings"].trigger()
    assert window.status_message == SENTINEL
    monkeypatch.setattr(TilingDialog, "exec_", answer(QDialog.Accepted))
    window._actions["view-tile-settings"].trigger()
    assert window.status_message.startswith(WONT_WRAP_ACROSS)


def test_a_new_image_with_tiling_on_puts_the_edge_note_over_its_own(window):
    """New announces itself before adopting, so the note is what stays."""
    _with_lattice(window, interval_horizontal=70)
    window._actions["view-tile-h"].trigger()
    window.new_file(Size(64, 64))
    assert window.status_message.startswith(WONT_WRAP_ACROSS)
    # Closing the last image resets the remembered pair, so the next one speaks.
    window.close_file()
    window.new_file(Size(64, 64))
    assert window.status_message.startswith(WONT_WRAP_ACROSS)


def test_a_stored_interval_says_nothing_while_tiling_is_at_none(qapp, settings):
    from daubed.ui.settings import KEY_TILING_LATTICE

    settings.backend.setValue(KEY_TILING_LATTICE, json.dumps({"across": 70}))
    rebuilt = MainWindow(settings=settings)
    try:
        rebuilt.new_file(Size(64, 64))
        assert "won't wrap" not in rebuilt.status_message
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


def test_the_tool_context_carries_the_ring_axes_the_canvas_draws(window):
    """The eyedropper picks off the ring only when told it is there, and the
    ring is the canvas's: the tiling mode's axes while copies show, so the
    context follows the mode and the show switch both ways."""
    window.new_file(Size(8, 6))
    assert window.canvas.tool_context().ring_axes == (False, False)
    window._actions["view-tile-h"].trigger()
    assert window.canvas.tool_context().ring_axes == (True, False)
    window._actions["view-tile-both"].trigger()
    assert window.canvas.tool_context().ring_axes == (True, True)
    window._actions["view-tiling"].setChecked(False)
    assert window.canvas.tool_context().ring_axes == (False, False)
    window._actions["view-tiling"].setChecked(True)
    assert window.canvas.tool_context().ring_axes == (True, True)


def test_the_grid_toggle_agrees_between_the_toolbar_and_the_menu(window):
    """The concrete failure the shared object prevents."""
    action = window._actions["view-grid"]
    assert action is window._grid_action
    action.setChecked(False)
    assert window.canvas.grid_enabled is False


def test_the_toolbar_has_an_object_name(window):
    """`saveState` skips any toolbar without one, warning to stderr where
    nobody reads it, and the layout then silently fails to persist."""
    assert window.toolbar.objectName() == TOOLBAR_OBJECT_NAME


def test_there_are_three_toolbars_holding_different_kinds_of_thing(window):
    """Commands on the first row, the active tool's own settings on the
    second, the open-document thumbnails on the third.

    The second row was deliberately absent until there were tool options to
    put in it, since a row holding one button costs chrome height to say
    nothing; the third followed the same rule once there were documents to
    show a strip of. Each is its own density band and the harness finds each
    by object name, not by position.
    """
    bars = {bar.objectName() for bar in window.findChildren(QToolBar)}
    assert bars == {
        TOOLBAR_OBJECT_NAME,
        OPTIONS_STRIP_OBJECT_NAME,
        DOCUMENT_STRIP_OBJECT_NAME,
    }


def test_the_label_mode_falls_back_to_text_without_an_icon_set(qapp, settings):
    """Icon-beside-text against null icons is a row of buttons with a gap
    where art should be, so `"auto"` has to notice and stay text-only.

    **Installs the base stub deliberately** rather than relying on it being
    the default, which it no longer is. That makes this a test of the
    fallback path instead of a test that happened to exercise it, and it is
    the only way to reach that path at all now a set ships.
    """
    from daubed.ui import icons

    previous = icons.set_provider(icons.IconProvider())
    try:
        assert icons.provider().has_icons() is False
        rebuilt = MainWindow(settings=settings)
        try:
            assert rebuilt.toolbar.toolButtonStyle() == Qt.ToolButtonTextOnly
        finally:
            rebuilt.close()
            rebuilt.deleteLater()
    finally:
        icons.set_provider(previous)


def test_the_label_mode_resolves_to_icons_beside_text_with_a_set(window):
    """The other half of `"auto"`, and the half that only became reachable
    when artwork arrived."""
    from daubed.ui import icons

    assert icons.provider().has_icons() is True
    assert window.toolbar.toolButtonStyle() == Qt.ToolButtonTextBesideIcon


def test_the_label_mode_is_applied_and_persisted(persistent_window, settings):
    persistent_window.set_toolbar_label_mode("icons-only")
    assert persistent_window.toolbar.toolButtonStyle() == Qt.ToolButtonIconOnly
    assert settings.toolbar_label_mode == "icons-only"


def test_the_label_mode_is_read_back_at_construction(qapp, settings):
    settings.toolbar_label_mode = "text-beside-icon"
    rebuilt = MainWindow(settings=settings)
    try:
        assert rebuilt.toolbar.toolButtonStyle() == Qt.ToolButtonTextBesideIcon
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


# ----------------------------------------------------------------------
# Window theme
# ----------------------------------------------------------------------


def test_a_settingsnone_window_resolves_to_system(window, qapp):
    """`window` is built with `settings=None`: the honest state for a
    window nobody asked to persist, and what keeps the dozens of test
    windows in this suite from repainting the session QApplication's
    palette."""
    from daubed.ui import themes

    assert themes.active_name() == "system"


def test_the_window_theme_is_applied_and_persisted(persistent_window, settings, qapp):
    from daubed.ui import themes

    persistent_window.set_window_theme("dark")
    assert themes.active_name() == "dark"
    assert settings.window_theme == "dark"


def test_the_window_theme_is_read_back_at_construction(qapp, settings):
    from daubed.ui import themes

    settings.window_theme = "dark"
    rebuilt = MainWindow(settings=settings)
    try:
        assert themes.active_name() == "dark"
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


def test_set_window_theme_raises_on_an_unknown_name(window):
    with pytest.raises(ValueError):
        window.set_window_theme("sepia")


def test_a_stored_imported_theme_whose_file_has_gone_starts_on_system(qapp, settings):
    """A live call raises on an unknown name, so the stored one is resolved
    first, and it stays stored so the theme returns with its file."""
    from daubed.ui import themes

    settings.window_theme = "user:gone"
    rebuilt = MainWindow(settings=settings)
    try:
        assert themes.active_name() == "system"
        assert settings.window_theme == "user:gone"
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


def test_a_theme_differing_only_on_the_canvas_reaches_the_backdrop(window):
    """Equal palettes fire no `PaletteChange`, the only other route to the
    brush the canvas holds."""
    from dataclasses import replace

    from PyQt5.QtGui import QColor

    from daubed.ui import themes

    first = themes.Theme("user:a", "A", themes.DARK_CANVAS, themes.DARK.palette)
    backdrop = QColor("#112233")
    canvas = replace(themes.DARK_CANVAS, backdrop=backdrop)
    themes.set_user_themes([first, replace(first, name="user:b", canvas=canvas)])
    window.set_window_theme("user:a")
    window.set_window_theme("user:b")
    assert window.canvas.backgroundBrush().color().rgb() == backdrop.rgb()


def _icon_pixels(action, size=16):
    image = action.icon().pixmap(size, size).toImage()
    return bytes(image.bits().asstring(image.byteCount()))


def test_a_theme_switch_repaints_the_action_icons(persistent_window, qapp):
    """The icons take their ink from the palette, so a switch that left them
    alone would show Light-theme outlines on a Dark window. Asserted on
    *pixels*: the QIcon object is replaced either way, so identity says
    nothing about whether the artwork actually changed.
    """
    action = persistent_window._actions["file-new"]
    persistent_window.set_window_theme("light")
    light = _icon_pixels(action)
    persistent_window.set_window_theme("dark")
    assert _icon_pixels(action) != light


def test_a_theme_switch_repaints_the_layers_docks_icons_and_thumbnails(window):
    """The dock's six stack buttons and its thumbnails' backdrop both take their
    colours from the palette, and only the window's icon reload reaches them."""
    from PyQt5.QtGui import QPalette

    from daubed.ui import themes

    document = _indexed_document(1)
    document.layers[0].pixels[...] = 0  # transparent: the icon is all backdrop
    window._adopt_document(document, None)
    panel = window.layers_panel
    buttons = [
        panel.add_button, panel.duplicate_button, panel.delete_button,
        panel.raise_button, panel.lower_button, panel.merge_button,
    ]
    original = themes.active_name()
    try:
        seen = {}
        for name in ("light", "dark"):
            window.set_window_theme(name)
            base = panel.list.palette().color(QPalette.Base).rgb()
            assert _layer_icon_centre(window, 0) == base
            seen[name] = (base, [_icon_pixels(button) for button in buttons])
        assert seen["light"][0] != seen["dark"][0]
        for light, dark in zip(seen["light"][1], seen["dark"][1]):
            assert light != dark
    finally:
        window.set_window_theme(original)


def test_every_action_icons_entry_names_a_command_this_build_has(window):
    """A stale id in the table is otherwise invisible: the action simply
    never gets an icon, which reads as the set missing one."""
    for command_id in ACTION_ICONS:
        assert command_id in window._actions
        assert not window._actions[command_id].icon().isNull()


#: Every command that wears an icon, written out rather than read from
#: `ACTION_ICONS`: compared against that table it would only prove the table
#: equals itself, and a row dropped from it would pass.
ICONED_COMMANDS = {
    "file-new",
    "file-open",
    "file-save",
    "file-save-as",
    "file-save-all",
    "file-save-batch",
    "file-close",
    "edit-undo",
    "edit-redo",
    "edit-cut",
    "edit-copy",
    "edit-paste",
    "edit-copy-selection",
    "edit-paste-selection",
    "edit-erase-selection",
    "edit-select-all",
    "edit-deselect",
    "edit-feather-selection",
    "edit-commit",
    "edit-preferences",
    "view-zoom-in",
    "view-zoom-out",
    "view-zoom-fit",
    "view-zoom-actual",
    "view-grid",
    "view-tiling",
    "view-mirror-h",
    "view-mirror-v",
    "view-frames",
    "view-onion-skin",
    "frame-play",
    "view-light-preview",
    "view-palette-cycle",
    "image-crop",
    "image-trim",
    "image-resize",
    "image-canvas-size",
    "image-offset",
    "image-flip-h",
    "image-flip-v",
    "image-rotate-cw",
    "image-rotate-ccw",
    "image-rotate-180",
    "image-offsets",
    "image-animation-properties",
    "palette-to-rgba",
    "palette-to-indexed",
    "palette-load",
    "palette-save",
    "palette-recolour-many",
    "palette-sort-hue",
    "palette-sort-luminance",
    "palette-sort-saturation",
    "palette-sort-view",
    "layer-add",
    "layer-delete",
    "layer-duplicate",
    "layer-merge",
    "layer-merge-selected",
    "layer-raise",
    "layer-lower",
    "layer-visibility",
    "layer-lock",
    "layer-rename",
    "layer-flip-h",
    "layer-flip-v",
    "layer-rotate-cw",
    "layer-rotate-ccw",
    "layer-rotate-180",
    "layer-offset",
    "layer-import",
    "help-contents",
    "help-shortcuts",
    "adjustments-alpha_threshold",
    "adjustments-apply_colormap",
    "adjustments-apply_translation",
    "adjustments-auto_contrast",
    "adjustments-auto_level",
    "adjustments-auto_level_midtones",
    "adjustments-black_and_white",
    "adjustments-black_and_white_mix",
    "adjustments-brightness_contrast",
    "adjustments-color_balance",
    "adjustments-colorize",
    "adjustments-colour_key",
    "adjustments-colour_to_alpha",
    "adjustments-curves",
    "adjustments-gradient_map",
    "adjustments-hue_saturation",
    "adjustments-invert",
    "adjustments-levels",
    "adjustments-metallize",
    "adjustments-posterize",
    "adjustments-remove_background",
    "adjustments-sepia",
    "adjustments-set_alpha_max",
    "adjustments-threshold",
    "adjustments-tint",
    "adjustments-channel_mixer",
    "adjustments-exposure",
    "adjustments-luma_alpha",
    "adjustments-match_colours",
    "adjustments-shadows_highlights",
    "adjustments-shift_to_target",
    "adjustments-vibrance",
    "adjustments-white_balance",
    "effects-box_blur",
    "effects-motion_blur",
    "effects-radial_blur",
    "effects-surface_blur",
    "effects-zoom_blur",
    "effects-local_contrast",
    "effects-despeckle",
    "effects-simplify_regions",
    "effects-median",
    "effects-reduce_noise",
    "effects-dither",
    "effects-vignette",
    "effects-grid",
    "effects-checkerboard",
    "effects-stripes",
    "effects-maze",
    "effects-antialias",
    "effects-bleed_edges",
    "effects-blur",
    "effects-clouds",
    "effects-crystallize",
    "effects-dents",
    "effects-drop_shadow",
    "effects-edge_detection",
    "effects-emboss",
    "effects-bevel",
    "effects-extremes_gradient",
    "effects-feather",
    "effects-frosted_glass",
    "effects-glow",
    "effects-morphology",
    "effects-noise",
    "effects-normal_map",
    "effects-oil_paint",
    "effects-outline",
    "effects-pastel",
    "effects-perspective_3d",
    "effects-pixelate",
    "effects-polar_coordinates",
    "effects-quantize",
    "effects-relight",
    "effects-scatter",
    "effects-seamless",
    "effects-panel_shift",
    "effects-rgb_split",
    "effects-jitter",
    "effects-kaleidoscope",
    "effects-sharpen",
    "effects-sine_wave",
    "effects-skew",
    "effects-smart_fill",
    "effects-swirl",
    "effects-twist",
    "effects-vanishing_point",
    "effects-wobble",
    "effects-frame_gradient_map",
    "effects-frame_hue_shift",
    "effects-frame_jitter",
}


def test_exactly_the_decided_commands_wear_an_icon(window):
    """Both directions: a command that lost its icon and one that gained an
    unplanned one each read as the set being inconsistent."""
    iconed = {
        command_id
        for command_id, action in window._actions.items()
        if not action.icon().isNull()
    }
    assert iconed == ICONED_COMMANDS


@pytest.mark.parametrize(
    ("command_id", "icon_name"),
    [("frame-play", "frame-play"), ("view-onion-skin", "frame-onion")],
)
def test_a_view_toggle_wears_the_frame_rows_own_artwork(window, command_id, icon_name):
    """`ICONED_COMMANDS` pins only that an icon is present; this pins which
    drawing the menu row and its frame-row button share despite different ink."""
    from daubed.ui import icons

    action = window._actions[command_id]
    menu = next(w for w in action.associatedWidgets() if isinstance(w, QMenu))
    expected = icons.provider().menu_icon(
        icon_name, menu.palette().buttonText().color(), icons.menu_faces(menu, action)
    ).pixmap(16, 16).toImage()
    wanted = bytes(expected.bits().asstring(expected.byteCount()))
    assert _icon_pixels(action) == wanted


def test_the_save_back_and_record_toggles_keep_their_tick(window):
    """Under Fusion an icon replaces a checkable item's tick, leaving only a
    faint sunken frame, and these two are the items whose state matters most."""
    for command_id in ("palette-save-as-indexed", "macro-record"):
        action = window._actions[command_id]
        assert action.isCheckable()
        assert action.icon().isNull()


# ----------------------------------------------------------------------
# Palette sort mode
# ----------------------------------------------------------------------


def _rgba_document() -> Document:
    return Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((3, 4, 4), dtype=np.uint8))],
    )


def test_the_default_palette_order_menu_lists_all_seven_modes_ticked_on_index(window):
    menu = window._palette_order_menu
    everything = menu.actions()
    assert [a.isSeparator() for a in everything].index(True) == 4
    actions = [a for a in everything if not a.isSeparator()]
    assert [a.text() for a in actions] == [
        "&Index (File Order)",
        "&Hue",
        "&Luminance",
        "&Saturation",
        "H&ue, then Luminance",
        "Lu&minance, then Hue",
        "Sa&turation, then Hue",
    ]
    assert [a.isChecked() for a in actions] == [True] + [False] * 6


def test_the_default_palette_order_status_tips_spell_out_the_whole_chain(window):
    """Literal strings, not built from `chain_phrase`, or this is an echo.
    Index has an empty chain, so it is the one a naive join gets wrong."""
    tips = {
        a.text(): a.statusTip()
        for a in window._palette_order_menu.actions()
        if not a.isSeparator()
    }
    assert tips["&Index (File Order)"] == (
        "New images open with their palette view sorted by the file's own "
        "order (display only)."
    )
    assert tips["&Hue"] == (
        "New images open with their palette view sorted by hue, then "
        "saturation, then value (display only)."
    )
    assert tips["H&ue, then Luminance"] == (
        "New images open with their palette view sorted by hue, then "
        "luminance (display only)."
    )


def test_the_default_palette_order_menu_mnemonics_are_unique(window):
    keys = [
        a.text()[a.text().index("&") + 1].lower()
        for a in window._palette_order_menu.actions()
        if not a.isSeparator()
    ]
    assert len(keys) == 7
    assert len(set(keys)) == len(keys), keys


def test_choosing_a_default_palette_order_persists_ticks_and_applies(
    persistent_window, settings
):
    persistent_window._adopt_document(_indexed_document(), None)
    persistent_window.set_default_palette_sort_mode("hue")
    assert settings.default_palette_sort_mode == "hue"
    assert persistent_window.palette_panel.sort_mode == "hue"
    ticked = [
        a.text()
        for a in persistent_window._palette_order_menu.actions()
        if a.isChecked()
    ]
    assert ticked == ["&Hue"]


def test_a_stored_default_palette_order_is_applied_at_startup(qapp, settings):
    settings.default_palette_sort_mode = "luminance"
    rebuilt = MainWindow(settings=settings)
    try:
        assert rebuilt.palette_panel.sort_mode == "luminance"
        ticked = [
            a.text() for a in rebuilt._palette_order_menu.actions() if a.isChecked()
        ]
        assert ticked == ["&Luminance"]
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


def test_the_default_palette_order_menu_is_disabled_on_a_truecolour_document(window):
    window._adopt_document(_indexed_document(), None)
    assert window._palette_order_menu.isEnabled() is True
    window._adopt_document(_rgba_document(), None)
    assert window._palette_order_menu.isEnabled() is False


def test_the_stored_default_survives_an_indexed_truecolour_indexed_round_trip(
    persistent_window, settings
):
    persistent_window.set_default_palette_sort_mode("saturation")
    persistent_window._adopt_document(_rgba_document(), None)
    persistent_window._adopt_document(_indexed_document(), None)
    assert settings.default_palette_sort_mode == "saturation"
    assert persistent_window.palette_panel.sort_mode == "saturation"


def test_the_override_survives_an_edit_and_undo_but_not_a_new_document(window):
    """The reapply lives only in `_adopt_document`, never inside
    `PalettePanel.set_document`: the three same-document refresh call sites
    (post-edit, undo/redo) must not wipe a per-image override, but a new
    document is exactly what puts the stored default back."""
    document = _indexed_document()
    window._adopt_document(document, None)
    window.palette_panel.set_sort_mode("hue")

    commands.set_palette(document, document.palette.with_entry(1, (10, 20, 30, 255)))
    window._after_palette_change()
    assert window.palette_panel.sort_mode == "hue"

    window.undo()
    assert window.palette_panel.sort_mode == "hue"

    window._adopt_document(_indexed_document(), None)
    assert window.palette_panel.sort_mode == "index"


# ----------------------------------------------------------------------
# Status bar
# ----------------------------------------------------------------------


def test_the_dimensions_readout_fills_and_clears_with_the_document(
    window, sample_png
):
    assert window._size_label.text() == ""
    window.load_path(sample_png)
    assert window._size_label.text() == "8 x 6"
    window.close_file()
    assert window._size_label.text() == ""
    window.load_path(sample_png)
    assert window._size_label.text() == "8 x 6"


def test_the_units_are_stated(window):
    assert window._units_label.text() == "px"


def test_the_zoom_slider_and_the_ladder_agree_in_both_directions(
    window, sample_png
):
    """A mixed sequence, not one call each way. The defects in this repo live
    in multi-call sequences: a slider that echoes back into the canvas looks
    fine until a wheel-zoom and a drag happen in the same session."""
    window.load_path(sample_png)
    slider = window._zoom_slider

    slider.setValue(4)
    assert window.canvas.zoom_index == 4

    window.canvas.zoom_in()
    assert slider.value() == window.canvas.zoom_index == 5

    window.canvas.zoom_fit()
    assert slider.value() == window.canvas.zoom_index

    slider.setValue(20)
    assert window.canvas.zoom_index == 20
    assert window._zoom_label.text() == window._format_zoom(window.canvas.scale)


def test_the_zoom_slider_covers_the_whole_ladder(window):
    assert window._zoom_slider.minimum() == 0
    assert window._zoom_slider.maximum() == len(ZOOM_STEPS) - 1


def test_the_zoom_slider_is_inert_with_nothing_open(window):
    assert window._zoom_slider.isEnabled() is False


def test_the_fit_button_drives_the_same_action_as_the_menu(window):
    assert window._fit_button.defaultAction() is window._actions["view-zoom-fit"]


def _patch_zoom_to(monkeypatch, answer, accepted=True):
    """Answer Zoom To with `answer`, over the suite-wide `zoom_level_prompt`
    stand-in, recording each call's arguments with the items as a list."""
    calls = []

    def ask(parent, items, current):
        calls.append((list(items), current))
        return answer, accepted

    monkeypatch.setattr(prompts, "ask_zoom_level", ask)
    return calls


def test_zoom_to_lands_a_typed_step_and_the_readout_follows(
    window, sample_png, monkeypatch
):
    window.load_path(sample_png)
    window.canvas.zoom_actual()
    _patch_zoom_to(monkeypatch, "800%")
    window._actions["view-zoom-to"].trigger()
    assert window.canvas.scale == 8.0
    assert window._zoom_label.text() == "800%"
    assert window._zoom_slider.value() == ZOOM_STEPS.index(8.0)


def test_zoom_to_says_when_a_typed_level_snaps_to_a_step(
    window, sample_png, monkeypatch
):
    window.load_path(sample_png)
    _patch_zoom_to(monkeypatch, "333")
    window.zoom_to_dialog()
    assert window.canvas.scale == 3.5
    assert window.status_message == "Zoom 333% is not a step; showing 350%."


@pytest.mark.parametrize("accepted", [False, True])
def test_zoom_to_cancelled_or_refused_changes_nothing(
    window, sample_png, monkeypatch, accepted
):
    window.load_path(sample_png)
    window.canvas.zoom_actual()
    window.statusBar().clearMessage()
    _patch_zoom_to(monkeypatch, " -50 % ", accepted=accepted)
    window.zoom_to_dialog()
    assert window.canvas.zoom_index == ZOOM_STEPS.index(1.0)
    if accepted:
        assert window.status_message == "Not a zoom level: -50 %"
    else:
        assert window.status_message == ""


def test_zoom_to_offers_the_ladder_with_the_current_step_preselected(
    window, sample_png, monkeypatch
):
    window.load_path(sample_png)
    window.canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    calls = _patch_zoom_to(monkeypatch, "", accepted=False)
    window.zoom_to_dialog()
    assert calls == [
        (
            [MainWindow._format_zoom(scale) for scale in ZOOM_STEPS],
            ZOOM_STEPS.index(4.0),
        )
    ]


def test_zoom_to_keeps_a_typed_level_as_typed_in_the_real_dialog(
    window, sample_png, monkeypatch
):
    """The real widget, not the stand-in. An editable combo completes inline
    against its items, which turned a typed `80` into `800%` on Return; with
    the completer gone it stays 80 and snaps to 75% with the message."""
    from PyQt5.QtWidgets import QComboBox, QInputDialog

    window.load_path(sample_png)
    shown = []

    def ask(parent, items, current):
        dialog = prompts.zoom_level_dialog(parent, items, current)
        shown.append(dialog)
        dialog.show()
        combo = dialog.findChild(QComboBox)
        assert combo.isEditable()
        assert combo.currentText() == items[current]
        edit = combo.lineEdit()
        edit.selectAll()
        QTest.keyClicks(edit, "80")
        QTest.keyClick(edit, Qt.Key_Return)
        return dialog.textValue(), dialog.result() == QInputDialog.Accepted

    monkeypatch.setattr(prompts, "ask_zoom_level", ask)
    try:
        window.zoom_to_dialog()
        assert shown[0].textValue() == "80"
        assert window.canvas.scale == 0.75
        assert window.status_message == "Zoom 80% is not a step; showing 75%."
    finally:
        for dialog in shown:
            dialog.hide()
            dialog.deleteLater()


@pytest.mark.parametrize("index", range(len(ZOOM_STEPS)))
def test_zoom_to_lands_every_offered_step_on_itself_silently(
    window, sample_png, monkeypatch, index
):
    """The list's items are rounded text (1/32 reads "3.12%"), so a pick of
    any one must not be announced as a snap to itself."""
    window.load_path(sample_png)
    window.statusBar().clearMessage()
    _patch_zoom_to(monkeypatch, MainWindow._format_zoom(ZOOM_STEPS[index]))
    window.zoom_to_dialog()
    assert window.canvas.zoom_index == index
    assert "not a step" not in window.status_message


def test_zoom_to_is_disabled_and_the_readout_inert_with_nothing_open(
    window, monkeypatch
):
    calls = _patch_zoom_to(monkeypatch, "800")
    assert window._actions["view-zoom-to"].isEnabled() is False
    QTest.mouseClick(window._zoom_label, Qt.LeftButton)
    assert calls == []


def test_a_click_on_the_zoom_readout_opens_zoom_to_once(
    window, sample_png, monkeypatch
):
    window.load_path(sample_png)
    calls = _patch_zoom_to(monkeypatch, "200%")
    QTest.mouseClick(window._zoom_label, Qt.LeftButton)
    assert len(calls) == 1
    assert window.canvas.scale == 2.0
    QTest.mouseClick(window._zoom_label, Qt.RightButton)
    assert len(calls) == 1
    assert window._zoom_label.toolTip() == "Zoom level. Click to type one."
    assert window._zoom_label.cursor().shape() == Qt.PointingHandCursor


def test_an_unpatched_click_on_the_zoom_readout_reaches_the_suite_stand_in(
    window, sample_png, zoom_level_prompt
):
    """No test-local patch: the autouse stand-in answers, a cancel, so no
    real dialog runs offscreen and the zoom stays where it was."""
    window.load_path(sample_png)
    window.canvas.zoom_actual()
    QTest.mouseClick(window._zoom_label, Qt.LeftButton)
    assert len(zoom_level_prompt.asked) == 1
    assert window.canvas.zoom_index == ZOOM_STEPS.index(1.0)


def test_zoom_to_ships_unbound_with_its_status_tip(window):
    action = window._actions["view-zoom-to"]
    assert action.shortcut().isEmpty()
    assert action.statusTip() == "Type or pick an exact zoom level."
    assert action not in window.toolbar.actions()


def test_centre_image_is_document_gated_and_menu_only(window):
    action = window._actions["view-centre"]
    assert not action.isEnabled()
    assert action.shortcut().isEmpty()
    assert action not in window.toolbar.actions()
    window.new_file(Size(64, 48))
    assert action.isEnabled()
    window.close_file()
    assert not action.isEnabled()


@pytest.mark.parametrize("scale", [0.25, 8.0])
def test_centre_image_recentres_after_pan_without_changing_zoom_or_document(
    window, qapp, scale
):
    """Revert: wire Centre Image to a no-op, or to Fit to Window."""
    window.new_file(Size(64, 48))
    window.show()
    qapp.processEvents()
    canvas = window.canvas
    document = window.document
    compositor = canvas.compositor
    pixels = document.active_layer.pixels.copy()
    history = document.history.undo_items()
    canvas.set_zoom_index(ZOOM_STEPS.index(scale))
    bars = (canvas.horizontalScrollBar(), canvas.verticalScrollBar())
    for bar in bars:
        bar.setValue(bar.maximum())
    centre = QPointF(document.size.w / 2, document.size.h / 2)
    viewport_centre = canvas.viewport().rect().center()
    assert (canvas.mapFromScene(centre) - viewport_centre).manhattanLength() > 10

    window._actions["view-centre"].trigger()

    assert canvas.scale == scale
    assert canvas.zoom_index == ZOOM_STEPS.index(scale)
    actual = canvas.mapFromScene(centre)
    assert abs(actual.x() - viewport_centre.x()) <= 1
    assert abs(actual.y() - viewport_centre.y()) <= 1
    assert window.document is document and canvas.compositor is compositor
    assert document.history.undo_items() == history
    np.testing.assert_array_equal(document.active_layer.pixels, pixels)


# ----------------------------------------------------------------------
# Help
# ----------------------------------------------------------------------


def test_about_names_the_version_the_author_and_the_licence(window, monkeypatch):
    """The About box carries the three facts a user or a packager needs to
    identify the build: its version, who holds the copyright and in which
    year, and the licence it is distributed under."""
    seen = {}
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.about",
        lambda parent, title, text: seen.update(title=title, text=text),
    )
    window.show_about()
    assert VERSION in seen["text"]
    assert AUTHOR in seen["text"]
    assert f"Copyright (C) {COPYRIGHT_YEAR}" in seen["text"]
    assert "General Public License v3.0 or later" in seen["text"]


def test_diagnostics_reuses_one_dialog_instance(window):
    """Same reuse contract as `show_preferences`: a second open raises the
    existing window rather than stacking a duplicate on top of it."""
    window.show_diagnostics()
    first = window._diagnostics_dialog
    window.show_diagnostics()
    assert window._diagnostics_dialog is first


def test_diagnostics_action_is_in_the_help_menu(window):
    action = window._actions["help-diagnostics"]
    assert action.text() == "&Diagnostics..."


def test_the_help_menu_exposes_the_documentation_commands(window):
    # Index 9: the &Window menu went in between &Layers and &Adjustments,
    # then &Macros between Effe&cts and &Help, each shifting Help one right.
    help_menu = window.menuBar().actions()[9].menu()
    labels = [a.text() for a in help_menu.actions() if not a.isSeparator()]
    assert labels == [
        "&Help Contents...",
        "&Keyboard Shortcuts...",
        "&Find Command...",
        "&What's New...",
        "&Project Page",
        "View &Licence...",
        "&Diagnostics...",
        "&Session Log...",
        "Perf &Trace...",
        "&About daubED",
    ]


def test_project_page_opens_the_project_url_in_the_browser(window, monkeypatch):
    from PyQt5.QtCore import QUrl

    from daubed.ui import main_window as main_window_module

    opened = []
    monkeypatch.setattr(
        main_window_module.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened.append(url) or True),
    )
    action = window._actions["help-project-page"]
    assert action.isEnabled()
    action.trigger()
    assert opened == [QUrl(main_window_module.PROJECT_PAGE_URL)]


def test_project_page_says_so_when_no_browser_takes_the_url(window, monkeypatch):
    from daubed.ui import main_window as main_window_module

    monkeypatch.setattr(
        main_window_module.QDesktopServices, "openUrl", staticmethod(lambda url: False)
    )
    assert window.open_project_page() is False
    assert main_window_module.PROJECT_PAGE_URL in window.status_message


def test_a_rebind_reaches_an_open_shortcuts_window(window):
    """The only test proving the staleness hook in `set_keybind` exists:
    a rebind while the shortcuts window is open has to update it directly,
    since nothing else re-opens it for a second `refresh()`.

    Reverting the `getattr`-guarded `dialog.refresh(...)` call in
    `set_keybind` turns this red without touching the assertion: the New
    row keeps reading its old default key instead of picking up the rebind.
    """
    window.show_shortcuts()
    tree = window._shortcuts_dialog._tree

    def new_row_key():
        for i in range(tree.topLevelItemCount()):
            section_item = tree.topLevelItem(i)
            for j in range(section_item.childCount()):
                child = section_item.child(j)
                if child.text(0) == "New...":
                    return child.text(1)
        raise AssertionError("no row for the New command")

    assert new_row_key() == "Ctrl+N"

    window.set_keybind("file-new", 0, "Ctrl+J")

    assert new_row_key() == "Ctrl+J"


# ----------------------------------------------------------------------
# Open Recent
# ----------------------------------------------------------------------


def _recent_labels(win) -> list[str]:
    """The submenu's entries and placeholder, without the separator and the
    Clear item every rebuild appends (asserted on their own below)."""
    return [
        a.text()
        for a in win._recent_menu.actions()
        if not a.isSeparator() and a is not win._clear_recent_action
    ]


def _note_files(win, tmp_path, count: int) -> list:
    paths = []
    for index in range(count):
        path = tmp_path / f"r{index}.png"
        path.write_bytes(b"")
        win._settings.note_recent(path)
        paths.append(path)
    return paths


def test_clear_recent_files_is_the_last_item_and_survives_rebuilds(
    persistent_window, tmp_path
):
    """Parented to the window, so `QMenu.clear()` detaches it rather than
    deleting it; a menu-parented action would be gone after the first rebuild."""
    _note_files(persistent_window, tmp_path, 2)
    persistent_window._rebuild_recent_menu()
    persistent_window._rebuild_recent_menu()
    actions = persistent_window._recent_menu.actions()
    assert actions[-2].isSeparator()
    assert actions[-1] is persistent_window._clear_recent_action
    assert actions[-1].isEnabled()
    actions[-1].trigger()
    assert persistent_window._settings.has_stored_recent() is False
    assert _recent_labels(persistent_window) == ["No recent files"]
    assert persistent_window._clear_recent_action.isEnabled() is False
    assert persistent_window.status_message == "Recent files cleared."


def test_clear_recent_files_is_disabled_on_an_empty_store(persistent_window):
    persistent_window._rebuild_recent_menu()
    assert persistent_window._clear_recent_action.isEnabled() is False


def test_open_recent_shows_the_users_count(persistent_window, tmp_path):
    _note_files(persistent_window, tmp_path, 5)
    persistent_window.set_recent_limit(3)
    persistent_window._rebuild_recent_menu()
    assert _recent_labels(persistent_window) == ["r4.png", "r3.png", "r2.png"]


def test_at_limit_zero_the_menu_says_off_and_clear_stays_enabled(
    persistent_window, tmp_path
):
    """Entries hidden at 0 are still stored, so Clear must still reach them:
    its enabled state reads the store, not what the menu shows."""
    _note_files(persistent_window, tmp_path, 2)
    persistent_window.set_recent_limit(0)
    persistent_window._rebuild_recent_menu()
    assert _recent_labels(persistent_window) == ["Recent files are off"]
    off = persistent_window._recent_menu.actions()[0]
    assert off.isEnabled() is False
    assert off.statusTip() == "Turn them on in Preferences > General."
    assert persistent_window._clear_recent_action.isEnabled() is True


def test_open_recent_says_so_when_there_is_nothing_to_offer(window):
    """An empty submenu reads as a broken menu. A disabled line saying what
    would appear there reads as an empty one."""
    labels = _recent_labels(window)
    assert labels == ["No recent files"]
    assert window._recent_menu.actions()[0].isEnabled() is False


def test_open_recent_lists_opened_files_most_recent_first(
    persistent_window, sample_png, tmp_path
):
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    persistent_window.load_path(sample_png)
    persistent_window.load_path(second)
    labels = _recent_labels(persistent_window)
    assert labels == ["second.png", "sample.png"]


def test_open_recent_survives_a_restart(persistent_window, settings, sample_png):
    persistent_window.load_path(sample_png)
    rebuilt = MainWindow(settings=settings)
    try:
        labels = _recent_labels(rebuilt)
        assert labels == ["sample.png"]
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


def test_a_recent_entry_whose_file_vanished_is_not_offered(
    persistent_window, sample_png, tmp_path
):
    gone = tmp_path / "gone.png"
    gone.write_bytes(sample_png.read_bytes())
    persistent_window.load_path(gone)
    gone.unlink()
    persistent_window._rebuild_recent_menu()
    labels = _recent_labels(persistent_window)
    assert labels == ["No recent files"]


def test_a_recent_entry_opens_the_file(persistent_window, sample_png, tmp_path):
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    persistent_window.load_path(sample_png)
    persistent_window.load_path(second)
    persistent_window.close_file()
    persistent_window._recent_menu.actions()[1].trigger()
    assert persistent_window.windowTitle() == "sample.png - daubED"


def test_a_window_without_settings_remembers_nothing(window, sample_png):
    """`settings=None` means persist nothing, which is the honest default for
    a window nobody asked to persist."""
    window.load_path(sample_png)
    labels = _recent_labels(window)
    assert labels == ["No recent files"]


def test_the_grid_action_reflects_and_drives_the_canvas(window):
    assert window._grid_action.isChecked() is window.canvas.grid_enabled
    window._grid_action.setChecked(False)
    assert window.canvas.grid_enabled is False
    window._grid_action.setChecked(True)
    assert window.canvas.grid_enabled is True


def test_the_rulers_action_starts_off_and_drives_the_canvas(window):
    """Menu-only: no default key and no icon, so a later toolbar or binding
    is a decision rather than an accident."""
    action = window._actions["view-rulers"]
    assert action is window._rulers_action
    assert action.isCheckable() and not action.isChecked()
    assert window.canvas.rulers_enabled is False
    assert command_registry.default_for("view-rulers") == ("", "")
    assert action.icon().isNull()
    assert action not in window.toolbar.actions()
    action.setChecked(True)
    assert window.canvas.rulers_enabled is True
    action.setChecked(False)
    assert window.canvas.rulers_enabled is False


def test_the_wrap_tool_options_choice_is_persisted_and_restored(qapp, settings, prompt):
    """On by default; a window built over the same store opens with the
    stored choice, and `set_wrap_tool_options` (the path a settings import
    takes) ticks the menu and rebuilds the strip."""
    first = MainWindow(settings=settings)
    try:
        action = first._actions["view-wrap-tool-options"]
        assert action.isCheckable() and action.isChecked()
        assert first.options_strip.wrap is True
        assert command_registry.default_for("view-wrap-tool-options") == ("", "")
        action.setChecked(False)
        assert settings.wrap_tool_options is False
        assert first.options_strip.wrap is False
    finally:
        first.close()
        first.deleteLater()
    second = MainWindow(settings=settings)
    try:
        assert not second._actions["view-wrap-tool-options"].isChecked()
        assert second.options_strip.wrap is False
        second.set_wrap_tool_options(True)
        assert second._actions["view-wrap-tool-options"].isChecked()
        assert second.options_strip.wrap is True
        assert settings.wrap_tool_options is True
    finally:
        second.close()
        second.deleteLater()


def test_the_rulers_choice_is_persisted_and_restored(qapp, settings, prompt):
    """A layout choice, kept across launches unlike the pixel grid. A window
    built over the same store opens with it, and `set_show_rulers` (the path
    a settings import takes) ticks the menu too."""
    first = MainWindow(settings=settings)
    try:
        first._actions["view-rulers"].setChecked(True)
        assert settings.show_rulers is True
    finally:
        first.close()
        first.deleteLater()
    second = MainWindow(settings=settings)
    try:
        assert second._actions["view-rulers"].isChecked()
        assert second.canvas.rulers_enabled is True
        second.set_show_rulers(False)
        assert not second._actions["view-rulers"].isChecked()
        assert second.canvas.rulers_enabled is False
        assert settings.show_rulers is False
    finally:
        second.close()
        second.deleteLater()


def test_the_aspect_view_action_starts_off_and_drives_the_canvas(window):
    """Menu-only like Rulers: no default key, no icon, not on the toolbar."""
    from daubed.render.viewport import PIXEL_ASPECT_SQUARE, PIXEL_ASPECT_TALL

    action = window._actions["view-pixel-aspect"]
    assert action is window._aspect_action
    assert action.isCheckable() and not action.isChecked()
    assert window.canvas.pixel_aspect == PIXEL_ASPECT_SQUARE
    assert command_registry.default_for("view-pixel-aspect") == ("", "")
    assert action.icon().isNull()
    assert action not in window.toolbar.actions()
    assert action.statusTip()
    action.setChecked(True)
    assert window.canvas.pixel_aspect == PIXEL_ASPECT_TALL
    action.setChecked(False)
    assert window.canvas.pixel_aspect == PIXEL_ASPECT_SQUARE


def test_the_aspect_view_choice_is_persisted_and_restored(qapp, settings, prompt):
    """Window-wide and kept across launches, like the rulers; the setter (the
    path a settings import takes) ticks the menu too."""
    from daubed.render.viewport import PIXEL_ASPECT_SQUARE, PIXEL_ASPECT_TALL

    first = MainWindow(settings=settings)
    try:
        first._actions["view-pixel-aspect"].setChecked(True)
        assert settings.aspect_corrected_view is True
    finally:
        first.close()
        first.deleteLater()
    second = MainWindow(settings=settings)
    try:
        assert second._actions["view-pixel-aspect"].isChecked()
        assert second.canvas.pixel_aspect == PIXEL_ASPECT_TALL
        second.set_aspect_corrected_view(False)
        assert not second._actions["view-pixel-aspect"].isChecked()
        assert second.canvas.pixel_aspect == PIXEL_ASPECT_SQUARE
        assert settings.aspect_corrected_view is False
    finally:
        second.close()
        second.deleteLater()


def test_the_aspect_view_needs_no_settings_store(qapp, prompt):
    window = MainWindow(settings=None)
    try:
        assert window.aspect_corrected_view is False
        window.set_aspect_corrected_view(True)
        assert window._aspect_action.isChecked()
    finally:
        window.close()
        window.deleteLater()


def test_the_zoom_readout_says_when_pixels_are_drawn_tall(window):
    """The suffix is formatted from the fraction, and toggling relabels the
    readout without a zoom change."""
    window._adopt_document(_indexed_document(), None)
    window.canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    assert window._zoom_label.text() == "400%"
    window._actions["view-pixel-aspect"].setChecked(True)
    assert window._zoom_label.text() == "400% (1.2 tall)"
    window.canvas.set_zoom_index(ZOOM_STEPS.index(5.0))
    assert window._zoom_label.text() == "500% (1.2 tall)"
    window._actions["view-pixel-aspect"].setChecked(False)
    assert window._zoom_label.text() == "500%"
    assert MainWindow._format_zoom_readout(2.0, Fraction(3, 2)) == "200% (1.5 tall)"
    assert MainWindow._format_zoom_readout(4.0, Fraction(3, 5)) == "400% (1.67 wide)"
    assert MainWindow._format_zoom_readout(1.0, Fraction(6, 7)) == "100% (1.17 wide)"


def _pixel_aspect_rows(window):
    """View > Pixel Aspect's rows, `(text, checked)`, separator left out."""
    menu = _view_submenus(window)["Pi&xel Aspect"]
    return [(a.text(), a.isChecked()) for a in menu.actions() if not a.isSeparator()]


def _pixel_aspect_row(window, start):
    menu = _view_submenus(window)["Pi&xel Aspect"]
    return next(a for a in menu.actions() if a.text().startswith(start))


def test_picking_a_pixel_aspect_turns_the_view_on_and_off_keeps_it(window):
    window._adopt_document(_indexed_document(), None)
    window.canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    assert not window._aspect_action.isChecked()
    assert window.pixel_aspect_choice == Fraction(6, 5)
    assert _pixel_aspect_rows(window)[0] == ("&320x200 on 4:3   (1.2 tall)", True)

    _pixel_aspect_row(window, "&160x200").trigger()
    assert window._aspect_action.isChecked()
    assert window.canvas.pixel_aspect == Fraction(3, 5)
    assert window._zoom_label.text() == "400% (1.67 wide)"
    assert [checked for _text, checked in _pixel_aspect_rows(window)] == [
        False, False, True, False
    ]

    window._aspect_action.setChecked(False)
    assert window.canvas.pixel_aspect == 1
    assert window._zoom_label.text() == "400%"
    # Off keeps the shape ticked, and on again shows it.
    assert _pixel_aspect_row(window, "&160x200").isChecked()
    window._aspect_action.setChecked(True)
    assert window.canvas.pixel_aspect == Fraction(3, 5)


def test_the_pixel_aspect_items_are_never_greyed(window):
    """No image open: a view shape can be picked before there is anything to see."""
    menu = _view_submenus(window)["Pi&xel Aspect"]
    assert menu.menuAction().isEnabled()
    assert all(a.isEnabled() for a in menu.actions())


def test_the_pixel_aspect_choice_persists_as_a_diff(qapp, settings, prompt):
    from daubed.ui.settings import KEY_PIXEL_ASPECT

    first = MainWindow(settings=settings)
    try:
        _pixel_aspect_row(first, "&256x224").trigger()
        assert settings.pixel_aspect == "6/7"
    finally:
        first.close()
        first.deleteLater()
    second = MainWindow(settings=settings)
    try:
        assert second.pixel_aspect_choice == Fraction(6, 7)
        assert second._aspect_action.isChecked()
        assert second.canvas.pixel_aspect == Fraction(6, 7)
        assert _pixel_aspect_row(second, "&256x224").isChecked()
        _pixel_aspect_row(second, "&320x200").trigger()
        # The default is held by storing nothing.
        assert not settings.backend.contains(KEY_PIXEL_ASPECT)
    finally:
        second.close()
        second.deleteLater()


def test_a_stored_pixel_aspect_the_view_cannot_show_opens_as_the_default(
    qapp, settings, prompt
):
    from daubed.ui.settings import KEY_PIXEL_ASPECT

    for stored in ("9/2", "1", "junk"):
        settings.backend.setValue(KEY_PIXEL_ASPECT, stored)
        window = MainWindow(settings=settings)
        try:
            assert window.pixel_aspect_choice == Fraction(6, 5), stored
            assert _pixel_aspect_row(window, "&320x200").isChecked()
        finally:
            window.close()
            window.deleteLater()


def test_a_stored_custom_pixel_aspect_opens_ticked_and_named(qapp, settings, prompt):
    settings.pixel_aspect = "4/3"
    window = MainWindow(settings=settings)
    try:
        assert window.pixel_aspect_choice == Fraction(4, 3)
        assert _pixel_aspect_rows(window)[-1] == ("&Custom (1.33 tall)...", True)
        assert not any(checked for _text, checked in _pixel_aspect_rows(window)[:-1])
    finally:
        window.close()
        window.deleteLater()


def test_custom_pixel_aspect_ok_ticks_custom_and_names_the_shape(window, pixel_aspect_prompt):
    pixel_aspect_prompt.answer = Fraction(4, 3)
    _pixel_aspect_row(window, "&Custom").trigger()
    assert pixel_aspect_prompt.asked == [(Fraction(6, 5),)]
    assert window.pixel_aspect_choice == Fraction(4, 3)
    assert window._aspect_action.isChecked()
    assert window.canvas.pixel_aspect == Fraction(4, 3)
    assert _pixel_aspect_rows(window) == [
        ("&320x200 on 4:3   (1.2 tall)", False),
        ("&256x224 on 4:3   (1.17 wide)", False),
        ("&160x200 on 4:3   (1.67 wide)", False),
        ("&Custom (1.33 tall)...", True),
    ]


def test_cancelling_custom_pixel_aspect_leaves_the_ticks_as_they_were(
    window, pixel_aspect_prompt
):
    """Qt ticks a checkable row before `triggered` fires, so the ticks are put
    back from the choice after the dialog, whatever it answered."""
    pixel_aspect_prompt.answer = None
    _pixel_aspect_row(window, "&Custom").trigger()
    assert _pixel_aspect_rows(window) == [
        ("&320x200 on 4:3   (1.2 tall)", True),
        ("&256x224 on 4:3   (1.17 wide)", False),
        ("&160x200 on 4:3   (1.67 wide)", False),
        ("&Custom...", False),
    ]
    assert not window._aspect_action.isChecked()

    pixel_aspect_prompt.answer = Fraction(4, 3)
    _pixel_aspect_row(window, "&Custom").trigger()
    pixel_aspect_prompt.answer = None
    _pixel_aspect_row(window, "&Custom").trigger()
    assert _pixel_aspect_rows(window)[-1] == ("&Custom (1.33 tall)...", True)
    assert window.pixel_aspect_choice == Fraction(4, 3)


def test_setting_the_pixel_aspect_alone_leaves_the_view_off(window):
    """The path a settings import takes: the shape and on/off are two rows."""
    window.set_pixel_aspect_choice(Fraction(3, 5))
    assert not window._aspect_action.isChecked()
    assert window.canvas.pixel_aspect == 1
    assert _pixel_aspect_row(window, "&160x200").isChecked()
    with pytest.raises(ValueError, match="pixel aspect"):
        window.set_pixel_aspect_choice(Fraction(9, 2))


def test_a_documents_saved_scroll_survives_toggling_the_aspect_view_elsewhere(window):
    """Scroll values are device pixels of the aspect they were taken under:
    toggled while another image was showing, the saved image comes back with
    the same row under the viewport centre, not about a fifth higher."""
    from PyQt5.QtCore import QPoint

    def tall(h):
        entries = np.array([[0, 0, 0, 255]], dtype=np.uint8)
        return Document(
            size=Size(64, h),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=np.zeros((h, 64), dtype=np.uint8))],
            palette=Palette(entries=entries),
        )

    window.resize(*DEFAULT_WINDOW_SIZE)
    window.show()
    QApplication.processEvents()
    window._adopt_document(tall(1600), None)
    window._adopt_document(tall(1600), None, append=True)
    window.activate_document(0)
    canvas = window.canvas

    def centre_row():
        middle = QPoint(canvas.viewport().width() // 2, canvas.viewport().height() // 2)
        return canvas.mapToScene(middle).y()

    for aspect_on in (True, False):
        canvas.set_zoom_index(ZOOM_STEPS.index(8.0))
        canvas.centerOn(32.0, 800.0)
        before = centre_row()
        window.activate_document(1)
        window.set_aspect_corrected_view(aspect_on)
        window.activate_document(0)
        assert abs(centre_row() - before) < 1.0, (aspect_on, before, centre_row())


def test_a_documents_saved_scroll_survives_a_wide_pixel_aspect_set_elsewhere(window):
    """The horizontal scroll too: a wide pixel stretches across, so a shape
    picked while another image was showing must bring the saved image back
    with the same column under the viewport centre."""
    from PyQt5.QtCore import QPoint

    def wide(w):
        entries = np.array([[0, 0, 0, 255]], dtype=np.uint8)
        return Document(
            size=Size(w, 64),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=np.zeros((64, w), dtype=np.uint8))],
            palette=Palette(entries=entries),
        )

    window.resize(*DEFAULT_WINDOW_SIZE)
    window.show()
    QApplication.processEvents()
    window._adopt_document(wide(1600), None)
    window._adopt_document(wide(1600), None, append=True)
    window.activate_document(0)
    canvas = window.canvas

    def centre_column():
        middle = QPoint(canvas.viewport().width() // 2, canvas.viewport().height() // 2)
        return canvas.mapToScene(middle).x()

    for shape, on in ((Fraction(3, 5), True), (Fraction(6, 5), True), (Fraction(3, 5), False)):
        canvas.set_zoom_index(ZOOM_STEPS.index(8.0))
        canvas.centerOn(800.0, 32.0)
        before = centre_column()
        window.activate_document(1)
        window.set_pixel_aspect_choice(shape)
        window.set_aspect_corrected_view(on)
        window.activate_document(0)
        assert abs(centre_column() - before) < 1.0, (shape, on, before, centre_column())


@pytest.mark.parametrize("aspect", [Fraction(6, 5), Fraction(4, 15)], ids=["tall", "widest"])
def test_the_tall_readout_fits_its_widest_text_and_the_window_still_fits(qapp, aspect):
    """With the suffix on, the zoom readout widens to its widest text and no
    further, and the window's minimum still fits the size it opens at. Also
    for the widest suffix there is, a custom 4/15's `(3.75 wide)`."""
    from PyQt5.QtGui import QFontMetrics

    apply_theme(qapp)
    window = MainWindow()
    try:
        _laid_out(window)
        zoom = window._zoom_label
        square_width = zoom.minimumWidth()
        window.set_pixel_aspect_choice(aspect)
        window.set_aspect_corrected_view(True)
        _laid_out(window)
        widest = max(
            (MainWindow._format_zoom_readout(scale, aspect) for scale in ZOOM_STEPS),
            key=lambda text: QFontMetrics(zoom.font()).horizontalAdvance(text),
        )
        needed = QFontMetrics(zoom.font()).horizontalAdvance(widest)
        assert needed <= zoom.width() <= needed + 8, (widest, zoom.width())
        _assert_fits(window)
        window.set_aspect_corrected_view(False)
        assert zoom.minimumWidth() == square_width
    finally:
        window.close()
        window.deleteLater()


def test_the_show_tile_copies_action_drives_the_canvas_and_hiding_keeps_the_zoom(window):
    """Through the registered action, as the menu and a keybind reach it. It
    starts on with no ring until a mode is set; under mode Both, showing the
    copies rings the canvas and refits below the plain fit, hiding them keeps
    that zoom."""
    action = window._actions["view-tiling"]
    window.new_file(Size(64, 64))
    assert action.isChecked() and window.canvas.tiling_enabled
    assert window.canvas.ring_axes == (False, False)

    action.trigger()
    window._actions["view-tile-both"].trigger()
    window.canvas.zoom_fit()
    plain_index = window.canvas.zoom_index
    assert not action.isChecked() and window.canvas.ring_axes == (False, False)

    action.trigger()
    assert window.canvas.tiling_enabled is True
    assert window.canvas.ring_axes == (True, True)
    assert window.canvas.zoom_index < plain_index
    tiled_index = window.canvas.zoom_index

    action.trigger()
    assert window.canvas.tiling_enabled is False
    assert window.canvas.zoom_index == tiled_index


def test_the_tiling_ring_follows_a_switch_to_another_document(window):
    """The mode belongs to the view, so it stays on across the strip and
    rings whichever document is showing, at that document's own size."""
    from PyQt5.QtCore import QRectF

    from daubed.ui.canvas_widget import EXTENT_OUTLINE_MARGIN as margin

    def ring(x, y, w, h) -> QRectF:
        # The extent outline's margin rides on top: it is always drawn.
        return QRectF(x, y, w, h).adjusted(-margin, -margin, margin, margin)

    window.new_file(Size(8, 6))
    window.new_file(Size(20, 10))
    window._actions["view-tile-both"].trigger()
    item = window.canvas._item
    assert item.boundingRect() == ring(-20.0, -10.0, 60.0, 30.0)

    window.activate_document(0)

    assert window.document.size == Size(8, 6)
    assert window.canvas.ring_axes == (True, True)
    assert window._actions["view-tile-both"].isChecked()
    assert window.canvas._item.boundingRect() == ring(-8.0, -6.0, 24.0, 18.0)


# ----------------------------------------------------------------------
# Document groups: persistence only. No menu wiring here.
# ----------------------------------------------------------------------


def test_document_groups_is_live_even_with_no_settings(window):
    """`settings=None` means persist nothing, not "there is no model": a
    group can be built and used for the life of the window, matching the
    split every other preference on this window keeps."""
    group = window.document_groups.add("Imps", paths=["a.png"])
    assert group.name == "Imps"
    assert window.document_groups["Imps"] is group


def test_saving_with_no_settings_does_not_raise(window):
    window.document_groups.add("Imps")
    window._save_document_groups()


def test_document_groups_survive_a_restart(persistent_window, settings):
    persistent_window.document_groups.add("Imps", paths=["a.png", "b.png"])
    persistent_window._save_document_groups()

    rebuilt = MainWindow(settings=settings)
    try:
        assert rebuilt.document_groups.names() == ["Imps"]
        assert rebuilt.document_groups["Imps"].paths == [
            Path("a.png").resolve(),
            Path("b.png").resolve(),
        ]
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


def test_a_relaunch_lists_the_group_under_open_group_with_nothing_auto_opened(
    persistent_window, settings, sample_png, tmp_path
):
    """The data-model restart above (`document_groups.names()`) does not
    show whether the *menu* the user actually reads picks the group back up,
    or whether "the group survives" was silently taken to mean "the group's
    own files get reopened too" - a closed group must stay closed.

    The menu-listing half was verified red-then-green by temporarily
    dropping `_rebuild_open_group_menu`'s own listing logic. The
    nothing-auto-opened half was not: today's `__init__` genuinely has no
    code path that calls `open_group`, and trying one (to confirm the
    control) crashed the whole pytest process instead of failing the one
    assertion, an `offscreen`-platform construction-order hazard rather than
    a defect in the test. Kept as coverage should that code path ever be
    added, with the gap disclosed rather than papered over."""
    paths = []
    for n in range(2):
        path = tmp_path / f"member{n}.png"
        path.write_bytes(sample_png.read_bytes())
        paths.append(path)
    persistent_window.document_groups.add("Imps", paths=paths)
    persistent_window._save_document_groups()

    rebuilt = MainWindow(settings=settings)
    try:
        rebuilt._rebuild_open_group_menu()
        labels = [a.text() for a in rebuilt._open_group_menu.actions()]
        assert labels == ["Imps (2)"]
        assert len(rebuilt._docset) == 0
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


def test_a_window_without_settings_does_not_write_to_a_sibling_windows_store(
    persistent_window, settings
):
    """The same "nothing persisted" contract `test_a_window_without_settings_
    remembers_nothing` checks for recent files, for groups: a `settings=None`
    window must not somehow reach a store it was never given."""
    other = MainWindow()
    try:
        other.document_groups.add("Ghosts")
        other._save_document_groups()
        rebuilt = MainWindow(settings=settings)
        try:
            assert rebuilt.document_groups.names() == []
        finally:
            rebuilt.close()
            rebuilt.deleteLater()
    finally:
        other.close()
        other.deleteLater()


def test_collapsed_state_survives_a_restart(persistent_window, settings):
    persistent_window.document_groups.add("Imps", paths=["a.png"])
    persistent_window.document_groups.set_collapsed("Imps", True)
    persistent_window._save_document_groups()

    rebuilt = MainWindow(settings=settings)
    try:
        assert rebuilt.document_groups["Imps"].collapsed is True
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


# ----------------------------------------------------------------------
# Document groups: the &Window menu and management
# ----------------------------------------------------------------------


def test_window_group_new_is_disabled_with_no_document(window):
    assert window._actions["window-group-new"].isEnabled() is False


def test_window_group_new_is_disabled_for_an_untitled_document(window):
    """An untitled document has no path for a group to remember."""
    window.new_file()
    assert window._actions["window-group-new"].isEnabled() is False


def test_window_group_new_is_enabled_for_a_path_bearing_document(window, sample_png):
    window.load_path(sample_png)
    assert window._actions["window-group-new"].isEnabled() is True


def test_the_other_three_group_actions_are_disabled_until_the_document_is_grouped(
    window, sample_png
):
    window.load_path(sample_png)
    for key in (
        "window-group-remove-image",
        "window-group-rename",
        "window-group-delete",
    ):
        assert window._actions[key].isEnabled() is False, key
    window.document_groups.add("Imps", paths=[sample_png])
    window._update_document_actions()
    for key in (
        "window-group-remove-image",
        "window-group-rename",
        "window-group-delete",
    ):
        assert window._actions[key].isEnabled() is True, key


def test_switching_documents_updates_group_enablement(window, sample_png, tmp_path):
    """The enablement predicate has to be re-run on a document switch, not
    only after a group mutation: two open documents can be on opposite sides
    of "is this one grouped", and the active document decides which answer
    the menu currently shows."""
    other = tmp_path / "other.png"
    other.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.document_groups.add("Imps", paths=[sample_png])
    window._update_document_actions()
    window.load_path(other)
    assert window._actions["window-group-remove-image"].isEnabled() is False

    window.activate_document(0)
    assert window._actions["window-group-remove-image"].isEnabled() is True


def test_new_group_command_creates_a_group_with_the_active_document(
    window, sample_png, monkeypatch
):
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QInputDialog.getText", lambda *a, **k: ("Imps", True)
    )
    window.load_path(sample_png)
    window._new_group_command()
    assert window.document_groups["Imps"].paths == [sample_png.resolve()]


def test_a_cancelled_new_group_creates_nothing(window, sample_png, monkeypatch):
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QInputDialog.getText", lambda *a, **k: ("Imps", False)
    )
    window.load_path(sample_png)
    window._new_group_command()
    assert window.document_groups.names() == []


def test_new_group_refuses_a_duplicate_name(window, sample_png, monkeypatch):
    warned = []
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QInputDialog.getText", lambda *a, **k: ("Imps", True)
    )
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.warning",
        lambda *a, **k: warned.append(1),
    )
    window.load_path(sample_png)
    window.document_groups.add("Imps")
    window._new_group_command()
    assert warned == [1]
    assert window.document_groups["Imps"].paths == []


def test_new_group_persists_immediately(persistent_window, settings, sample_png, monkeypatch):
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QInputDialog.getText", lambda *a, **k: ("Imps", True)
    )
    persistent_window.load_path(sample_png)
    persistent_window._new_group_command()

    rebuilt = MainWindow(settings=settings)
    try:
        assert rebuilt.document_groups.names() == ["Imps"]
    finally:
        rebuilt.close()
        rebuilt.deleteLater()


def test_add_to_group_command_moves_the_path_out_of_its_previous_group(
    window, sample_png
):
    window.load_path(sample_png)
    window.document_groups.add("Imps", paths=[sample_png])
    window.document_groups.add("Zombies")
    window._add_to_group_command("Zombies")
    assert window.document_groups["Imps"].paths == []
    assert window.document_groups["Zombies"].paths == [sample_png.resolve()]


def test_remove_from_group_command_takes_the_active_document_out(window, sample_png):
    window.load_path(sample_png)
    window.document_groups.add("Imps", paths=[sample_png])
    window._remove_from_group_command()
    assert window.document_groups["Imps"].paths == []
    # The document itself stays open: removing from a group is not closing.
    assert window.document is not None


def test_remove_from_group_with_nothing_grouped_is_a_no_op(window, sample_png):
    window.load_path(sample_png)
    window._remove_from_group_command()  # must not raise


def test_rename_group_command_renames_the_active_documents_group(
    window, sample_png, monkeypatch
):
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QInputDialog.getText", lambda *a, **k: ("Demons", True)
    )
    window.load_path(sample_png)
    window.document_groups.add("Imps", paths=[sample_png])
    window._rename_group_command()
    assert window.document_groups.names() == ["Demons"]


def test_rename_group_refuses_a_clash(window, sample_png, monkeypatch):
    warned = []
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QInputDialog.getText", lambda *a, **k: ("Zombies", True)
    )
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.warning",
        lambda *a, **k: warned.append(1),
    )
    window.load_path(sample_png)
    window.document_groups.add("Imps", paths=[sample_png])
    window.document_groups.add("Zombies")
    window._rename_group_command()
    assert warned == [1]
    assert window.document_groups.names() == ["Imps", "Zombies"]


def test_delete_group_command_removes_the_grouping_not_the_file(window, sample_png):
    window.load_path(sample_png)
    window.document_groups.add("Imps", paths=[sample_png])
    window._delete_group_command()
    assert window.document_groups.names() == []
    assert window.document is not None
    assert sample_png.exists()


def test_add_group_menu_lists_every_group_and_disables_the_current_one(
    window, sample_png
):
    window.load_path(sample_png)
    window.document_groups.add("Imps", paths=[sample_png])
    window.document_groups.add("Zombies")
    window._rebuild_add_group_menu()
    labels = [a.text() for a in window._add_group_menu.actions() if not a.isSeparator()]
    assert labels == ["Imps", "Zombies", "New Group..."]
    by_label = {a.text(): a for a in window._add_group_menu.actions()}
    assert by_label["Imps"].isEnabled() is False
    assert by_label["Zombies"].isEnabled() is True
    assert by_label["New Group..."].isEnabled() is True


def test_add_group_menu_with_no_path_shows_the_placeholder(window):
    window._rebuild_add_group_menu()
    labels = [a.text() for a in window._add_group_menu.actions()]
    assert labels == ["No open image to add"]
    assert window._add_group_menu.actions()[0].isEnabled() is False


# ----------------------------------------------------------------------
# _reorder_group_contiguous
# ----------------------------------------------------------------------


def test_reorder_group_contiguous_pulls_open_members_together(
    window, sample_png, tmp_path
):
    """Three unrelated documents, with the first and third in one group: the
    reorder has to pull the third up beside the first without disturbing the
    still-ungrouped second."""
    a = sample_png
    b = tmp_path / "b.png"
    b.write_bytes(sample_png.read_bytes())
    c = tmp_path / "c.png"
    c.write_bytes(sample_png.read_bytes())

    window.load_path(a)
    window.load_path(b)
    window.load_path(c)
    window.document_groups.add("Imps", paths=[a, c])

    window._reorder_group_contiguous("Imps")

    paths = [entry.path for entry in window._docset]
    assert paths == [a.resolve(), c.resolve(), b.resolve()]


def test_reorder_group_contiguous_with_one_open_member_is_a_no_op(window, sample_png):
    window.load_path(sample_png)
    window.document_groups.add("Imps", paths=[sample_png])
    before = [entry.uid for entry in window._docset]
    window._reorder_group_contiguous("Imps")
    assert [entry.uid for entry in window._docset] == before


def test_reorder_group_contiguous_on_an_unknown_group_does_not_raise(window):
    window._reorder_group_contiguous("Missing")


# ----------------------------------------------------------------------
# Save As membership rewrite
# ----------------------------------------------------------------------


def test_save_as_on_a_grouped_document_keeps_it_in_the_group(
    window, sample_png, tmp_path, monkeypatch
):
    """**Positive control.** `_write_to` calls `groups.replace_path` when the
    old path was grouped; without it, membership silently drops the moment
    a grouped document is saved under a new name.

    Verified red-then-green: with the `replace_path`/`_save_document_groups`
    call removed from `_write_to`, this fails because the group still lists
    the *old* path, which resolves to a file that no longer exists there,
    and the new path is in no group at all.
    """
    target = tmp_path / "renamed.png"
    monkeypatch.setattr(
        main_window,
        "ask_save_image_path",
        lambda *a, **k: (str(target), "PNG image (*.png)"),
    )
    window.load_path(sample_png)
    window.document_groups.add("Imps", paths=[sample_png])

    assert window.save_file_as() is True

    group = window.document_groups.group_for_path(target)
    assert group is not None and group.name == "Imps"
    assert window.document_groups.group_for_path(sample_png) is None


def test_save_as_on_one_of_two_open_copies_leaves_the_group_alone(
    window, sample_png, tmp_path, monkeypatch
):
    """**Positive control.** With the same grouped file open twice, Save As
    on one copy must not move the group, or the copy still on the old path
    silently drops out of it.

    Verified red-then-green: with `still_open_elsewhere` dropped from
    `_write_to`'s condition, the group moves to the new path and the other
    copy's path is in no group.
    """
    target = tmp_path / "renamed.png"
    monkeypatch.setattr(
        main_window,
        "ask_save_image_path",
        lambda *a, **k: (str(target), "PNG image (*.png)"),
    )
    window.load_path(sample_png)
    other = window._docset.active
    window.load_path(sample_png)
    assert window._docset.active is not other
    window.document_groups.add("Imps", paths=[sample_png])

    assert window.save_file_as() is True

    group = window.document_groups.group_for_path(sample_png)
    assert group is not None and group.name == "Imps"
    assert other.path == sample_png
    assert window.document_groups.group_for_path(other.path) is group
    assert window.document_groups.group_for_path(target) is None


def test_save_as_on_an_ungrouped_document_creates_no_group(
    window, sample_png, tmp_path, monkeypatch
):
    target = tmp_path / "renamed.png"
    monkeypatch.setattr(
        main_window,
        "ask_save_image_path",
        lambda *a, **k: (str(target), "PNG image (*.png)"),
    )
    window.load_path(sample_png)
    assert window.save_file_as() is True
    assert window.document_groups.group_for_path(target) is None


def _record_save_dialog(monkeypatch, answer=""):
    """Patch Save As's dialog to record its initial filter and return `answer`."""
    initial = []

    def dialog(_parent, _caption, _start, _filters, *args, **kwargs):
        initial.append(args[0] if args else kwargs.get("initialFilter"))
        return (str(answer), initial[-1]) if answer else ("", "")

    monkeypatch.setattr(main_window, "ask_save_image_path", dialog)
    return initial


def test_save_as_opens_on_the_format_the_document_was_opened_in(
    window, sample_png, monkeypatch
):
    """**Positive control.** Verified red-then-green: with the initial filter
    argument dropped from `save_file_as`, the dialog is handed no filter."""
    initial = _record_save_dialog(monkeypatch)
    window.load_path(sample_png)

    assert window.save_file_as() is False
    assert initial == [formats.save_filter_for("x.png")]
    assert "*.png" in initial[0]


def test_save_as_opens_on_the_format_the_document_was_last_saved_in(
    window, sample_png, tmp_path, monkeypatch
):
    window.load_path(sample_png)
    doc = window._document
    # A target that loses nothing, so `_write_to` raises no loss prompt.
    ext = next(
        e
        for _label, exts in formats.WRITABLE_FORMATS[1:]
        for e in exts
        if e != ".png"
        and not formats.losses_for(doc, f"x{e}")
        and formats.refusal_for(doc, f"x{e}") is None
        and not formats.is_animated(f"x{e}")
    )
    target = tmp_path / f"renamed{ext}"
    initial = _record_save_dialog(monkeypatch, target)
    assert window.save_file_as() is True

    initial = _record_save_dialog(monkeypatch)
    assert window.save_file_as() is False
    assert initial == [formats.save_filter_for(target)]
    assert f"*{ext}" in initial[0]


@pytest.mark.parametrize("name", ["wall.tiff", "IMP.PNG", "a.jpeg", "imp.png"])
def test_the_save_dialog_keeps_the_documents_own_name(qapp, tmp_path, name):
    """**Positive control.** Selecting a filter rewrites the name's suffix to
    the filter's first extension (`wall.tiff` to `wall.tif`), measured in the
    real dialog. Verified red-then-green: without the `selectFile` after
    `selectNameFilter`, the three rewritten names fail here."""
    from PyQt5.QtWidgets import QLineEdit

    start = str(tmp_path / name)
    dialog = main_window.build_save_image_dialog(
        None, "Save image", start, main_window.SAVE_FILTER,
        formats.save_filter_for(start), keep_name=True,
    )
    try:
        assert dialog.selectedNameFilter() == formats.save_filter_for(start)
        assert dialog.findChild(QLineEdit, "fileNameEdit").text() == name
        assert dialog.supportedSchemes() == ["file"]
    finally:
        dialog.deleteLater()


def test_the_save_dialog_proposes_a_writable_name_for_a_read_only_format(
    qapp, tmp_path
):
    """Whether Qt rewrites `texture.dds` itself is Qt's business; what must
    hold is that accepting the proposal as offered saves to the native format."""
    from PyQt5.QtWidgets import QLineEdit

    start = str(tmp_path / "texture.dds")
    dialog = main_window.build_save_image_dialog(
        None, "Save image", start, main_window.SAVE_FILTER,
        formats.save_filter_for(start),
    )
    try:
        name = dialog.findChild(QLineEdit, "fileNameEdit").text()
        saved = formats.ensure_extension(name, dialog.selectedNameFilter())
        assert formats.is_native(saved)
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("accepted", [True, False])
def test_ask_save_image_path_returns_the_choice_or_nothing(
    qapp, tmp_path, monkeypatch, accepted
):
    from PyQt5.QtWidgets import QDialog, QFileDialog

    start = str(tmp_path / "wall.tiff")
    tiff = formats.save_filter_for(start)
    png = formats.save_filter_for("x.png")

    def exec_(dialog):
        dialog.selectNameFilter(png)
        dialog.selectFile("other.png")
        return QDialog.Accepted if accepted else QDialog.Rejected

    monkeypatch.setattr(QFileDialog, "exec_", exec_)
    result = main_window.ask_save_image_path(
        None, "Save image", start, main_window.SAVE_FILTER, tiff, keep_name=True
    )
    if accepted:
        # Qt names files with `/` on every OS; the caller wraps it in a Path.
        expected = QDir.fromNativeSeparators(str(tmp_path / "other.png"))
        assert result == (expected, png)
    else:
        assert result == ("", "")


@pytest.mark.parametrize("answer", [True, False])
def test_save_as_asks_before_replacing_a_file_its_added_extension_names(
    window, sample_png, tmp_path, monkeypatch, favourite_prompts, answer
):
    """A name typed without an extension gains the filter's after the dialog
    closed, so the dialog's own overwrite check never saw the real target."""
    sibling = tmp_path / "imp2.png"
    sibling.write_bytes(b"keep me")
    window.load_path(sample_png)
    _record_save_dialog(monkeypatch, tmp_path / "imp2")
    favourite_prompts.overwrite.answer = answer

    assert window.save_file_as() is answer
    assert favourite_prompts.overwrite.asked == [(sibling,)]
    assert (sibling.read_bytes() == b"keep me") is not answer


def test_save_as_keeps_the_name_only_for_a_documents_own_writable_path(
    window, sample_png, tmp_path, monkeypatch
):
    kept = []

    def dialog(*args, keep_name=False):
        kept.append(keep_name)
        return "", ""

    monkeypatch.setattr(main_window, "ask_save_image_path", dialog)
    window.load_path(sample_png)
    window.save_file_as()
    window.new_file(Size(16, 16))
    window.save_file_as()
    assert kept == [True, False]


def test_save_as_on_a_new_image_opens_on_the_native_format(window, monkeypatch):
    initial = _record_save_dialog(monkeypatch)
    window.new_file(Size(16, 16))

    assert window.save_file_as() is False
    assert initial == [formats.save_filter_string().split(";;")[0]]


def test_save_as_on_a_hinted_image_proposes_its_stem_and_the_png_filter(
    window, tmp_path, monkeypatch,
):
    """Without the PNG filter argument, the default is the native format."""
    monkeypatch.chdir(tmp_path)
    window.new_file(Size(16, 16))
    window._adopt_document(window._document, None, name_hint="TROOA1")
    observed = []

    def cancel(parent, caption, start, filters, initial_filter=None, *, keep_name=False):
        observed.append((start, initial_filter, keep_name))
        return "", ""

    monkeypatch.setattr(main_window, "ask_save_image_path", cancel)
    assert window.windowTitle() == "TROOA1 - daubED"
    assert not window.save_file_as()
    assert observed == [
        (str(tmp_path / "TROOA1.png"), formats.save_filter_for("example.png"), True),
    ]
    assert window._path is None


def test_brightmap_save_as_does_not_prefill_a_source_path_in_cwd(
    window, sample_png, monkeypatch,
):
    monkeypatch.chdir(sample_png.parent)
    window.load_path(sample_png)
    monkeypatch.setattr(main_window.BrightmapDialog, "exec_", lambda self: QDialog.Accepted)
    window.make_brightmap()
    observed = []

    def cancel(parent, caption, start, filters, initial_filter, *, keep_name=False):
        observed.append((start, initial_filter, keep_name))
        return "", ""

    monkeypatch.setattr(main_window, "ask_save_image_path", cancel)
    assert not window.save_file_as()
    assert observed == [(str(sample_png.parent), formats.save_filter_for(sample_png), False)]


# ----------------------------------------------------------------------
# Close Group and Open Group
# ----------------------------------------------------------------------


def _grouped_documents(window, tmp_path, sample_png, count: int, name: str = "Imps"):
    """Open `count` copies of `sample_png` and put them all in one group."""
    paths = []
    for n in range(count):
        path = tmp_path / f"member{n}.png"
        path.write_bytes(sample_png.read_bytes())
        window.load_path(path)
        paths.append(path)
    window.document_groups.add(name, paths=paths)
    return paths


def test_close_group_with_nothing_dirty_closes_with_no_prompt(
    window, sample_png, tmp_path, discard_many_prompt
):
    _grouped_documents(window, tmp_path, sample_png, 3)
    window.close_group("Imps")
    assert len(window._docset) == 0
    assert discard_many_prompt.calls == 0


def test_close_group_prompts_once_for_three_dirty_members(
    window, sample_png, tmp_path, discard_many_prompt
):
    """**Positive control.** Closing a group with three dirty members prompts
    exactly once, and the names list holds all three, not once per file.

    Verified red-then-green: routing the dirty check through
    `_may_discard_entry` per entry instead of `confirm_discard_many` once
    (the shape `close_document` uses, and the per-file behaviour the user
    explicitly rejected for this feature) makes `discard_many_prompt.calls`
    read `0` and `prompt.calls` (the single-file recorder) read `3` instead.
    """
    _grouped_documents(window, tmp_path, sample_png, 3)
    for index in range(3):
        window.activate_document(index)
        _dirty(window)

    window.close_group("Imps")

    assert discard_many_prompt.calls == 1
    assert len(discard_many_prompt.name_lists[0]) == 3
    assert len(window._docset) == 0


def test_cancel_on_the_group_prompt_leaves_everything_open_and_dirty(
    window, sample_png, tmp_path, discard_many_prompt
):
    discard_many_prompt.answer = main_window.prompts.Decision.CANCEL
    _grouped_documents(window, tmp_path, sample_png, 3)
    for index in range(3):
        window.activate_document(index)
        _dirty(window)

    window.close_group("Imps")

    assert len(window._docset) == 3
    for entry in window._docset:
        assert not entry.document.history.is_clean


def test_discard_on_the_group_prompt_closes_without_saving(
    window, sample_png, tmp_path, discard_many_prompt
):
    discard_many_prompt.answer = main_window.prompts.Decision.DISCARD
    _grouped_documents(window, tmp_path, sample_png, 2)
    for index in range(2):
        window.activate_document(index)
        _dirty(window)

    window.close_group("Imps")

    assert len(window._docset) == 0


def test_save_on_the_group_prompt_saves_every_dirty_member(
    window, sample_png, tmp_path, discard_many_prompt, save_all_prompt
):
    """`_dirty_pixels`, not `_dirty`: a selection change alone (`_dirty`)
    writes nowhere on disk, so only a real pixel edit can tell "this member
    was actually saved" apart from "this member was merely marked clean in
    memory"."""
    discard_many_prompt.answer = main_window.prompts.Decision.SAVE
    paths = _grouped_documents(window, tmp_path, sample_png, 3)
    before_pixels = [
        formats.load_any(path).layers[0].pixels.copy() for path in paths
    ]
    for index in range(3):
        window.activate_document(index)
        _dirty_pixels(window)

    window.close_group("Imps")

    # The group prompt already asked; Save All's own question must not follow.
    assert save_all_prompt.calls == 0
    assert len(window._docset) == 0
    for path, before in zip(paths, before_pixels):
        reopened = formats.load_any(path)
        assert not np.array_equal(reopened.layers[0].pixels, before), (
            f"{path.name} was not actually written to disk"
        )


def test_close_group_clears_the_collapsed_flag(window, sample_png, tmp_path):
    _grouped_documents(window, tmp_path, sample_png, 2)
    window.document_groups.set_collapsed("Imps", True)
    window.close_group("Imps")
    assert window.document_groups["Imps"].collapsed is False


def test_closing_an_already_closed_group_does_not_raise(window):
    window.document_groups.add("Imps")
    window.close_group("Imps")  # no members ever opened


def test_close_group_on_an_unknown_name_does_not_raise(window):
    window.close_group("Missing")


def test_close_group_leaves_a_non_member_document_open(
    window, sample_png, tmp_path
):
    outsider = tmp_path / "outsider.png"
    outsider.write_bytes(sample_png.read_bytes())
    window.load_path(outsider)
    _grouped_documents(window, tmp_path, sample_png, 2)

    window.close_group("Imps")

    assert len(window._docset) == 1
    assert window._docset[0].path == outsider.resolve()


def test_open_group_opens_every_closed_member_in_order(window, sample_png, tmp_path):
    paths = []
    for n in range(3):
        path = tmp_path / f"member{n}.png"
        path.write_bytes(sample_png.read_bytes())
        paths.append(path)
    window.document_groups.add("Imps", paths=paths)

    window.open_group("Imps")

    assert [entry.path for entry in window._docset] == [p.resolve() for p in paths]


def test_open_group_leaves_every_member_with_a_cached_thumbnail(
    window, sample_png, tmp_path
):
    """Settles a question the strip's own cache makes easy to get wrong.

    `_sync_cache` only ever renders the *active* entry, so it reads as though
    reopening a forty-file group would show thirty-nine empty cells until each
    was visited. It does not: `load_path` runs a fully synchronous chain
    ending in `refresh`, and each member is the active one while its own load
    finishes, so every member caches itself on the way past.

    The render is deferred, so each arriving member flushes the one before it
    and the last one waits for the debounce timer, fired here by hand.
    """
    paths = []
    for n in range(3):
        path = tmp_path / f"member{n}.png"
        path.write_bytes(sample_png.read_bytes())
        paths.append(path)
    window.document_groups.add("Imps", paths=paths)

    window.open_group("Imps")
    cache = window.document_strip._content._cache
    uids = {entry.uid for entry in window._docset}
    assert len(uids - set(cache)) <= 1
    window.document_strip.render_pending()

    assert uids <= set(cache)


def test_open_group_on_an_already_open_group_is_a_no_op(window, sample_png, tmp_path):
    _grouped_documents(window, tmp_path, sample_png, 2)
    before = [entry.uid for entry in window._docset]
    window.open_group("Imps")
    assert [entry.uid for entry in window._docset] == before


def test_open_group_partial_reopen_does_not_duplicate_open_members(
    window, sample_png, tmp_path
):
    """**Positive control.** A six-member group with two members closed:
    Open Group must give `len(docset) == 6`, never 10.

    Verified red-then-green: dropping the "already open" filter and calling
    `load_path` over every member path unconditionally gives 10, since
    `load_path` deliberately opens a fresh copy of an already-open file
    every time it is called.
    """
    paths = _grouped_documents(window, tmp_path, sample_png, 6)
    window.close_document(0)
    window.close_document(0)  # closes what is now index 0, the old index 1
    assert len(window._docset) == 4

    window.open_group("Imps")

    assert len(window._docset) == 6
    open_paths = sorted(str(entry.path) for entry in window._docset)
    assert open_paths == sorted(str(p.resolve()) for p in paths)


def test_open_group_over_a_missing_file_reports_it_and_keeps_the_group_intact(
    window, sample_png, tmp_path
):
    """**Positive control.** A missing member is reported, never pruned from
    the group's own path list.

    Verified red-then-green: pruning on read (`recent_files`'s own rule,
    wrong here) instead of reporting shortens `document_groups["Imps"].paths`
    to the survivors; this asserts the full original list, including the
    missing one, is still there after `open_group` returns.
    """
    good = tmp_path / "good.png"
    good.write_bytes(sample_png.read_bytes())
    missing = tmp_path / "missing.png"
    window.document_groups.add("Imps", paths=[good, missing])

    window.open_group("Imps")

    assert len(window._docset) == 1
    assert window._docset[0].path == good.resolve()
    assert window.document_groups["Imps"].paths == [good.resolve(), missing.resolve()]


def test_open_group_over_a_renamed_file_reports_one_status_message(
    window, sample_png, tmp_path
):
    """A member renamed behind the program's back looks, to `open_group`,
    exactly like a missing file: one aggregated status message naming the
    failure, and the group's own membership left untouched, rather than
    quietly dropping the entry."""
    good = tmp_path / "good.png"
    good.write_bytes(sample_png.read_bytes())
    to_rename = tmp_path / "to_rename.png"
    to_rename.write_bytes(sample_png.read_bytes())
    window.document_groups.add("Imps", paths=[good, to_rename])
    to_rename.rename(tmp_path / "renamed_elsewhere.png")

    window.open_group("Imps")

    assert len(window._docset) == 1
    assert window._docset[0].path == good.resolve()
    assert window.document_groups["Imps"].paths == [good.resolve(), to_rename.resolve()]
    assert "Opened 1 of 2" in window.status_message
    assert "to_rename.png" in window.status_message


def test_open_group_reorders_the_newly_opened_members_contiguous(
    window, sample_png, tmp_path
):
    outsider = tmp_path / "outsider.png"
    outsider.write_bytes(sample_png.read_bytes())
    window.load_path(outsider)

    paths = []
    for n in range(2):
        path = tmp_path / f"member{n}.png"
        path.write_bytes(sample_png.read_bytes())
        paths.append(path)
    window.document_groups.add("Imps", paths=paths)

    window.open_group("Imps")

    entry_paths = [entry.path for entry in window._docset]
    resolved = [p.resolve() for p in paths]
    assert resolved[0] in entry_paths and resolved[1] in entry_paths
    assert abs(entry_paths.index(resolved[0]) - entry_paths.index(resolved[1])) == 1


def test_open_group_menu_lists_a_group_with_at_least_one_unopened_member(
    window, sample_png, tmp_path
):
    _grouped_documents(window, tmp_path, sample_png, 3, name="Imps")
    window.close_document(0)
    window._rebuild_open_group_menu()
    labels = [a.text() for a in window._open_group_menu.actions()]
    assert labels == ["Imps (1)"]


def test_open_group_menu_omits_a_fully_open_group(window, sample_png, tmp_path):
    _grouped_documents(window, tmp_path, sample_png, 2, name="Imps")
    window._rebuild_open_group_menu()
    labels = [a.text() for a in window._open_group_menu.actions()]
    assert labels == ["No groups to open"]
    assert window._open_group_menu.actions()[0].isEnabled() is False


def test_close_group_command_uses_the_active_documents_group(
    window, sample_png, tmp_path
):
    _grouped_documents(window, tmp_path, sample_png, 2, name="Imps")
    window._close_group_command()
    assert len(window._docset) == 0


def test_close_group_command_with_nothing_grouped_is_a_no_op(window, sample_png):
    window.load_path(sample_png)
    window._close_group_command()  # must not raise
    assert window.document is not None


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


def test_load_path_opens_a_real_file(window, sample_png):
    assert window.load_path(sample_png) is True
    assert window.document is not None
    assert window.document.size == Size(8, 6)
    assert window.canvas.document is window.document
    assert window.windowTitle() == "sample.png - daubED"


def test_load_path_reports_failure_instead_of_raising(window, tmp_path, monkeypatch):
    """A malformed file can fail in the codec, in zlib or in numpy. Letting any
    of those propagate takes the window down over a bad file."""
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.critical", lambda *a, **k: None
    )
    bad = tmp_path / "not-a.png"
    bad.write_bytes(b"this is not a PNG at all")
    assert window.load_path(bad) is False
    assert window.document is None


def test_a_failed_load_leaves_the_open_document_alone(
    window, sample_png, tmp_path, monkeypatch
):
    """Losing the open image because a *different* file failed to open would
    be a data-loss bug once there is unsaved work to lose."""
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.critical", lambda *a, **k: None
    )
    window.load_path(sample_png)
    good = window.document
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    assert window.load_path(bad) is False
    assert window.document is good
    assert window.windowTitle() == "sample.png - daubED"


def test_close_file_clears_everything(window, sample_png):
    window.load_path(sample_png)
    window.close_file()
    assert window.document is None
    assert window.canvas.document is None
    assert window.windowTitle() == "daubED"


def test_opening_a_second_file_replaces_the_first(window, sample_png, tmp_path):
    window.load_path(sample_png)
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(second)
    assert window.windowTitle() == "second.png - daubED"


# ----------------------------------------------------------------------
# New
# ----------------------------------------------------------------------


def test_file_new_is_enabled_with_nothing_open(window):
    assert window._actions["file-new"].isEnabled() is True


def test_new_file_builds_a_blank_document_with_nothing_open(window):
    window.new_file()
    assert window.document is not None
    width, height = window.new_image_size
    assert window.document.size == Size(width, height)
    assert window.canvas.document is window.document
    assert window.document.kind is PixelKind.RGBA8


def test_new_file_replaces_an_open_document(window, sample_png):
    window.load_path(sample_png)
    old = window.document
    window.new_file()
    assert window.document is not old
    assert window.canvas.document is window.document


def test_new_file_title_reads_untitled_and_gains_the_dirty_marker(window):
    window.new_file()
    assert window.windowTitle() == "Untitled - daubED"
    window.select_all()  # a recorded edit, to dirty the history
    assert window.windowTitle() == "*Untitled - daubED"


def test_closing_a_new_document_restores_the_untitled_window_title(window):
    window.new_file()
    window.close_file()
    assert window.windowTitle() == "daubED"


def test_new_file_honours_the_configured_default_size(persistent_window, settings):
    settings.new_image_size = (32, 16)
    persistent_window.new_file()
    assert persistent_window.document.size == Size(32, 16)


def test_new_file_defaults_to_a_white_background(window):
    window.new_file()
    pixels = window.document.layers[0].pixels
    assert (pixels == [255, 255, 255, 255]).all()


def test_new_file_honours_a_transparent_background_preference(
    persistent_window, settings
):
    settings.new_image_white_background = False
    persistent_window.new_file()
    assert not persistent_window.document.layers[0].pixels.any()


def test_new_file_honours_the_actual_size_open_zoom_preference(
    persistent_window, settings
):
    from daubed.render.viewport import ACTUAL_SIZE_INDEX

    settings.open_zoom_mode = "actual"
    persistent_window.new_file()
    assert persistent_window.canvas.zoom_index == ACTUAL_SIZE_INDEX


def test_open_path_honours_the_actual_size_open_zoom_preference(
    persistent_window, settings, sample_png
):
    from daubed.render.viewport import ACTUAL_SIZE_INDEX

    settings.open_zoom_mode = "actual"
    persistent_window.load_path(sample_png)
    assert persistent_window.canvas.zoom_index == ACTUAL_SIZE_INDEX


def test_open_path_with_the_fit_preference_lands_at_a_fit_index_not_actual_size(
    persistent_window, settings, sample_png
):
    """**The mutation this guards against**: `_adopt_document` passing
    `actual_size=True` unconditionally. The window layer had no test in this
    direction before: `test_a_window_with_no_settings_still_defaults_to_fit_on_open`
    below only asserts the `open_zoom_mode` property string, never a
    resulting zoom index, so a hardcoded `actual_size=True` would leave it
    green."""
    from daubed.render.viewport import ACTUAL_SIZE_INDEX

    settings.open_zoom_mode = "fit"
    persistent_window.load_path(sample_png)
    assert persistent_window.canvas.zoom_index != ACTUAL_SIZE_INDEX


def test_a_window_with_no_settings_still_defaults_to_fit_on_open(window):
    window.new_file()
    assert window.open_zoom_mode == "fit"


def test_save_on_a_new_document_falls_through_to_save_as(window, monkeypatch):
    window.new_file()
    calls = []
    monkeypatch.setattr(window, "save_file_as", lambda: calls.append(True) or True)
    assert window.save_file() is True
    assert calls == [True]


def test_ctrl_s_on_a_dds_loaded_document_opens_save_as_rather_than_erroring(
    window, tmp_path, monkeypatch
):
    """DDS is read-only, so a document loaded from one has a path
    (`window._path`) but no save target: the plain `save_file` path would
    otherwise reach `formats.save_any` and raise `ReadOnlyFormatError`, which
    `_write_to`'s broad `except` would report as a failed save rather than
    quietly doing what the user actually wants, which is to pick a real
    target."""
    texture = tmp_path / "texture.dds"
    texture.write_bytes(dds())
    assert window.load_path(texture) is True

    calls = []
    monkeypatch.setattr(window, "save_file_as", lambda: calls.append(True) or True)

    assert window.save_file() is True
    assert calls == [True]


def test_a_new_documents_source_is_none_and_still_writes_to_disk(window, tmp_path):
    window.new_file()
    assert window.document.source is None
    out = tmp_path / "untitled.png"
    assert window._write_to(out) is True
    assert out.exists()


# ----------------------------------------------------------------------
# Readouts
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "scale, text",
    [
        (1.0, "100%"),
        (2.0, "200%"),
        (32.0, "3200%"),
        (0.5, "50%"),
        (1 / 4, "25%"),
        (1 / 12, "8.33%"),
        (1 / 6, "16.67%"),
        (1 / 16, "6.25%"),
    ],
)
def test_zoom_is_formatted_without_collapsing_distinct_steps(window, scale, text):
    """1/12 and 1/6 are 8.33% and 16.67%. Rounding to whole percents would
    print 1/12 and 1/8 as different steps sharing a label."""
    assert window._format_zoom(scale) == text


def test_the_cursor_readout_follows_the_canvas(window, sample_png):
    window.load_path(sample_png)
    window._on_cursor_moved(3, 4, True)
    assert window._position_label.text() == "3, 4"
    window._on_cursor_moved(-1, 99, False)
    assert window._position_label.text() == ""


def _ring_document(window):
    """A 5x3 truecolour document, every pixel distinct, with tiling mode Both
    and its copies shown.

    Odd and unequal sides, so a wrap by the wrong extent names another pixel.
    """
    pixels = np.zeros((3, 5, 4), dtype=np.uint8)
    for y in range(3):
        for x in range(5):
            pixels[y, x] = (x * 40, y * 80, 9, 255)
    document = _rgba_window(window, pixels)
    window._actions["view-tile-both"].trigger()
    assert window.canvas.ring_axes == (True, True), "the premise"
    return document


def _pixel(document, x, y) -> tuple[int, ...]:
    return tuple(int(channel) for channel in document.active_layer.pixels[y, x])


def _assert_readout_blank(window) -> None:
    assert window._position_label.text() == ""
    assert window._colour_label.text() == ""
    assert window._colour_swatch.colour is None
    assert window._cursor_pixel is None
    assert window._cursor_on_copy is False
    assert window._position_label.isEnabled()
    assert window._position_label.toolTip() == CURSOR_POSITION_TIP


def test_over_a_tile_copy_the_readout_names_the_pixel_shown_there(window):
    """Three columns past the right edge and one row above the top is the
    north-east copy's pixel `(3, h - 1)`. The readout names that pixel with its
    real colour, and greys the position to say it is a copy."""
    document = _ring_document(window)
    w, h = document.size.w, document.size.h
    window._on_cursor_moved(w + 3, -1, False)

    expected = _pixel(document, 3, h - 1)
    assert window._position_label.text() == window._format_position(3, h - 1)
    assert window._colour_sample == expected
    assert window._colour_swatch.colour == expected
    assert window._colour_label.text() == window._format_colour(expected)
    assert window._cursor_pixel == (3, h - 1), "the wrapped pixel, so refresh can bound it"
    assert not window._position_label.isEnabled()
    assert window._position_label.toolTip() == CURSOR_ON_COPY_TIP
    assert window._colour_label.isEnabled(), "the colour is the real pixel's"

    window._on_cursor_moved(1, 1, True)
    assert window._position_label.text() == window._format_position(1, 1)
    assert window._position_label.isEnabled()
    assert window._position_label.toolTip() == CURSOR_POSITION_TIP


def test_past_the_ring_or_with_it_off_a_point_off_the_image_still_blanks(window):
    document = _ring_document(window)
    w = document.size.w
    window._on_cursor_moved(w + 3, -1, False)
    assert window._position_label.text() != ""
    window._on_cursor_moved(2 * w, 0, False)
    _assert_readout_blank(window)

    window._actions["view-tiling"].setChecked(False)
    window._on_cursor_moved(w + 3, -1, False)
    _assert_readout_blank(window)

    # A Horizontal ring has no copy above the image, only beside it.
    window._actions["view-tiling"].setChecked(True)
    window._actions["view-tile-h"].trigger()
    window._on_cursor_moved(w + 3, -1, False)
    _assert_readout_blank(window)
    window._on_cursor_moved(w + 3, 1, False)
    assert window._position_label.text() == window._format_position(3, 1)


def test_a_refresh_after_an_edit_keeps_a_copy_reading_greyed(window):
    """A refresh re-reads the stored pixel; routed through the on-image path
    it would put the new colour up with the copy cue lost."""
    document = _ring_document(window)
    w = document.size.w
    window._on_cursor_moved(-1, 0, False)
    document.active_layer.pixels[0, w - 1] = (7, 8, 9, 255)
    document.active_layer.touch()
    window._after_stroke()

    assert window._colour_sample == (7, 8, 9, 255)
    assert window._position_label.text() == window._format_position(w - 1, 0)
    assert not window._position_label.isEnabled()
    assert window._position_label.toolTip() == CURSOR_ON_COPY_TIP


def test_turning_the_ring_off_under_a_still_pointer_blanks_a_copy_reading(window):
    _ring_document(window)
    window._on_cursor_moved(-1, 0, False)
    window._actions["view-tiling"].setChecked(False)
    _assert_readout_blank(window)

    # An on-image reading stays true with the ring gone, so it stays up.
    window._actions["view-tiling"].setChecked(True)
    window._on_cursor_moved(1, 1, True)
    window._actions["view-tiling"].setChecked(False)
    assert window._position_label.text() == window._format_position(1, 1)


def test_another_document_forgets_a_copy_reading(window):
    """Both ways a different image comes under the pointer: adopting one, and
    switching to another already open."""
    _ring_document(window)
    window._on_cursor_moved(-1, 0, False)
    assert window._cursor_on_copy
    _rgba_window(window, np.zeros((2, 2, 4), dtype=np.uint8))
    assert window._cursor_on_copy is False
    assert window._position_label.isEnabled()

    window.new_file(Size(8, 6))
    assert window.canvas.ring_axes == (True, True)
    window._on_cursor_moved(-1, 0, False)
    assert window._cursor_on_copy
    window.activate_document(0)
    assert window._cursor_on_copy is False
    assert window._position_label.isEnabled()


def test_the_leave_sentinel_and_a_crop_blank_a_copy_reading_rather_than_mapping_it(
    window,
):
    """The canvas says "left" as `(0, 0, False)`, and `(0, 0)` is on the image
    and on the ring alike, so a mapping keyed on `inside` alone would read pixel
    `(0, 0)` greyed as the pointer leaves the canvas."""
    document = _ring_document(window)
    w, h = document.size.w, document.size.h
    window._on_cursor_moved(-1, 0, False)
    assert window._cursor_on_copy
    window.canvas.leaveEvent(QEvent(QEvent.Leave))
    _assert_readout_blank(window)

    window._on_cursor_moved(-1, -1, False)
    assert window._cursor_pixel == (w - 1, h - 1)
    window.document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window.crop_to_selection()
    assert window.document.size == Size(2, 2), "the premise"
    _assert_readout_blank(window)


def test_a_copy_reading_blanks_when_the_image_changes_size_under_a_still_pointer(
    window,
):
    """After a quarter turn the ring wraps by other sides, so the stored pixel
    can stay in bounds while naming a pixel no longer shown at that point."""
    _ring_document(window)
    window._on_cursor_moved(-3, 1, False)
    assert window._cursor_pixel == (2, 1)
    window.rotate_clockwise()
    assert window.document.size == Size(3, 5), "the premise: (2, 1) is still in bounds"
    _assert_readout_blank(window)


def test_the_colour_readout_resolves_an_index_through_the_palette(
    window, sample_png
):
    """Index 1 of the fixture palette is opaque red, and the readout shows the
    colour rather than the index, so indexed and truecolour documents give
    identical output for the same pixel."""
    window.load_path(sample_png)
    # `arange(48) % 3` reshaped (6, 8): (1, 0) holds 8 % 3 == 2, green.
    window._on_cursor_moved(1, 0, True)
    assert window._colour_label.text() == "255, 0, 0  255"
    window._on_cursor_moved(0, 1, True)
    assert window._colour_label.text() == "0, 255, 0  255"


def test_a_transparent_index_reads_as_its_rgb_with_zero_alpha(window, sample_png):
    """Index 0 is `(0, 0, 0, 0)`. Reporting the stored RGB beside `A 0` is
    correct and looks like a defect: a palette may hold a transparent entry
    whose RGB duplicates an opaque one, and then two visibly different pixels
    read alike apart from the alpha number."""
    window.load_path(sample_png)
    window._on_cursor_moved(0, 0, True)
    assert window._colour_label.text() == "0, 0, 0  0"


def test_the_colour_readout_samples_a_truecolour_document_directly(
    window, tmp_path
):
    path = tmp_path / "rgba.png"
    pixels = np.zeros((3, 4, 4), dtype=np.uint8)
    pixels[2, 1] = (255, 128, 64, 200)
    png_doc.save(
        Document(
            size=Size(4, 3),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=pixels)],
        ),
        path,
    )
    window.load_path(path)
    window._on_cursor_moved(1, 2, True)
    assert window._colour_label.text() == "255, 128, 64  200"


def test_an_index_past_the_end_of_the_palette_reads_as_empty_not_an_error(window):
    """`lut_straight` is padded to 256 entries where `entries` stops at the
    palette's real length, so an out-of-range index reports `0, 0, 0  0`
    instead of raising.

    The document is constructible on purpose: `validate()` does not bound an
    index by palette length: `required_bit_depth` merely widens
    `save_bit_depth` to cover `max_index`.
    """
    pixels = np.zeros((4, 4), dtype=np.uint8)
    pixels[1, 2] = 200
    document = Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels)],
        palette=Palette(
            entries=np.array(
                [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
            ),
            trns_length=3,
        ),
    )
    document.sync_save_bit_depth()
    document.validate()

    window._adopt_document(document, None)
    window._on_cursor_moved(2, 1, True)
    assert window._colour_label.text() == "0, 0, 0  0"


def test_the_colour_readout_blanks_outside_the_image_and_with_no_document(
    window, sample_png
):
    assert window.document is None
    assert window._colour_label.text() == ""

    window.load_path(sample_png)
    window._on_cursor_moved(1, 0, True)
    assert window._colour_label.text() != ""
    window._on_cursor_moved(-1, 99, False)
    assert window._colour_label.text() == ""


def test_the_swatch_follows_the_same_sample_as_the_numbers(window, sample_png):
    """One sample, two presentations. The swatch showing a different pixel
    from the numbers beside it would be worse than having no swatch: two
    readouts disagreeing gives the reader no way to tell which is right."""
    window.load_path(sample_png)
    window._on_cursor_moved(1, 0, True)
    assert window._colour_swatch.colour == window._colour_sample
    assert window._colour_swatch.colour is not None


def test_the_swatch_blanks_with_the_labels_rather_than_holding_a_stale_colour(
    window, sample_png
):
    """The invariant the numeric readout already keeps: position and colour
    blank together, so a reading can never outlive the pointer that produced
    it. A swatch is the one of the three that would still look meaningful
    while stale, which is why it blanks on the same two paths."""
    window.load_path(sample_png)
    window._on_cursor_moved(1, 0, True)
    assert window._colour_swatch.colour is not None

    window._on_cursor_moved(-1, 99, False)
    assert window._colour_swatch.colour is None

    window._on_cursor_moved(1, 0, True)
    assert window._colour_swatch.colour is not None
    window._update_readouts()
    assert window._colour_swatch.colour is None
    assert window._colour_label.text() == ""


def _rgba_window(window, pixels):
    """A truecolour document in the window, built in memory.

    Truecolour rather than indexed so the readout's numbers are the pixel's
    own and not a palette lookup, which keeps these tests about the refresh
    rather than about the indexed fork `_colour_at` already has its own
    coverage for.
    """
    height, width = pixels.shape[:2]
    document = Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels.copy())],
    )
    document.validate()
    window._adopt_document(document, None)
    return document


def test_the_readout_re_reads_the_pixel_when_a_stroke_changes_it(window):
    """`cursor_position_changed` fires on move and on leave only, so an edit
    under a motionless pointer used to leave the old colour showing. The
    pointer sitting on what was just painted is the ordinary case, not an
    edge one."""
    pixels = np.zeros((3, 4, 4), dtype=np.uint8)
    pixels[...] = (10, 20, 30, 255)
    document = _rgba_window(window, pixels)

    window._on_cursor_moved(1, 1, True)
    assert window._colour_label.text() == "10, 20, 30  255"

    document.active_layer.pixels[1, 1] = (200, 100, 50, 255)
    document.active_layer.touch()
    window._after_stroke()
    assert window._colour_label.text() == "200, 100, 50  255"
    assert window._colour_swatch.colour == (200, 100, 50, 255)


def test_the_readout_re_reads_after_an_undo_rather_than_blanking(window):
    """`_after_history_change` blanks the readouts, which was the right answer
    while there was no way to refresh them and is the wrong one now: the
    pointer has not moved, so there is a pixel to describe."""
    pixels = np.zeros((3, 4, 4), dtype=np.uint8)
    pixels[...] = (10, 20, 30, 255)
    document = _rgba_window(window, pixels)

    window._on_cursor_moved(2, 1, True)
    document.active_layer.pixels[1, 2] = (7, 8, 9, 255)
    document.active_layer.touch()
    window._after_history_change()
    assert window._colour_label.text() == "7, 8, 9  255"
    assert window._colour_swatch.colour == (7, 8, 9, 255)


def test_a_panel_edit_refreshes_the_readout_too(window, sample_png):
    """The third wired path, and the one that is hard to reach by hand: a
    palette edit needs the pointer on the panel, and moving it there fires
    `leaveEvent`, which blanks the readout before the edit lands. So this
    fires for a keyboard-driven edit rather than a moused one, which is
    exactly what it is asserted with."""
    window.load_path(sample_png)
    window._on_cursor_moved(0, 0, True)
    before = window._colour_label.text()
    assert before != ""

    for panel in window.panels:
        panel.document_changed.emit()
    # Nothing changed the pixel, so the reading must not change either: the
    # claim is that the path is connected and re-reads, not that it invents.
    assert window._colour_label.text() == before
    assert window._colour_swatch.colour == window._colour_sample


def test_a_refresh_with_no_cursor_on_the_image_does_nothing(window, sample_png):
    """The positive control. A refresh that invented a position would put a
    reading beside a blank position label, which is the pairing the whole
    readout is built to prevent."""
    window.load_path(sample_png)
    window._on_cursor_moved(-1, 99, False)
    assert window._cursor_pixel is None
    window._refresh_cursor_readout()
    assert window._colour_label.text() == ""
    assert window._position_label.text() == ""
    assert window._colour_swatch.colour is None


def test_a_stored_position_outside_a_replaced_document_blanks_instead_of_reading(
    window,
):
    """**The hazard a stored position brings that a per-event one cannot.**
    `_colour_at` treats "inside" as its whole bounds check, which is safe only
    while the position arrives with the event that computed it. Sampling at
    (3, 2) of a document that is now 2x2 is an out-of-bounds read, not a wrong
    colour, so the refresh does its own check."""
    big = np.zeros((3, 4, 4), dtype=np.uint8)
    big[...] = (10, 20, 30, 255)
    _rgba_window(window, big)
    window._on_cursor_moved(3, 2, True)
    assert window._cursor_pixel == (3, 2)

    small = np.zeros((2, 2, 4), dtype=np.uint8)
    small[...] = (1, 2, 3, 255)
    _rgba_window(window, small)
    # Set back deliberately: adopting a document clears it (see the test
    # below), so this reaches the bounds check itself rather than the guard
    # standing in front of it.
    window._cursor_pixel = (3, 2)
    window._refresh_cursor_readout()
    assert window._colour_label.text() == ""
    assert window._colour_swatch.colour is None
    assert window._cursor_pixel is None


def test_opening_a_document_forgets_where_the_cursor_was_on_the_last_one(window):
    """**The staleness the bounds check cannot catch.** A coordinate that is
    still *in range* for the incoming document is not caught by anything, and
    it is the worse case: the readout would show a real pixel the pointer is
    not over, with matching coordinates beside it, until the first mouse move
    quietly corrected it."""
    first = np.zeros((4, 4, 4), dtype=np.uint8)
    first[...] = (10, 20, 30, 255)
    _rgba_window(window, first)
    window._on_cursor_moved(3, 3, True)
    assert window._cursor_pixel == (3, 3)

    second = np.zeros((4, 4, 4), dtype=np.uint8)
    second[...] = (90, 80, 70, 255)
    _rgba_window(window, second)
    assert window._cursor_pixel is None, "in range for the new one, and still stale"
    window._refresh_cursor_readout()
    assert window._colour_label.text() == ""
    assert window._colour_swatch.colour is None


def test_a_refresh_with_no_document_open_blanks_rather_than_raising(window):
    window._cursor_pixel = (1, 1)
    assert window.document is None
    window._refresh_cursor_readout()
    assert window._colour_label.text() == ""
    assert window._cursor_pixel is None


def test_the_same_pixel_reads_in_both_modes(window, tmp_path):
    """`255, 128, 64` is hue 20, saturation 75%, value 100%. Alpha stays 0-255
    in both, matching the Colours panel's own A slider."""
    path = tmp_path / "rgba.png"
    pixels = np.zeros((3, 4, 4), dtype=np.uint8)
    pixels[2, 1] = (255, 128, 64, 200)
    png_doc.save(
        Document(
            size=Size(4, 3), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)]
        ),
        path,
    )
    window.load_path(path)
    window._on_cursor_moved(1, 2, True)
    assert window._colour_label.text() == "255, 128, 64  200"

    window.set_colour_readout_mode("hsv")
    assert window._colour_label.text() == "20°, 75%, 100%  200"


def test_a_grey_pixel_reads_as_zero_hue_and_zero_saturation(window, tmp_path):
    """Grey has no hue to report. It is the case where HSV is least like the
    RGB beside it, so it is worth pinning rather than assuming."""
    path = tmp_path / "grey.png"
    pixels = np.zeros((3, 4, 4), dtype=np.uint8)
    pixels[0, 0] = (128, 128, 128, 255)
    png_doc.save(
        Document(
            size=Size(4, 3), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)]
        ),
        path,
    )
    window.load_path(path)
    window.set_colour_readout_mode("hsv")
    window._on_cursor_moved(0, 0, True)
    assert window._colour_label.text() == "0°, 0%, 50%  255"


def test_the_mode_button_swaps_the_readout_and_its_own_face(window, sample_png):
    """The button and the label must never be able to disagree, so a click
    re-renders the pixel already on show rather than leaving RGB text under an
    HSV button."""
    window.load_path(sample_png)
    window._on_cursor_moved(1, 0, True)
    assert window._colour_mode_button.text() == "RGB"
    assert window._colour_label.text() == "255, 0, 0  255"
    # A QToolButton, not a QAction, so `test_every_action_carries_a_status_tip`
    # cannot see this one and it would go missing silently.
    assert "RGB and HSV" in window._colour_mode_button.statusTip()

    window._colour_mode_button.click()
    assert window._colour_mode_button.text() == "HSV"
    assert window._colour_label.text() == "0°, 100%, 100%  255"

    window._colour_mode_button.click()
    assert window._colour_mode_button.text() == "RGB"
    assert window._colour_label.text() == "255, 0, 0  255"


def test_an_unknown_colour_readout_mode_is_refused(window):
    with pytest.raises(ValueError, match="unknown colour readout mode"):
        window.set_colour_readout_mode("hsl")


def test_the_colour_readout_menu_drives_the_mode_and_follows_the_button(window):
    """One setter behind both, so the menu tick and the button face cannot come
    to disagree however the mode was last changed."""
    menu = window._colour_mode_menu
    labels = [a.text() for a in menu.actions()]
    assert labels == ["RGB", "HSV"]
    assert window._colour_mode_actions["rgb"].isChecked() is True

    window._colour_mode_actions["hsv"].trigger()
    assert window.colour_readout_mode == "hsv"
    assert window._colour_mode_button.text() == "HSV"

    # Changed from the button this time: the menu still has to follow.
    window._colour_mode_button.click()
    assert window.colour_readout_mode == "rgb"
    assert window._colour_mode_actions["rgb"].isChecked() is True
    assert window._colour_mode_actions["hsv"].isChecked() is False


def test_the_colour_readout_mode_is_restored_from_the_store(qapp, settings):
    settings.colour_readout_mode = "hsv"
    restored = MainWindow(settings=settings)
    try:
        assert restored.colour_readout_mode == "hsv"
        assert restored._colour_mode_button.text() == "HSV"
        assert restored._colour_mode_actions["hsv"].isChecked() is True
    finally:
        restored.close()
        restored.deleteLater()


def test_the_colour_readout_mode_persists_nothing_without_a_store(window):
    """Most of this suite runs in this state, so it has to be supported rather
    than merely not crash."""
    assert window._settings is None
    window.set_colour_readout_mode("hsv")
    assert window.colour_readout_mode == "hsv"


def test_every_ruler_step_mode_has_a_menu_label():
    from daubed.render.ruler_ticks import RULER_STEP_MODES
    from daubed.ui.main_window import RULER_STEP_LABELS, RULER_STEP_TIPS

    assert tuple(RULER_STEP_LABELS) == RULER_STEP_MODES
    assert tuple(RULER_STEP_TIPS) == RULER_STEP_MODES


def test_the_ruler_steps_persist_nothing_without_a_store(window):
    assert window._settings is None
    window.set_ruler_steps("binary")
    assert window.canvas.ruler_steps == "binary"
    assert window._ruler_step_actions["binary"].isChecked()
    assert window.ruler_steps == "binary"


def test_the_ruler_steps_choice_is_persisted_and_restored(qapp, settings):
    first = MainWindow(settings=settings)
    try:
        actions = first._ruler_step_actions
        assert actions["decimal"].isChecked()
        assert first.canvas.ruler_steps == "decimal"
        actions["binary"].trigger()
        assert settings.ruler_steps == "binary"
        assert first.canvas.ruler_steps == "binary"
        assert actions["binary"].isChecked() and not actions["decimal"].isChecked()
    finally:
        first.close()
        first.deleteLater()
    second = MainWindow(settings=settings)
    try:
        assert second._ruler_step_actions["binary"].isChecked()
        assert second.canvas.ruler_steps == "binary"
        second.set_ruler_steps("decimal")
        assert second._ruler_step_actions["decimal"].isChecked()
        assert settings.ruler_steps == "decimal"
    finally:
        second.close()
        second.deleteLater()


def test_both_rulers_offer_the_ruler_steps_on_a_right_click(window):
    """Read rather than clicked: a real popup would block the offscreen run."""
    expected = list(window._ruler_step_actions.values())
    for ruler in (window.canvas._ruler_h, window.canvas._ruler_v):
        assert ruler.contextMenuPolicy() == Qt.ActionsContextMenu
        assert ruler.actions() == expected


def test_the_ruler_steps_menu_is_live_with_no_document_and_rulers_hidden(window):
    assert window.canvas.document is None
    assert not window.canvas.rulers_enabled
    submenu = _view_submenus(window)["Ruler &Steps"]
    assert submenu.menuAction().isEnabled()
    assert all(a.isEnabled() for a in window._ruler_step_actions.values())


def test_the_levels_dialog_is_handed_the_stored_gamma_numbering(
    qapp, settings, monkeypatch
):
    """And only the Levels dialog: every other one would refuse the keyword."""
    from daubed.ui import custom_dialogs

    settings.levels_gamma_numbering = "photoshop"
    restored = MainWindow(settings=settings)
    try:
        assert restored.levels_gamma_numbering == "photoshop"
        dialog = restored.operation_dialog(
            restored._operation("levels"), None, restored, preview=None
        )
        assert dialog.gamma_numbering == "photoshop"
        dialog.deleteLater()

        handed = []
        monkeypatch.setitem(
            custom_dialogs.CUSTOM_DIALOGS,
            "hue_saturation",
            lambda *args, **keywords: handed.append(keywords),
        )
        restored.operation_dialog(
            restored._operation("hue_saturation"), None, restored, preview=None
        )
        assert handed == [{"preview": None}]

        restored.set_levels_gamma_numbering("paintnet")
        assert settings.levels_gamma_numbering == "paintnet"
    finally:
        restored.close()
        restored.deleteLater()


def test_the_levels_gamma_numbering_defaults_without_a_store(window):
    assert window._settings is None
    assert window.levels_gamma_numbering == "paintnet"
    with pytest.raises(ValueError, match="unknown Levels gamma numbering"):
        window.set_levels_gamma_numbering("gimp")


def test_the_colour_readout_blanks_with_the_position_it_sits_beside(
    window, sample_png
):
    """It has no refresh path of its own, so the two have to clear together:
    a colour left showing beside a blanked position would be worse than both
    going blank."""
    window.load_path(sample_png)
    window._on_cursor_moved(1, 0, True)
    assert window._colour_label.text() != ""
    window._update_readouts()
    assert window._position_label.text() == ""
    assert window._colour_label.text() == ""


def test_the_zoom_readout_follows_the_canvas(window, sample_png):
    window.load_path(sample_png)
    window.canvas.zoom_actual()
    assert window._zoom_label.text() == "100%"
    window.canvas.zoom_in()
    assert window._zoom_label.text() == "125%"  # the ladder's next step


def test_the_rotation_readout_follows_the_transform_frame(window):
    quad = Quad(
        top_left=PointF(10.0, 10.0),
        top_right=PointF(10.0, 40.0),
        bottom_right=PointF(-20.0, 40.0),
        bottom_left=PointF(-20.0, 10.0),
    )
    window._on_transform_frame(quad)
    assert window.status_message == "Rotation: 90.0°"
    window._on_transform_frame(None)
    assert window.status_message == ""


def test_load_time_warnings_are_surfaced_rather_than_left_on_the_object(
    window, sample_png
):
    """Warnings accumulate silently when nothing reads
    them."""
    window.load_path(sample_png)
    window.document.warnings.append("a test warning")
    window._report_warnings(window.document)
    assert window.status_message == "a test warning"


def _laid_out(window, width=1100, height=800):
    """A window whose status bar has real geometry.

    The elision reads the permanent widgets' positions, and those are zero
    until a layout pass has run, so a test that skipped this would exercise
    the "width unknown, show it whole" fallback while appearing to exercise
    the elision.
    """
    window.resize(width, height)
    window.show()
    QApplication.processEvents()
    assert window._status_message_width() > 0, "the bar never got laid out"
    return window


def test_a_message_too_wide_for_the_bar_is_elided_rather_than_cut_mid_glyph(window):
    """The defect: `QStatusBar` draws its message with a plain `drawText`, so
    an over-long one loses its tail with nothing to say it was cut. Measured
    at the default window size, 25 characters of Cut's 65-character refusal
    survive, and what is left reads as a finished sentence.

    Asserted through the ellipsis rather than through a pixel width, because
    the ellipsis is the part a reader can act on."""
    _laid_out(window)
    window._show_status_message(NO_EMPTY_TO_CUT_TO)
    shown = window.statusBar().currentMessage()
    assert shown != NO_EMPTY_TO_CUT_TO, "the message really is too wide to fit"
    assert shown.endswith("…")
    assert NO_EMPTY_TO_CUT_TO.startswith(shown[:-1])
    # The shortening is a display concern and must not reach the record of
    # what was said.
    assert window.status_message == NO_EMPTY_TO_CUT_TO


def test_an_elided_message_paints_its_whole_ellipsis(qapp):
    """**Eliding to the readouts' edge was not enough**: the bar paints a
    message from 6px in to 2px short of them, so the ellipsis's last ~8px
    were clipped and at the minimum width only two of its three dots showed.

    Counted from painted ink, since the elided string was always right."""
    apply_theme(qapp)
    window = MainWindow()
    try:
        window.resize(300, 800)
        window.show()
        QApplication.processEvents()
        window._show_status_message(NO_EMPTY_TO_CUT_TO)
        QApplication.processEvents()
        bar = window.statusBar()
        shown = bar.currentMessage()
        assert shown.endswith("…")
        image = bar.grab().toImage().convertToFormat(QImage.Format_RGB32)
        background = QColor(image.pixel(2, image.height() // 2))

        def inked(x):
            return any(
                max(
                    abs(ink.red() - background.red()),
                    abs(ink.green() - background.green()),
                    abs(ink.blue() - background.blue()),
                )
                > 40
                for ink in (QColor(image.pixel(x, y)) for y in range(image.height()))
            )

        metrics = QFontMetrics(bar.font())
        start = 6 + metrics.horizontalAdvance(shown[:-1])
        end = min(
            6 + metrics.horizontalAdvance(shown),
            window._status_readouts.geometry().left(),
        )
        columns = [inked(x) for x in range(start, end)]
        dots = sum(
            1
            for index, column in enumerate(columns)
            if column and (index == 0 or not columns[index - 1])
        )
        assert dots == 3, (shown, columns)
    finally:
        window.close()
        window.deleteLater()


def test_a_message_that_fits_is_left_exactly_as_written(window):
    """The positive control: without it, "long messages are elided" could be
    true of an implementation that elides everything."""
    _laid_out(window)
    window._show_status_message("Saved sprite.png")
    assert window.statusBar().currentMessage() == "Saved sprite.png"
    assert "…" not in window.statusBar().currentMessage()


def test_the_full_message_is_reachable_as_the_status_bars_tooltip(window):
    """Elision makes the truncation visible; the tooltip is what makes the
    dropped half recoverable. Both, because an ellipsis on its own tells the
    reader only that they are missing something."""
    _laid_out(window)
    window._show_status_message(NO_EMPTY_TO_CUT_TO)
    assert window.statusBar().toolTip() == plain_text_tooltip(NO_EMPTY_TO_CUT_TO)


def _shown_tooltip_label(window):
    """Show the status bar's tooltip for real and return Qt's own label."""
    bar = window.statusBar()
    QToolTip.showText(bar.mapToGlobal(bar.rect().center()), bar.toolTip(), bar)
    (label,) = [
        widget
        for widget in QApplication.topLevelWidgets()
        if widget.objectName() == "qtooltip_label" and widget.isVisible()
    ]
    return label


def test_a_message_that_looks_like_markup_shows_as_typed_in_the_tooltip(window):
    """A render fact: `<b>x</b>` taken as markup lays out as one bold "x", far
    narrower than the literal text, and so does the paragraph
    `Qt.convertFromPlainText` makes, which the tooltip wraps into a tall box."""
    _laid_out(window)
    message = "Saved <b>x</b>.png and a tail long enough to wrap if it were rich text"
    window._show_status_message(message)
    try:
        label = _shown_tooltip_label(window)
        metrics = QFontMetrics(label.font())
        assert label.sizeHint().width() >= metrics.horizontalAdvance(message)
        assert label.sizeHint().height() < 2 * metrics.lineSpacing()
    finally:
        QToolTip.hideText()
        QApplication.processEvents()


def test_the_tooltip_belongs_to_the_message_area_and_not_the_readouts(window):
    """**The lookup a tooltip on a status bar has to win.** Qt asks the
    deepest widget under the pointer, so the permanent readouts keep their
    own tooltips and only the message area, which has no child widget in it,
    falls through to the bar's. Asserted rather than assumed: a tooltip that
    lost this lookup would be set, readable from `toolTip()`, and never once
    shown to anybody."""
    _laid_out(window)
    window._show_status_message(NO_EMPTY_TO_CUT_TO)
    bar = window.statusBar()
    middle = bar.height() // 2
    assert bar.childAt(6, middle) is None, "the message area is bare"
    over_readout = bar.childAt(window._status_readouts.geometry().left() + 4, middle)
    assert over_readout is not None
    assert over_readout.toolTip() != NO_EMPTY_TO_CUT_TO


def test_the_tooltip_cannot_outlive_the_message_it_explains(window):
    """`messageChanged` carries an empty string when a message clears or times
    out, which is what this hangs on. A tooltip left behind would explain a
    message that is no longer on screen."""
    _laid_out(window)
    window._show_status_message(NO_EMPTY_TO_CUT_TO)
    assert window.statusBar().toolTip() != ""
    window.statusBar().clearMessage()
    assert window.statusBar().toolTip() == ""
    assert window.status_message == ""


def test_a_message_from_outside_the_windows_routes_still_gets_its_tooltip(
    window, sample_png
):
    """A raw `statusBar().showMessage` from elsewhere bypasses both of this
    window's routes, so the tooltip is hung off the signal rather than off the
    call sites in order to cover it too."""
    _laid_out(window)
    window.load_path(sample_png)
    window.statusBar().showMessage(NO_EMPTY_TO_CUT_TO)
    assert window.status_message == NO_EMPTY_TO_CUT_TO
    assert window.statusBar().toolTip() == plain_text_tooltip(NO_EMPTY_TO_CUT_TO)


def test_a_real_bad_crc_load_warning_reaches_the_status_bar(window, tmp_path):
    """A file whose `grAb` chunk has a
    bad CRC must have its warning actually reach the elide+tooltip pipeline
    through the real `load_path` route, not just through `_report_warnings`
    called by hand on a manually appended string, as every test above does."""
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    ihdr = png_fixtures.build_ihdr(2, 2, 8, 6)
    idat_body = png_fixtures.build_png(2, 2, 8, 6, pixels)
    idat_chunk = png_chunks.read_chunks(idat_body)[1]  # the IDAT chunk
    data = (
        png_fixtures.PNG_SIGNATURE
        + png_fixtures.raw_chunk("IHDR", ihdr)
        + png_fixtures.raw_chunk_bad_crc("grAb", build_grab(1, 2))
        + png_fixtures.raw_chunk("IDAT", idat_chunk.data)
        + png_fixtures.raw_chunk("IEND", b"")
    )
    path = tmp_path / "bad_crc.png"
    path.write_bytes(data)

    _laid_out(window)
    assert window.load_path(path)
    assert "bad CRC" in window.status_message
    assert window.statusBar().toolTip() == plain_text_tooltip(window.status_message)


def _message_fitting(window, width: int) -> str:
    """The longest run of filler words that fits whole in `width` pixels."""
    metrics = QFontMetrics(window.statusBar().font())
    words = [f"word{index}" for index in range(200)]
    text = ""
    for word in words:
        candidate = f"{text} {word}".strip()
        if metrics.horizontalAdvance(candidate) > width:
            return text
        text = candidate
    raise AssertionError("filler too short for the bar")


def test_narrowing_the_window_re_elides_a_message_already_on_show(
    window, monkeypatch
):
    """**Eliding only at `showMessage` left a message stale on resize**: shown
    whole at 1100 wide, it stayed whole at 740 and was clipped mid-glyph.

    The re-elide keeps the deadline: re-showing it with the full timeout
    would let a resize keep a timed message up forever."""
    now = [100.0]
    monkeypatch.setattr(main_window, "_status_clock", lambda: now[0])
    _laid_out(window)
    message = _message_fitting(window, window._status_message_width())
    window._show_status_message(message, 4000)
    assert window.statusBar().currentMessage() == message

    now[0] = 101.0
    shown_with = []
    original = window.statusBar().showMessage
    monkeypatch.setattr(
        window.statusBar(),
        "showMessage",
        lambda text, timeout=0: (shown_with.append(timeout), original(text, timeout)),
    )
    window.resize(740, 800)
    QApplication.processEvents()
    shown = window.statusBar().currentMessage()
    assert shown != message, "the message really is too wide at 740"
    assert shown.endswith("…")
    assert shown == window._elide_for_status_bar(message)
    assert window.status_message == message
    assert window._status_message_record == (message, 104.0)
    assert shown_with and shown_with[-1] == 3000

    window.resize(1100, 800)
    QApplication.processEvents()
    assert window.statusBar().currentMessage() == message


def test_a_permanent_message_stays_permanent_when_re_elided(window):
    _laid_out(window)
    message = _message_fitting(window, window._status_message_width())
    window._show_status_message(message)
    window.resize(740, 800)
    QApplication.processEvents()
    assert window.statusBar().currentMessage().endswith("…")
    assert window._status_message_record == (message, None)


def test_a_foreign_status_message_is_not_re_elided(window):
    """A raw `showMessage` from outside the window carries no timeout this
    window knows, so re-showing it would make a transient message permanent."""
    _laid_out(window)
    message = _message_fitting(window, window._status_message_width())
    # One of our own first, so there is a record the message must not be taken for.
    window._show_status_message(message, 4000)
    window.statusBar().showMessage(message + " ")
    window.resize(740, 800)
    QApplication.processEvents()
    assert window.statusBar().currentMessage() == message + " "


def _hover_operation(window, name):
    """Send an operation's tip the way a menu-bar menu's hover does."""
    action = window._operation_actions[name]
    action.showStatusText(window.menuBar())
    return action.statusTip()


def test_a_hovered_status_tip_too_wide_for_the_bar_is_elided(window):
    """Qt's own hover route hands the tip to `QStatusBar.showMessage` directly,
    which clipped Greyscale Mix's tip to "...Recolours the pale" with no
    ellipsis at the default window size."""
    _laid_out(window)
    window.new_file()
    tip = _hover_operation(window, "black_and_white_mix")
    metrics = QFontMetrics(window.statusBar().font())
    assert metrics.horizontalAdvance(tip) > window._status_message_width()
    shown = window.statusBar().currentMessage()
    assert shown.endswith("…")
    assert tip.startswith(shown[:-1])
    assert window.status_message == tip
    assert window.statusBar().toolTip() == plain_text_tooltip(tip)


def test_a_hovered_status_tip_that_fits_is_shown_as_written(window):
    _laid_out(window)
    action = QAction("Short", window)
    action.setStatusTip("Short tip.")
    action.showStatusText(window.menuBar())
    assert window.statusBar().currentMessage() == "Short tip."


def test_ending_a_hover_clears_the_tip_and_its_tooltip(window):
    """Qt ends a hover with an empty tip, which must still reach the bar."""
    _laid_out(window)
    window.new_file()
    _hover_operation(window, "black_and_white_mix")
    QApplication.sendEvent(window.menuBar(), QStatusTipEvent(""))
    assert window.statusBar().currentMessage() == ""
    assert window.statusBar().toolTip() == ""
    assert window.status_message == ""


def test_a_menu_opened_hovered_and_closed_leaves_the_selection_readout(window, qapp):
    """Qt opens a menu with an empty tip before any real one, which cleared
    the readout outright; only a selection change brought it back."""
    _laid_out(window)
    window.new_file()
    window.select_all()
    readout = window.status_message
    assert readout.startswith("Sel. ")
    bar = window.menuBar()
    edit = bar.actions()[1]
    QTest.mouseClick(bar, Qt.LeftButton, pos=bar.actionGeometry(edit).center())
    qapp.processEvents()
    menu = edit.menu()
    assert menu.isVisible()
    assert window.status_message == readout
    cut = window._actions["edit-cut"]
    # The first move only enters the menu; the second is the hover.
    QTest.mouseMove(menu, menu.actionGeometry(cut).center() - QPoint(0, 1))
    QTest.mouseMove(menu, menu.actionGeometry(cut).center())
    qapp.processEvents()
    assert window.status_message == cut.statusTip()
    QTest.keyClick(menu, Qt.Key_Escape)
    QTest.keyClick(bar, Qt.Key_Escape)
    qapp.processEvents()
    assert not menu.isVisible()
    assert window.status_message == readout
    assert window.statusBar().toolTip() == plain_text_tooltip(readout)


def test_ending_a_hover_with_nothing_selected_leaves_the_bar_empty(window):
    _laid_out(window)
    window.new_file()
    window.select_all()
    window.deselect()
    _hover_operation(window, "black_and_white_mix")
    QApplication.sendEvent(window.menuBar(), QStatusTipEvent(""))
    assert window.status_message == ""


def test_narrowing_the_window_re_elides_a_hovered_status_tip(window, monkeypatch):
    """A hover tip has no timeout, so it is re-shown at 0 like Qt shows it,
    and it never becomes one of the window's own recorded messages."""
    _laid_out(window)
    record = window._status_message_record
    tip = _message_fitting(window, window._status_message_width())
    action = QAction("Long", window)
    action.setStatusTip(tip)
    action.showStatusText(window.menuBar())
    assert window.statusBar().currentMessage() == tip

    shown_with = []
    original = window.statusBar().showMessage
    monkeypatch.setattr(
        window.statusBar(),
        "showMessage",
        lambda text, timeout=0: (shown_with.append(timeout), original(text, timeout)),
    )
    window.resize(740, 800)
    QApplication.processEvents()
    shown = window.statusBar().currentMessage()
    assert shown.endswith("…")
    assert shown == window._elide_for_status_bar(tip)
    assert window.status_message == tip
    assert window.statusBar().toolTip() == plain_text_tooltip(tip)
    assert shown_with and shown_with[-1] == 0
    assert window._status_message_record == record

    window.resize(1100, 800)
    QApplication.processEvents()
    assert window.statusBar().currentMessage() == tip


def test_a_hover_tip_is_not_taken_for_one_of_the_windows_own_messages(window):
    """A tool hint replaces an untimed message of ours, so a tip recorded as
    ours would be stomped mid-hover."""
    _laid_out(window)
    window._show_status_message("Ours, untimed.")
    action = QAction("Hover", window)
    action.setStatusTip("A hovered tip.")
    action.showStatusText(window.menuBar())
    window._set_tool_hint("x")
    assert window.statusBar().currentMessage() == "A hovered tip."


class _ToolTipRecorder:
    """Stands in for `QToolTip` in `main_window`, recording each `showText`.

    The real one leaks between tests: `QToolTip.hideText()` does not hide
    synchronously (still `isVisible()` after it and one `processEvents()`), so
    a shown tooltip would still be up in whatever test runs next.
    """

    def __init__(self):
        self.shown = []

    def showText(self, pos, text, widget=None, rect=None, *_rest):
        self.shown.append((text, widget, rect))


@pytest.fixture
def row_tooltips(monkeypatch):
    recorder = _ToolTipRecorder()
    monkeypatch.setattr(main_window, "QToolTip", recorder)
    return recorder


def _menu_holding(action) -> QMenu:
    (menu,) = [w for w in action.associatedWidgets() if isinstance(w, QMenu)]
    return menu


def _hover_row_until_tooltip(menu, action):
    """Send `menu` the hover-delay `ToolTip` Qt sends over `action`'s row."""
    pos = menu.actionGeometry(action).center()
    QApplication.sendEvent(
        menu, QHelpEvent(QEvent.ToolTip, pos, menu.mapToGlobal(pos))
    )


@pytest.fixture
def open_menus():
    """Pop up the real menus a test hovers, and close them all at teardown."""
    opened = []

    def open_menu(menu):
        menu.popup(QPoint(40, 40))
        QApplication.processEvents()
        opened.append(menu)
        return menu

    yield open_menu
    for menu in reversed(opened):
        menu.hide()
    QApplication.processEvents()


def test_an_elided_menu_row_tip_is_shown_whole_as_the_rows_tooltip(
    window, row_tooltips, open_menus
):
    """The defect: the bar's own tooltip carries the whole of an elided hover
    tip, but moving the pointer there ends the hover and clears both, so the
    tail of Greyscale Mix's tip could not be read anywhere."""
    _laid_out(window)
    window.new_file()
    action = window._operation_actions["black_and_white_mix"]
    tip = action.statusTip()
    assert window._elide_for_status_bar(tip) != tip, "the tip really is elided"
    menu = open_menus(_menu_holding(action))
    _hover_row_until_tooltip(menu, action)
    assert row_tooltips.shown == [
        (wrapped_text_tooltip(tip), menu, menu.actionGeometry(action))
    ]


def test_a_menu_row_tip_the_bar_shows_whole_gets_no_tooltip(
    window, row_tooltips, open_menus
):
    """The negative half: without it, "elided tips get a tooltip" passes for
    a filter that gives every row one."""
    _laid_out(window)
    action = window._actions["file-new"]
    tip = action.statusTip()
    assert tip and action.isEnabled()
    assert window._elide_for_status_bar(tip) == tip, "the tip really fits"
    menu = open_menus(_menu_holding(action))
    _hover_row_until_tooltip(menu, action)
    assert row_tooltips.shown == []


def test_a_greyed_menu_row_shows_its_short_tip_as_a_tooltip(
    window, row_tooltips, open_menus
):
    """Fusion will not make a disabled row current, so a greyed row sends no
    status tip and its reason never reaches the bar, however short."""
    _laid_out(window)
    action = window._actions["edit-undo"]
    assert not action.isEnabled(), "nothing to undo in a fresh window"
    tip = action.statusTip()
    assert tip == "Take back the last edit."
    assert window._elide_for_status_bar(tip) == tip, "short enough for the bar"
    menu = open_menus(_menu_holding(action))
    _hover_row_until_tooltip(menu, action)
    assert row_tooltips.shown == [
        (wrapped_text_tooltip(tip), menu, menu.actionGeometry(action))
    ]


def test_a_row_tip_that_fit_gets_its_tooltip_once_the_window_narrows(
    window, row_tooltips, open_menus
):
    """Whether a tip elides depends on the width at hover time, so it is
    decided then rather than once when the menu is built."""
    _laid_out(window, width=1600)
    file_menu = _menu_holding(window._actions["file-new"])
    action = file_menu.addAction("Probe")
    tip = _message_fitting(window, window._status_message_width())
    action.setStatusTip(tip)
    menu = open_menus(file_menu)
    _hover_row_until_tooltip(menu, action)
    assert row_tooltips.shown == []

    window.resize(700, 800)
    QApplication.processEvents()
    assert window._elide_for_status_bar(tip) != tip
    _hover_row_until_tooltip(menu, action)
    assert [shown[0] for shown in row_tooltips.shown] == [wrapped_text_tooltip(tip)]


def test_a_row_tooltip_reads_the_rows_tip_as_it_is_now(
    window, row_tooltips, open_menus
):
    """A refusal reason is rewritten as the document changes, so the tooltip
    reads the action, not whatever the bar showed last."""
    _laid_out(window)
    action = window._actions["edit-undo"]
    menu = open_menus(_menu_holding(action))
    action.setStatusTip("Rewritten after the menu opened.")
    _hover_row_until_tooltip(menu, action)
    assert [shown[0] for shown in row_tooltips.shown] == [
        wrapped_text_tooltip("Rewritten after the menu opened.")
    ]


def _menus_under(container):
    for action in container.actions():
        submenu = action.menu()
        if isinstance(submenu, QMenu):
            yield submenu
            yield from _menus_under(submenu)


def _row_tips_hooked(menu) -> bool:
    return bool(menu.property(main_window.ROW_TIP_TOOLTIPS_PROPERTY))


def test_every_menu_bar_menu_is_hooked_for_row_tooltips(window):
    """Eagerly, so a menu whose rows are all greyed, which never sends a tip,
    is covered as well."""
    menus = list(_menus_under(window.menuBar()))
    assert len(menus) > len(ALL_MENUS), "submenus are walked too"
    assert [menu.title() for menu in menus if not _row_tips_hooked(menu)] == []


def test_menus_added_after_construction_are_hooked_for_row_tooltips(window):
    """A submenu built when its parent opens, and the Addons menu inserted
    into the bar on its first row, arrive after construction's walk."""
    file_menu = _menu_holding(window._actions["file-new"])
    built = []
    file_menu.aboutToShow.connect(lambda: built.append(file_menu.addMenu("Built")))
    file_menu.aboutToShow.emit()
    assert _row_tips_hooked(built[0])

    window.add_addon_menu_action("test", "example", "Example", "Test", lambda: None)
    assert window._addon_menu is not None
    assert _row_tips_hooked(window._addon_menu)

    owns_its_tooltips = QMenu("Own tooltips", file_menu)
    owns_its_tooltips.setToolTipsVisible(True)
    beneath_it = owns_its_tooltips.addMenu("Beneath")
    file_menu.addMenu(owns_its_tooltips)
    assert not _row_tips_hooked(owns_its_tooltips)
    assert _row_tips_hooked(beneath_it), "its submenus are still walked"

    # `setMenu` on a row already in a hooked menu sends ActionChanged, not Added.
    row = file_menu.addAction("Later submenu")
    attached = QMenu("Attached", file_menu)
    row.setMenu(attached)
    assert _row_tips_hooked(attached)


def test_a_tooltip_over_a_menu_separator_shows_nothing(
    window, row_tooltips, open_menus
):
    _laid_out(window)
    edit_menu = _menu_holding(window._actions["edit-undo"])
    separator = next(action for action in edit_menu.actions() if action.isSeparator())
    # A tip that would elide, so only the separator check can stop the tooltip.
    separator.setStatusTip("x" * 400)
    menu = open_menus(edit_menu)
    _hover_row_until_tooltip(menu, separator)
    assert row_tooltips.shown == []


def test_a_wrapped_tooltip_shows_markup_as_typed():
    assert "&lt;b&gt;" in wrapped_text_tooltip("<b>x</b>")
    assert wrapped_text_tooltip("") == ""


def test_a_message_shown_before_the_first_layout_is_elided_against_the_real_width(
    window, tmp_path
):
    """A file opened straight after `show()`, as a command-line open is,
    reports its warning before the status bar has been laid out, so the
    width read then is stale and the ellipsis landed under the readouts."""
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    ihdr = png_fixtures.build_ihdr(2, 2, 8, 6)
    idat_body = png_fixtures.build_png(2, 2, 8, 6, pixels)
    idat_chunk = png_chunks.read_chunks(idat_body)[1]
    path = tmp_path / "bad_crc.png"
    path.write_bytes(
        png_fixtures.PNG_SIGNATURE
        + png_fixtures.raw_chunk("IHDR", ihdr)
        + png_fixtures.raw_chunk_bad_crc("grAb", build_grab(1, 2))
        + png_fixtures.raw_chunk("IDAT", idat_chunk.data)
        + png_fixtures.raw_chunk("IEND", b"")
    )
    window.resize(834, 757)
    window.show()
    assert window.load_path(path)
    stale = window._status_message_width()
    QApplication.processEvents()
    assert window._status_message_width() != stale, "the layout never moved"
    shown = window.statusBar().currentMessage()
    assert shown == window._elide_for_status_bar(window.status_message)
    assert shown.endswith("…")


def _layout_minimum_width(widget) -> int:
    """The width a layout will not squeeze `widget` below: its explicit
    minimum where one is set, else its hint. The RGB/HSV button is the case
    that tells the two apart, fixed at a width under its own hint."""
    return widget.minimumWidth() or widget.minimumSizeHint().width()


@pytest.mark.parametrize("aspect", [None, Fraction(4, 15)], ids=["square", "widest-aspect"])
def test_the_status_readouts_never_overlap_at_the_minimum_window_width(qapp, aspect):
    """**The window's minimum width used to ignore the status bar entirely**, so
    it narrowed to what the docks needed while the readouts needed far more,
    and below that they painted over one another: `RGB` stamped on the
    colour, the zoom percentage struck through by the slider.

    Asked for at 300px, which no window can honour, so what is measured is
    whatever minimum the window settles at. Themed first, since the readouts'
    widths are font advances. Also with the widest pixel aspect suffix the
    zoom readout can carry, a custom 4/15's `(3.75 wide)`."""
    apply_theme(qapp)
    window = MainWindow()
    try:
        if aspect is not None:
            window.set_pixel_aspect_choice(aspect)
            window.set_aspect_corrected_view(True)
        window.resize(300, 800)
        window.show()
        QApplication.processEvents()
        _assert_readouts_fit_beside_a_message(window)
    finally:
        window.close()
        window.deleteLater()


def _assert_readouts_fit_beside_a_message(window):
    readouts = window._permanent_status_widgets
    for index, first in enumerate(readouts):
        assert first.width() >= _layout_minimum_width(first), first.toolTip()
        # A label narrower than its text clips it: the failure a readout
        # outgrowing its minimum shows, with no overlap anywhere.
        if isinstance(first, QLabel):
            assert first.width() >= first.sizeHint().width(), first.text()
        for second in readouts[index + 1 :]:
            assert not first.geometry().intersects(second.geometry()), (
                first.toolTip(),
                second.toolTip(),
            )
    assert window._status_message_width() >= STATUS_MESSAGE_FLOOR


def test_the_minimum_width_follows_an_image_larger_than_new_image_makes(qapp):
    """A loaded file can exceed the 10000px New Image limit the readouts are
    sized for. Its last pixel's position, `10000, 1000`, is a digit wider than
    `9999, 9999`, which used to take that digit out of the message floor."""
    apply_theme(qapp)
    window = MainWindow()
    try:
        entries = np.array([[0, 0, 0, 255]], dtype=np.uint8)
        document = Document(
            size=Size(10001, 1001),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=np.zeros((1001, 10001), dtype=np.uint8))],
            palette=Palette(entries=entries),
        )
        window._adopt_document(document, None)
        window.resize(300, 800)
        window.show()
        QApplication.processEvents()
        window._on_cursor_moved(10000, 1000, True)
        QApplication.processEvents()
        assert window._position_label.text() == "10000, 1000"
        _assert_readouts_fit_beside_a_message(window)
    finally:
        window.close()
        window.deleteLater()


def test_each_status_readout_holds_its_widest_text_with_no_slack(qapp):
    """Wide enough for the longest text each readout can show, and not much
    wider, since every spare pixel here is taken from the message.

    The worst cases are written out rather than taken from the window's own
    sizing: the largest image New Image makes, the last pixel of it, the
    widest step on the zoom ladder, and the wider of the two colour forms."""
    from PyQt5.QtGui import QFontMetrics

    apply_theme(qapp)
    window = MainWindow()
    try:
        _laid_out(window)

        def advance(label, text):
            return QFontMetrics(label.font()).horizontalAdvance(text)

        zoom = window._zoom_label
        colour = window._colour_label
        cases = (
            (window._size_label, "10000 x 10000"),
            (window._position_label, "9999, 9999"),
            (
                zoom,
                max(
                    (MainWindow._format_zoom(scale) for scale in ZOOM_STEPS),
                    key=lambda text: advance(zoom, text),
                ),
            ),
            (
                colour,
                max(
                    ("359°, 100%, 100%  255", "255, 255, 255  255"),
                    key=lambda text: advance(colour, text),
                ),
            ),
        )
        for label, text in cases:
            needed = advance(label, text)
            assert needed <= label.width() <= needed + 8, (text, label.width())
    finally:
        window.close()
        window.deleteLater()


# ----------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------


def test_every_panel_is_docked_and_named(window):
    """Every dock needs an object name: `saveState` skips any without one,
    warning to stderr where nobody reads it."""
    docks = window.findChildren(QDockWidget)
    assert len(docks) == 8
    names = sorted(dock.objectName() for dock in docks)
    assert names == sorted(
        [
            COLOUR_DOCK_OBJECT_NAME,
            HISTORY_PANEL_OBJECT_NAME,
            LAYERS_PANEL_OBJECT_NAME,
            TOOLS_PANEL_OBJECT_NAME,
            COLOUR_WHEEL_OBJECT_NAME,
            PALETTE_PREVIEW_OBJECT_NAME,
            SPRITE_CHECK_OBJECT_NAME,
            REFERENCE_OBJECT_NAME,
        ]
    )
    assert all(name for name in names)
    assert [dock.objectName() for dock in window.panels] == [
        TOOLS_PANEL_OBJECT_NAME,
        COLOUR_DOCK_OBJECT_NAME,
        HISTORY_PANEL_OBJECT_NAME,
        LAYERS_PANEL_OBJECT_NAME,
        COLOUR_WHEEL_OBJECT_NAME,
        PALETTE_PREVIEW_OBJECT_NAME,
        SPRITE_CHECK_OBJECT_NAME,
        REFERENCE_OBJECT_NAME,
    ]


def test_the_window_still_fits_inside_its_own_default_size(qapp):
    """Three docks stacked in one column is how a window ends up unable to
    open at the size it asks for.

    Measured, and it very nearly happened: the Tools panel as a single column
    of eight buttons put the minimum at 854px against a 750px default, so the
    window would have opened taller than requested and refused to be dragged
    back. Two columns took it to 730.

    **It happened for real when the Tools dock reached nine tools**, at 757px
    against that same 750px default. This test caught it, which is what it is
    for; the decision taken was to open at 800px rather than to squeeze the
    grid into three columns, and the current minimum is 757px.

    **The theme is applied here, and the window built afterwards.** Every
    height in this program is a multiple of the font, and `apply_theme` takes a
    point off it, so an unthemed window measures 766px and a themed one 730.
    `daubed/app.py` always themes before building, so the themed number is the
    real one; without this line the test measured whichever state a previously
    run module happened to leave on the session-wide QApplication, and passed
    only because `test_chrome_density.py` sorts earlier. Running this file on
    its own failed.
    """
    apply_theme(qapp)
    window = MainWindow()
    try:
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


def test_the_window_still_fits_with_large_tool_icons_and_pan_and_zoom(qapp):
    """Guards the fit with the Tools dock's four-column floor at its widest
    (Large icons, bar reserved). Measured 2026-12-01: the Colours dock still
    sets the left column, so this passes with or without the floor."""
    from daubed.ui.settings import TOOL_ICON_SIZES

    apply_theme(qapp)
    window = MainWindow()
    try:
        window.set_tool_icon_size(max(TOOL_ICON_SIZES))
        window.set_show_view_tools(True)
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


def test_the_window_still_fits_at_the_maximum_thumbnail_size(qapp):
    """A measurement taken before the dialog row was written: at
    `MAX_THUMBNAIL_BOX` the strip is 156px, landing the window minimum at
    794px against the 800px default, 6px of headroom. This is a measurement
    first and a regression test second: no revert is meaningful against it,
    since nothing before the thumbnail-size setting could call
    `set_document_thumbnail_size` at all.
    """
    apply_theme(qapp)
    window = MainWindow()
    try:
        window.set_document_thumbnail_size(MAX_THUMBNAIL_BOX)
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


def test_the_window_still_fits_at_the_maximum_thumbnail_size_with_an_extra_tool(
    qapp, register_addon_tool
):
    """An eleventh tool row used to push the window's minimum past its 800px
    default (825px, measured, at the maximum thumbnail size), whether or not
    the eleventh tool was spray. The Tools dock's scroll area
    (`tools_panel.py`) is what removes that dependence on tool count
    entirely, so this pins the independence directly with a registered addon
    row rather than waiting for an eleventh shipped tool.
    """
    register_addon_tool()
    apply_theme(qapp)
    window = MainWindow()
    try:
        window.set_document_thumbnail_size(MAX_THUMBNAIL_BOX)
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


#: No document is the smallest Colours floor now the stack's follows the shown
#: page, so the window-fits tests also open an RGBA one, the largest.
FITS_DOCUMENTS = pytest.mark.parametrize("rgba", [False, True], ids=["none", "rgba"])


@FITS_DOCUMENTS
@pytest.mark.parametrize("rows", [1, 2, 8])
def test_the_window_still_fits_with_a_full_favourites_strip(
    qapp, register_addon_tool, rows, rgba
):
    """The favourites strip shares the left column with the Tools dock and the
    palette grid. Its row preference is its floor, so each row above the
    default costs the window at most one row of minimum height, and however
    many colours it holds costs nothing. The default still fits, measured at
    the maximum thumbnail size and the largest tool icons with an addon tool
    and an RGBA document: 773px offscreen at two rows against the 800px
    default. Eight rows measured 863px there, accepted as the price of a
    strip that shows what it was asked for.

    Shown, so the minimum is the laid-out one: a never-shown window's hint
    is stale and passed even with the preference turned into a minimum.
    """
    register_addon_tool()
    apply_theme(qapp)
    window = MainWindow()
    try:
        window.set_document_thumbnail_size(MAX_THUMBNAIL_BOX)
        window.set_tool_icon_size(max(TOOL_ICON_SIZES))
        if rgba:
            window._adopt_document(_rgba_document(), None, append=True)
        window.show()
        qapp.processEvents()
        assert window.favourite_rows == DEFAULT_FAVOURITE_ROWS
        _assert_fits(window)
        baseline = window.minimumSizeHint().height()
        area = window.colour_dock.favourites_scroll
        extra = area.rows_height(rows) - area.rows_height(DEFAULT_FAVOURITE_ROWS)
        window.set_favourite_rows(rows)
        window.colour_dock.set_favourites(
            FavouriteColours(tuple((i, 40, 80, 255) for i in range(CAPACITY)))
        )
        qapp.processEvents()
        assert window.minimumSizeHint().height() <= baseline + max(0, extra)
    finally:
        window.close()
        window.deleteLater()


# Control: drop the `max_edge` clamp in `FavouritesStrip.edge_for`; one column's
# single row is the whole dock width tall (847px measured on xcb).
@FITS_DOCUMENTS
def test_one_or_two_favourite_columns_cost_no_more_than_eight_default_rows(qapp, rgba):
    def settle():
        for _ in range(3):
            qapp.processEvents()

    apply_theme(qapp)
    window = MainWindow()
    try:
        if rgba:
            window._adopt_document(_rgba_document(), None, append=True)
        window.show()
        settle()
        window.set_favourite_rows(8)
        settle()
        eight_rows = window.minimumSizeHint().height()
        window.set_favourite_rows(DEFAULT_FAVOURITE_ROWS)
        for columns in (1, 2):
            window.set_favourite_columns(columns)
            settle()
            assert window.minimumSizeHint().height() <= eight_rows, columns
    finally:
        window.close()
        window.deleteLater()


@FITS_DOCUMENTS
@pytest.mark.parametrize("size", TOOL_ICON_SIZES)
def test_the_window_still_fits_at_every_tool_icon_size(qapp, size, rgba):
    """The preference can only ever make the Tools dock bigger, and the dock
    is one of three stacked in a column, which is how this window has twice
    ended up unable to open at the size it asks for. Pinned at all three
    steps rather than at the default alone: the default is the one step a
    test that forgot to parametrize would still pass on.
    """
    apply_theme(qapp)
    window = MainWindow()
    try:
        window.set_tool_icon_size(size)
        window.set_document_thumbnail_size(MAX_THUMBNAIL_BOX)
        if rgba:
            window._adopt_document(_rgba_document(), None, append=True)
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("size", TOOL_ICON_SIZES)
def test_the_tools_panel_scroll_bar_is_inert_at_the_default_window_size(qapp, size):
    """The bar exists for a squeezed window, not for ordinary use: at the
    size the window actually opens at it has nothing to scroll, at any icon
    size, now the buttons flow to the dock's width.

    Revert: drop the first-show re-split of the left column, and Qt's first
    split (Colours at its stale pre-show minimum) leaves 7px to scroll at 32.
    Drop only its largest-icon reserve, and 2px at 32 with 23 tools.
    """
    apply_theme(qapp)
    window = MainWindow()
    window.show()
    qapp.processEvents()
    try:
        window.set_tool_icon_size(size)
        # The scroll range trails the regrown grid by a pass.
        for _ in range(3):
            qapp.processEvents()
        assert window.size().width() == DEFAULT_WINDOW_SIZE[0]
        assert window.tools_panel.widget().verticalScrollBar().maximum() == 0
    finally:
        window.close()
        window.deleteLater()


def test_a_fresh_window_opened_short_leaves_the_tools_panel_nothing_to_scroll(qapp):
    """Opened at its minimum height with no saved layout, the left column is
    split by the two docks' hints, not by Colours' stale pre-show minimum.

    Revert: drop the first-show re-split, and Tools sits at its floor with
    about 60px to scroll at the default icon size.
    """
    apply_theme(qapp)
    window = MainWindow()
    window.resize(DEFAULT_WINDOW_SIZE[0], 1)
    window.show()
    for _ in range(3):
        qapp.processEvents()
    try:
        assert window.height() < DEFAULT_WINDOW_SIZE[1]
        assert window.tools_panel.widget().verticalScrollBar().maximum() == 0
    finally:
        window.close()
        window.deleteLater()


def test_a_restored_layout_keeps_its_left_column_split(qapp, settings):
    """The first-show re-split is for a default layout only: a saved split is
    the user's, so a short Tools dock comes back short."""
    from tests.qt_teardown import dispose

    apply_theme(qapp)
    first = MainWindow(settings=settings)
    first.show()
    qapp.processEvents()
    column = first.tools_panel.height() + first.colour_dock.height()
    short = first.tools_panel.minimumSizeHint().height() + 10
    first.resizeDocks(
        [first.tools_panel, first.colour_dock], [short, column - short], Qt.Vertical
    )
    qapp.processEvents()
    saved = first.tools_panel.height()
    assert saved < column // 3
    assert settings.save_window(first)
    dispose(qapp, first)

    second = MainWindow(settings=settings)
    second.show()
    qapp.processEvents()
    try:
        assert second.tools_panel.height() == saved
    finally:
        dispose(qapp, second)


def test_reset_panel_layout_leaves_the_tools_panel_nothing_to_scroll(qapp, settings):
    """Through settings on purpose: with them, the default layout is taken
    after a layout pass, so it holds Qt's first split at Colours' stale
    pre-show minimum, which a plain `MainWindow()` never records.

    Revert: drop the re-split from Reset Panel Layout, and 7px to scroll.
    """
    from tests.qt_teardown import dispose

    apply_theme(qapp)
    window = MainWindow(settings=settings)
    window.show()
    qapp.processEvents()
    try:
        window.set_tool_icon_size(32)
        qapp.processEvents()
        window._actions["view-reset-panels"].trigger()
        for _ in range(3):
            qapp.processEvents()
        assert window.tools_panel.widget().verticalScrollBar().maximum() == 0
    finally:
        dispose(qapp, window)


def test_the_tools_height_keeper_starts_from_the_resplit_column(qapp):
    """The keeper records the re-split Tools height as its target, so a
    squeeze and regrow returns Tools there rather than to Qt's first split.

    Revert: skip the posted-layout flush before the re-split, and the keeper
    reads Colours' stale height in the same column, so the regrow lands short.
    """
    apply_theme(qapp)
    window = MainWindow()
    window.show()
    qapp.processEvents()
    try:
        keeper = window._tools_height_keeper
        opened = window.tools_panel.height()
        assert keeper.target == opened
        window.resize(window.width(), 1)
        qapp.processEvents()
        window.resize(*DEFAULT_WINDOW_SIZE)
        qapp.processEvents()
        assert window.tools_panel.height() == opened
    finally:
        window.close()
        window.deleteLater()


def test_widening_then_narrowing_the_tools_dock_keeps_its_floor_and_its_squares_apart(qapp):
    """The window path of the fill-width grid: the dock's own splitter drag
    (`resizeDocks`) out and back leaves its minimum where it was, the dock
    back at its width, and no two squares overlapping at any step.

    Revert: wrap the flow at twice the width it has (squares spill past the
    viewport), or step each square less than its own width (they overlap).
    The floor half is a guard: the dock's minimum comes from its scroll area,
    so a flow hint reading back its own width stays latent here.
    """
    apply_theme(qapp)
    window = MainWindow()
    window.show()
    qapp.processEvents()
    try:
        dock = window.tools_panel
        start = dock.width()
        floor = dock.minimumSizeHint().width()
        viewport = dock.widget().viewport()
        body = dock.widget().widget().layout()
        widths = []
        for width in (start + 240, start + 90, start):
            window.resizeDocks([dock], [width], Qt.Horizontal)
            qapp.processEvents()
            widths.append(dock.width())
            # What an icon or theme change does: drop the body's cached hints.
            body.invalidate()
            body.activate()
            assert dock.minimumSizeHint().width() == floor
            squares = [button.geometry() for button in dock.buttons.values()]
            for n, one in enumerate(squares):
                assert one.right() < viewport.width()
                assert not any(one.intersects(other) for other in squares[n + 1 :])
        assert widths[0] > widths[1] > widths[2] == start
    finally:
        window.close()
        window.deleteLater()


def test_the_tools_panel_scrolls_at_most_the_addon_row_at_the_default_size(
    qapp, register_addon_tool
):
    """An addon that starts a new grid row may be the row that scrolls, which is
    the scroll area doing its job; any more means the shipped rows overflow."""
    register_addon_tool()
    apply_theme(qapp)
    window = MainWindow()
    window.show()
    try:
        tops = sorted({button.y() for button in window.tools_panel.buttons.values()})
        pitch = tops[1] - tops[0]
        assert pitch > 0
        assert window.tools_panel.widget().verticalScrollBar().maximum() <= pitch
    finally:
        window.close()
        window.deleteLater()


def test_the_window_still_fits_at_the_largest_layer_thumbnail(qapp):
    """Both thumbnail sizes at their maximum. A list's minimum ignores its
    items, so larger layer rows should not move the window's floor; this pins
    that rather than assuming it."""
    apply_theme(qapp)
    window = MainWindow()
    try:
        window.set_document_thumbnail_size(MAX_THUMBNAIL_BOX)
        window.set_layer_thumbnail_size(MAX_LAYER_THUMBNAIL_BOX)
        window._adopt_document(_indexed_document(8), None)
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


def test_the_window_still_fits_with_the_rulers_shown(qapp):
    """The rulers take their depth out of the canvas, the central widget, so
    they can only raise the window's floor through the canvas's own minimum."""
    apply_theme(qapp)
    window = MainWindow()
    try:
        window.set_document_thumbnail_size(MAX_THUMBNAIL_BOX)
        window.set_show_rulers(True)
        assert window.canvas.rulers_enabled
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


def test_the_window_still_fits_with_the_frame_row_shown(qapp):
    """The frame row sits in the Layers dock, which shares its column, so it
    can only raise the window's floor. Largest thumbnails too, the worst case."""
    from daubed.core.layer import FrameInfo

    apply_theme(qapp)
    window = MainWindow()
    try:
        window.set_layer_thumbnail_size(MAX_LAYER_THUMBNAIL_BOX)
        document = _indexed_document(8)
        for layer in document.layers:
            layer.frame = FrameInfo(100)
        window._adopt_document(document, None)
        assert window.canvas.frame_view_enabled
        assert not window.layers_panel.frame_row.isHidden()
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


def test_turning_frame_view_on_widens_the_layers_dock_to_show_the_row_whole(qapp):
    """The user's path: the window already showing at its default size, then
    Frame View turned on. The dock column has to grow to the row's floor,
    the position and Play have to show whole, and the window still fits.
    Turning it off lowers the floor again; the column keeps its width until
    dragged, which is Qt's ordinary behaviour for a dock."""
    from PyQt5.QtGui import QFontMetricsF

    from daubed.core.layer import FrameInfo

    apply_theme(qapp)
    window = MainWindow()
    try:
        window.resize(*DEFAULT_WINDOW_SIZE)
        window.show()
        document = _indexed_document(4)
        for layer in document.layers:
            layer.frame = FrameInfo(100)
        window._adopt_document(document, None)
        action = window._actions["view-frames"]
        action.setChecked(False)
        qapp.processEvents()
        panel = window.layers_panel
        floor_off = panel.minimumSizeHint().width()

        action.setChecked(True)
        qapp.processEvents()
        floor_on = panel.minimumSizeHint().width()
        assert floor_on > floor_off
        assert panel.width() >= floor_on
        label = panel.frame_label
        width = label.contentsRect().width()
        assert label.text() == "1 / 4"
        assert width >= QFontMetricsF(label.font(), label).horizontalAdvance("1 / 4")
        assert label.fontMetrics().elidedText("1 / 4", Qt.ElideRight, width) == "1 / 4"
        assert panel.play_button.isVisible()
        assert panel.frame_row.rect().contains(panel.play_button.geometry())
        _assert_fits(window)

        action.setChecked(False)
        qapp.processEvents()
        assert panel.minimumSizeHint().width() == floor_off
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


def _assert_current_layer_row_in_view(window) -> None:
    listing = window.layers_panel.list
    rect = listing.visualItemRect(listing.currentItem())
    viewport = listing.viewport().rect()
    assert viewport.contains(rect), f"{rect} is not inside {viewport}"


def _open_in_a_shown_window(qapp, document) -> MainWindow:
    """The user's path: the window already showing at its default size, then
    a document arriving. The bottom layer is current, so its row is last."""
    apply_theme(qapp)
    window = MainWindow()
    window.resize(*DEFAULT_WINDOW_SIZE)
    window.show()
    qapp.processEvents()
    window._adopt_document(document, None)
    qapp.processEvents()
    listing = window.layers_panel.list
    assert listing.currentRow() == listing.count() - 1
    assert listing.verticalScrollBar().maximum() > 0
    return window


def _rgba_layers_document(layers: int = 12) -> Document:
    pixels = np.zeros((3, 4, 4), dtype=np.uint8)
    return Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels.copy(), name=f"Layer {n}") for n in range(layers)],
    )


@pytest.mark.parametrize("animated", [False, True], ids=["still", "animated"])
def test_an_indexed_image_opens_with_its_current_layer_row_in_view(qapp, animated):
    """The indexed note appears after the list scrolls to the current row, so
    the list shrinks under that row; an animation's frame row takes more. A
    truecolour image goes first because it hides the note, where the empty
    state's one-line note is as tall as the indexed one."""
    from daubed.core.layer import FrameInfo

    document = _indexed_document(12)
    if animated:
        for layer in document.layers:
            layer.frame = FrameInfo(100)
    window = _open_in_a_shown_window(qapp, _rgba_layers_document())
    try:
        listing = window.layers_panel.list
        before = listing.viewport().height()
        window._adopt_document(document, None)
        qapp.processEvents()
        assert listing.currentRow() == listing.count() - 1
        assert listing.viewport().height() < before
        _assert_current_layer_row_in_view(window)
    finally:
        window.close()
        window.deleteLater()


def test_shrinking_the_layers_dock_keeps_a_truecolour_current_row_in_view(qapp):
    """A truecolour image shows no note, so nothing shrinks the list on open;
    a dock resize afterwards does, and the row has to follow."""
    document = _rgba_layers_document()
    window = _open_in_a_shown_window(qapp, document)
    try:
        _assert_current_layer_row_in_view(window)
        panel = window.layers_panel
        before = panel.list.viewport().height()
        window.resizeDocks([panel], [panel.height() - 60], Qt.Vertical)
        qapp.processEvents()
        assert panel.list.viewport().height() < before
        _assert_current_layer_row_in_view(window)
    finally:
        window.close()
        window.deleteLater()


def _layer_icon_centre(window, row: int) -> int:
    item = window.layers_panel.list.item(row)
    assert not item.icon().isNull()
    box = window.layers_panel.thumbnail_box
    image = item.icon().pixmap(box, box).toImage()
    return image.pixel(image.width() // 2, image.height() // 2)


def test_a_committed_stroke_updates_the_layer_thumbnail(window):
    """A stroke reaches `_refresh_title` but not the panel's rebuild, so the
    in-place sync there is the only thing that moves the thumbnail."""
    green = 0xFF00FF00
    document = _indexed_document()
    window._adopt_document(document, None)
    assert _layer_icon_centre(window, 0) != green
    layer = document.active_layer
    before = layer.clone_content()
    layer.pixels[...] = 2  # green in `_indexed_document`'s palette
    layer.touch()
    commands.record_snapshot(document, before, 0, description="Pencil")

    window._after_stroke()

    assert _layer_icon_centre(window, 0) == green


def _layer_icon_bytes(window, row: int) -> bytes:
    item = window.layers_panel.list.item(row)
    box = window.layers_panel.thumbnail_box
    image = item.icon().pixmap(box, box).toImage()
    return bytes(image.bits().asstring(image.byteCount()))


def test_the_layer_thumbnail_follows_a_real_stroke_on_release_and_each_undo_step(
    window, qapp
):
    """Mid-drag the thumbnail stays as it was: it moves on release, then with
    each undo and redo. Driven through the canvas's own mouse handlers."""
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    window._adopt_document(_indexed_document(), None)
    window.select_tool("pencil")
    window.palette_panel.strip.set_selected(2)
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    before = _layer_icon_bytes(window, 0)

    def event(kind, point, button, buttons):
        at = QPointF(canvas.mapFromScene(QPointF(*point)))
        return QMouseEvent(kind, at, button, buttons, Qt.NoModifier)

    canvas.mousePressEvent(event(QEvent.MouseButtonPress, (0, 0), Qt.LeftButton, Qt.LeftButton))
    try:
        for point in ((3, 2), (7, 5)):
            canvas.mouseMoveEvent(event(QEvent.MouseMove, point, Qt.NoButton, Qt.LeftButton))
            qapp.processEvents()
        assert window.document.layers[0].pixels[2, 3] == 2, "the drag paints"
        assert _layer_icon_bytes(window, 0) == before
    finally:
        canvas.mouseReleaseEvent(
            event(QEvent.MouseButtonRelease, (7, 5), Qt.LeftButton, Qt.NoButton)
        )
    painted = _layer_icon_bytes(window, 0)
    assert painted != before

    window.undo()
    assert _layer_icon_bytes(window, 0) == before
    window.redo()
    assert _layer_icon_bytes(window, 0) == painted


def test_a_menu_visibility_toggle_survives_the_thumbnail_sync(window):
    """`_after_layer_change` refreshes the title, and with it the thumbnails,
    before it rebuilds the panel, so the sync meets a row still showing the
    old visibility. Its icon write must not read that row back as an edit."""
    window._adopt_document(_indexed_document(2), None)
    document = window.document

    window.toggle_layer_visibility()

    assert document.active_layer.visible is False
    assert [item.description for item in document.history.undo_items()] == [
        "Layer Visibility"
    ]
    row = window.layers_panel._row_for(document.active_index)
    assert window.layers_panel.list.item(row).checkState() == Qt.Unchecked


def test_the_layers_dock_fits_a_readable_name_beside_the_largest_thumbnail(
    window, qapp
):
    """At the default window size and the 64px cap, a 14-character layer name
    shows whole beside the padlock. The padlock's 22px slot comes out of the
    name, so the dock was widened to pay for it rather than the name shrinking.
    Measured against the row's real text rect beside that slot, so it tracks
    the checkbox, frame, padlock and spacing rather than a width constant. Twelve
    layers, so the list scrolls: its scroll bar takes width from every row."""
    from PyQt5.QtGui import QFontMetrics
    from PyQt5.QtWidgets import QStyle, QStyleOptionViewItem

    from daubed.ui.layers_panel import MAX_THUMBNAIL_BOX, lock_slot

    window.resize(*DEFAULT_WINDOW_SIZE)
    window.show()
    document = _rgba_document()
    for n in range(11):
        commands.add_layer(document, document.blank_layer(name=f"Extra {n}"))
    window._adopt_document(document, None)
    panel = window.layers_panel
    panel.set_thumbnail_box(MAX_THUMBNAIL_BOX)
    qapp.processEvents()

    listing = panel.list
    item = listing.item(0)
    option = QStyleOptionViewItem(listing.viewOptions())
    row = listing.visualItemRect(item)
    # The name is drawn beside the padlock's slot, not under it.
    option.rect = row.adjusted(0, 0, -lock_slot(row, listing.style(), listing).width(), 0)
    listing.itemDelegate().initStyleOption(option, listing.indexFromItem(item))
    text = listing.style().subElementRect(QStyle.SE_ItemViewItemText, option, listing)
    assert listing.verticalScrollBar().isVisible()
    needed = QFontMetrics(listing.font()).horizontalAdvance("Shadow outline")
    assert text.width() >= needed


def _assert_fits(window) -> None:
    for minimum in (window.minimumSizeHint(), window.minimumSize()):
        assert minimum.width() <= DEFAULT_WINDOW_SIZE[0]
        assert minimum.height() <= DEFAULT_WINDOW_SIZE[1]


def _grab_pixels(widget) -> np.ndarray:
    """`widget.grab()` as an (h, w, 3) uint8 array, the same shape
    `tools/chrome_density.py`'s own `grab_pixels` produces for a whole window,
    scoped down to one widget here."""
    image = widget.grab().toImage().convertToFormat(QImage.Format_RGB888)
    width, height = image.width(), image.height()
    stride = image.bytesPerLine()
    buffer = image.bits()
    buffer.setsize(stride * height)
    flat = np.frombuffer(buffer, dtype=np.uint8).reshape(height, stride)
    return flat[:, : width * 3].reshape(height, width, 3).copy()


def _ink_extent(widget) -> tuple[int, int]:
    """The (width, height) of the run of rows and columns carrying visible
    ink, measured independently: `ink_bands` finds runs of non-background
    rows, and the same function over the transposed pixels finds runs of
    non-background columns."""
    from tools.chrome_density import ink_bands

    pixels = _grab_pixels(widget)
    row_bands = ink_bands(pixels)
    column_bands = ink_bands(pixels.transpose(1, 0, 2))
    assert row_bands and column_bands, "no ink at all - the widget never actually repainted"
    height = max(b[1] for b in row_bands) - min(b[0] for b in row_bands)
    width = max(b[1] for b in column_bands) - min(b[0] for b in column_bands)
    return width, height


def test_a_thumbnail_size_change_actually_repaints_the_visible_strip(
    window, square_sample_png
):
    """**Named control 5.** This repo has already shipped a green-and-broken
    version of exactly this shape: a rebuild that could not work as first
    designed, because re-added widgets on a visible toolbar have had no
    layout pass and painted no ink at all. So this does not assert on
    `strip.height()` - a widget can report the geometry it was told to adopt
    while the pixels actually on screen stay stale. It grabs the shown
    strip's own canvas and measures the ink bounding box instead.

    **Both axes, not just height.** `_StripCanvas.setMinimumHeight` makes Qt
    enforce the widget's own height at the next layout pass regardless of
    whether `DocumentStrip.set_thumbnail_box` calls `_content.adjustSize()`,
    so a height-only check cannot fail here even with `adjustSize()` dropped:
    verified by reverting it and watching the height check alone stay green.
    Width has no such automatic floor - nothing but `adjustSize()`
    (`sizeHint()`'s width also grows with the box) ever grows the canvas
    wider, so a dropped call leaves the widget's actual on-screen width
    stuck at whatever it was, clipping the larger box's own thumbnail. That
    is the axis this control can actually catch.

    The source document is square and opaque, so its composited thumbnail
    fills its box exactly with no `KeepAspectRatio` letterboxing to account
    for in the pixel count.
    """
    window.load_path(square_sample_png)
    _laid_out(window)

    window.set_document_thumbnail_size(MIN_THUMBNAIL_BOX)
    QApplication.processEvents()
    small_width, small_height = _ink_extent(window.document_strip._content)

    window.set_document_thumbnail_size(MAX_THUMBNAIL_BOX)
    QApplication.processEvents()
    large_width, large_height = _ink_extent(window.document_strip._content)

    assert large_width > small_width and large_height > small_height, (
        f"ink extent went from {small_width}x{small_height}px at the "
        f"minimum box to {large_width}x{large_height}px at the maximum - "
        "the strip did not actually repaint at the new size"
    )
    # Tied to the box itself, not just "grew relative to the minimum": a
    # widget whose height is enforced by `setMinimumHeight` but whose width
    # is not (nothing else grows it) can still report a *taller* canvas while
    # clipping the wider box's own thumbnail to the old, narrower width. A
    # small margin covers the 1px border either side of the cell.
    assert large_width >= MAX_THUMBNAIL_BOX - 4, (
        f"ink width is {large_width}px at the {MAX_THUMBNAIL_BOX}px box - "
        "the canvas did not actually grow wide enough to show it uncropped"
    )
    assert large_height >= MAX_THUMBNAIL_BOX - 4, (
        f"ink height is {large_height}px at the {MAX_THUMBNAIL_BOX}px box - "
        "the canvas did not actually grow tall enough to show it uncropped"
    )


def test_every_dock_and_toolbar_object_name_is_unique(window):
    """Two children sharing a name make a restored layout ambiguous, and Qt
    resolves the ambiguity silently rather than complaining."""
    names = [w.objectName() for w in window.findChildren((QDockWidget, QToolBar))]
    assert len(names) == len(set(names))
    assert all(names)


def test_the_panels_follow_the_document_through_open_close_reopen(
    window, sample_png, tmp_path
):
    """The window owns the document; the panels receive it. Open, replace,
    close, reopen: the path where a panel keeps the previous one.

    Both colour-dock pages are checked, not just the visible one: the dock
    feeds `document` to `palette_panel` and `colours_panel` alike regardless
    of which is showing, since callers outside the dock (the tool context, the
    eyedropper) reach into both without checking which page is current.
    """
    assert window.layers_panel.document is None
    window.load_path(sample_png)
    assert window.layers_panel.document is window.document
    assert window.palette_panel.document is window.document
    assert window.colours_panel.document is window.document

    window.close_file()
    assert window.layers_panel.document is None
    assert window.palette_panel.document is None
    assert window.colours_panel.document is None

    window.load_path(sample_png)
    assert window.layers_panel.document is window.document


@pytest.mark.parametrize("panel_name", ["layers_panel", "colour_dock"])
def test_a_panel_edit_reaches_the_canvas(window, panel_name):
    """A missed connection leaves the user looking at stale pixels.

    Asserted by disconnecting: `disconnect` raises when the pair was never
    connected, so this checks the wiring itself rather than a side effect that
    a differently-wired program could also produce. The Layers panel goes
    through the window's damage-aware slot, so an invisible Add Layer there
    does not recomposite.
    """
    panel = getattr(window, panel_name)
    slot = (
        window._invalidate_for_last_edit
        if panel_name == "layers_panel"
        else window.canvas.invalidate
    )
    panel.document_changed.disconnect(slot)
    panel.document_changed.connect(slot)


def test_a_menu_layer_edit_shows_up_in_the_panel(window, sample_png):
    """One document, two views onto it. Rebuilt from the model rather than
    mirrored, so there is no second copy of the stack to fall out of step."""
    window.load_path(sample_png)
    window.toggle_layer_visibility()
    item = window.layers_panel.list.item(0)
    assert item.checkState() == Qt.Unchecked


# ----------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------


def test_a_non_default_layout_survives_a_restart(qapp, settings):
    """**Mutated to a non-default layout before saving, and positively
    asserted after restoring.** A defaults-save-restore-assert-defaults test
    passes even when both calls are no-ops.

    Screen position is deliberately not asserted: offscreen does not preserve
    it, so an assertion here would be checking the platform plugin rather than
    the program.

    **The theme is applied first**, the same way
    `test_the_window_still_fits_inside_its_own_default_size` explains: an
    unthemed window carries a font a point larger, and a QMainWindow grows
    past a requested size to fit its dock layout. Measured once the Tools dock
    reached nine tools: unthemed, a restore to 812 came back 831; themed, it
    comes back 812 exactly. The themed one is what `daubed/app.py` always
    builds.
    """
    apply_theme(qapp)
    first = MainWindow(settings=settings)
    first.show()
    first.resize(973, 812)
    first.layers_panel.hide()
    first.colour_dock.setFloating(True)
    first.colour_dock.resize(311, 402)
    first.set_toolbar_label_mode("icons-only")
    first.close()
    first.deleteLater()

    second = MainWindow(settings=settings)
    second.show()
    try:
        assert second.width() == 973
        assert second.height() == 812
        assert second.layers_panel.isVisible() is False
        assert second.colour_dock.isFloating() is True
        assert second.colour_dock.width() == 311
        assert second.colour_dock.height() == 402
        assert second.toolbar.toolButtonStyle() == Qt.ToolButtonIconOnly
    finally:
        second.close()
        second.deleteLater()


def _panel_layout(window):
    """Area, visibility and floating state of every dock, plus the bars' visibility."""
    docks = {
        dock.objectName(): (
            window.dockWidgetArea(dock), dock.isVisible(), dock.isFloating()
        )
        for dock in window.panels
    }
    bars = {
        bar.objectName(): bar.isVisible()
        for bar in (window.toolbar, window.options_strip, window.document_strip)
    }
    return docks, bars


def test_reset_panel_layout_restores_the_defaults_and_survives_a_restart(
    qapp, settings, tmp_path
):
    """Mangled first (a dock floated, one moved, one closed, a bar hidden, the
    split dragged, the preview shown by its mode), so a reset that did nothing
    cannot pass. The mangled layout is saved before the reset, so the
    relaunch proves the reset was saved too, not just applied."""
    from PyQt5.QtCore import QSettings

    from tests.qt_teardown import dispose

    apply_theme(qapp)
    # A first launch: settings present but empty, the shape a fresh install has.
    fresh = MainWindow(
        settings=WindowSettings(
            QSettings(str(tmp_path / "fresh.ini"), QSettings.IniFormat)
        )
    )
    fresh.show()
    qapp.processEvents()
    expected = _panel_layout(fresh)
    expected_history = fresh.history_panel.height()
    dispose(qapp, fresh)

    first = MainWindow(settings=settings)
    first.show()
    qapp.processEvents()
    first.colour_dock.setFloating(True)
    first.addDockWidget(Qt.BottomDockWidgetArea, first.tools_panel)
    first.layers_panel.hide()
    first.options_strip.hide()
    first.resizeDocks([first.history_panel], [40], Qt.Vertical)
    first._light_preview_action.setChecked(True)
    qapp.processEvents()
    assert _panel_layout(first) != expected
    assert first.palette_preview_dock.isVisible()
    # Stored, so a reset that only applied the defaults would relaunch into this.
    assert settings.save_window(first)

    first._actions["view-reset-panels"].trigger()
    qapp.processEvents()
    try:
        assert _panel_layout(first) == expected
        assert abs(first.history_panel.height() - expected_history) <= 2
        # Hidden by default, and its mode goes off with it rather than sticking.
        assert first._light_preview_action.isChecked() is False
    finally:
        dispose(qapp, first)

    second = MainWindow(settings=settings)
    second.show()
    qapp.processEvents()
    try:
        assert _panel_layout(second) == expected
    finally:
        dispose(qapp, second)


def test_the_panels_default_to_opposite_sides(window):
    """The colour dock left, matching the reference and putting the colours
    nearest the hand that picks them; the right column is the stack column,
    with History joining Layers there later."""
    assert window.dockWidgetArea(window.colour_dock) == Qt.LeftDockWidgetArea
    assert window.dockWidgetArea(window.layers_panel) == Qt.RightDockWidgetArea


def test_history_takes_its_default_share_of_the_right_column(qapp, window):
    """Without the vertical request Qt splits the column by size hints, which
    gave History about 45% of it, more than the layer stack it sits above."""
    from daubed.ui.history_panel import DEFAULT_COLUMN_SHARE

    window.show()
    qapp.processEvents()
    history = window.history_panel.height()
    share = history / (history + window.layers_panel.height())
    assert abs(share - DEFAULT_COLUMN_SHARE) < 0.03


@pytest.mark.parametrize("layers_share", [None, 0.4, 0.75], ids=["default", "short", "tall"])
def test_the_right_column_keeps_its_split_across_restarts(qapp, settings, layers_share):
    from tests.qt_teardown import dispose

    apply_theme(qapp)
    first = MainWindow(settings=settings)
    first.show()
    qapp.processEvents()
    if layers_share is not None:
        total = first.layers_panel.height() + first.history_panel.height()
        layers = round(total * layers_share)
        first.resizeDocks(
            [first.layers_panel, first.history_panel], [layers, total - layers], Qt.Vertical
        )
        qapp.processEvents()
    before = (first.layers_panel.height(), first.history_panel.height())
    if layers_share is None:
        assert before[0] > before[1]
    first.close()
    dispose(qapp, first)

    for _ in range(2):
        restored = MainWindow(settings=settings)
        restored.show()
        qapp.processEvents()
        try:
            assert (restored.layers_panel.height(), restored.history_panel.height()) == before
        finally:
            restored.close()
            dispose(qapp, restored)


def test_a_docked_panel_comes_back_to_the_same_edge(qapp, settings):
    first = MainWindow(settings=settings)
    first.addDockWidget(Qt.BottomDockWidgetArea, first.layers_panel)
    first.close()
    first.deleteLater()

    second = MainWindow(settings=settings)
    try:
        assert (
            second.dockWidgetArea(second.layers_panel) == Qt.BottomDockWidgetArea
        )
    finally:
        second.close()
        second.deleteLater()


def test_a_window_without_settings_neither_reads_nor_writes(qapp, settings, tmp_path):
    """`settings=None` is inert, which is what keeps every other test in this
    file free of cross-contamination."""
    seeded = MainWindow(settings=settings)
    seeded.resize(973, 613)
    seeded.close()
    seeded.deleteLater()

    plain = MainWindow()
    try:
        plain.resize(500, 400)
        assert plain.width() != 973
        plain.close()
    finally:
        plain.deleteLater()

    # And the plain window's close wrote nothing over the seeded layout.
    checker = MainWindow(settings=settings)
    try:
        assert checker.width() == 973
    finally:
        checker.close()
        checker.deleteLater()


def test_an_absent_config_yields_a_default_window_rather_than_an_error(
    qapp, tmp_path
):
    from PyQt5.QtCore import QSettings

    empty = WindowSettings(
        QSettings(str(tmp_path / "never-written.ini"), QSettings.IniFormat)
    )
    window = MainWindow(settings=empty)
    window.show()
    try:
        assert window.size().width() == DEFAULT_WINDOW_SIZE[0]
        assert window.layers_panel.isVisible() is True
    finally:
        window.close()
        window.deleteLater()


def test_a_corrupt_saved_state_yields_a_default_window(qapp, settings):
    from PyQt5.QtCore import QByteArray

    settings.backend.setValue("window/state", QByteArray(b"\x01\x02truncated"))
    settings.backend.setValue("window/geometry", QByteArray(b"rubbish"))
    window = MainWindow(settings=settings)
    window.show()
    try:
        assert window.size().width() == DEFAULT_WINDOW_SIZE[0]
        assert window.layers_panel.isVisible() is True
    finally:
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("block", UNWRITABLE_CAUSES, ids=lambda f: f.__name__.strip("_"))
def test_an_unwritable_config_reports_rather_than_raising(qapp, tmp_path, block):
    from PyQt5.QtCore import QSettings

    locked = tmp_path / "locked"
    locked.mkdir()
    ini = locked / "daubED.ini"
    blocked = WindowSettings(QSettings(str(ini), QSettings.IniFormat))
    window = MainWindow(settings=blocked)
    with block(locked, ini):
        try:
            window.close()
            assert "Could not save" in window.status_message
        finally:
            window.deleteLater()


def test_bumping_the_state_version_resets_docks_but_keeps_the_window(
    qapp, settings, monkeypatch
):
    """Why a version bump is a cheap way to ship a new default arrangement.

    `restoreGeometry` reads a **separate key and carries no version**, so a
    rejected state blob costs the dock layout and nothing else: the window
    comes back the size and place the user left it, holding the new defaults.
    That asymmetry is the entire argument for bumping rather than asking
    someone to delete their config, so it is pinned here rather than assumed:
    if Qt ever folded geometry into the versioned blob, this bump would start
    throwing away window size too, silently.

    **The theme is applied first**, for the reason
    `test_the_window_still_fits_inside_its_own_default_size` gives at length:
    an unthemed window carries a font a point larger and a minimum height 46px
    taller, and a restored geometry cannot be smaller than the minimum. So
    without this the test asserts a size Qt is entitled to refuse. Measured,
    once the Tools dock reached nine tools: the unthemed minimum passed 800
    and the restore came back 831 while a real, themed window restored to 800
    exactly.
    """
    apply_theme(qapp)
    first = MainWindow(settings=settings)
    first.show()
    first.resize(973, 800)
    # A non-default arrangement: the colour dock on the right.
    first.addDockWidget(Qt.RightDockWidgetArea, first.colour_dock)
    first.close()
    first.deleteLater()

    monkeypatch.setattr(
        "daubed.ui.settings.STATE_VERSION", settings_module.STATE_VERSION + 1
    )
    second = MainWindow(settings=settings)
    second.show()
    try:
        assert second.width() == 973
        assert second.height() == 800
        assert second.dockWidgetArea(second.colour_dock) == Qt.LeftDockWidgetArea
    finally:
        second.close()
        second.deleteLater()


def test_bumping_the_state_version_keeps_the_window_where_it_was(
    qapp, settings, monkeypatch
):
    """The place half of the test above: position rides in the same
    unversioned geometry blob as size. Revert: skip `restoreGeometry` in
    `restore_window`."""
    from PyQt5.QtCore import QPoint

    apply_theme(qapp)
    first = MainWindow(settings=settings)
    first.show()
    first.resize(973, 800)
    first.move(37, 53)
    qapp.processEvents()
    assert first.pos() == QPoint(37, 53)
    first.close()
    first.deleteLater()

    monkeypatch.setattr(
        "daubed.ui.settings.STATE_VERSION", settings_module.STATE_VERSION + 1
    )
    second = MainWindow(settings=settings)
    second.show()
    try:
        assert second.pos() == QPoint(37, 53)
    finally:
        second.close()
        second.deleteLater()


# ----------------------------------------------------------------------
# Tools and their options
# ----------------------------------------------------------------------


def test_the_strip_shows_the_tool_the_canvas_is_driving(window):
    """One tool instance, two views of it. A strip built against its own
    instance would show options that reached nothing."""
    assert window.options_strip.tool is window.canvas.tool
    assert window.tools_panel.selected_tool == "pencil"
    assert set(window.options_strip.fields) == {"size", "tip", "spacing", "pixel_perfect"}


def test_choosing_a_tool_in_the_panel_reaches_the_canvas(window, sample_png):
    window.load_path(sample_png)
    window.tools_panel.buttons["pencil"].click()
    assert window.canvas.tool.name == "pencil"
    assert window.options_strip.tool is window.canvas.tool


def test_a_cycling_tool_names_its_partners_in_its_tooltip(window):
    """`_show_tool_keys_in_panel` reads `self._keybinds` rather than
    `action.shortcut()`, because a tool sharing a cycle key carries no
    shortcut on its own action, only on a separately-built carrier action.
    Reading the action would silently blank every selection tool's tooltip
    hint, and the failure would be invisible because the key itself still
    works. This pins the button-tooltip behaviour so a later refactor of
    `_cycle_partners` cannot lose it.
    """
    tip = window.tools_panel.buttons["select"].toolTip()
    assert "cycles with" in tip
    for title in ("Ellipse", "Lasso", "Wand"):
        assert title in tip

    window.set_keybind("tool-lasso", 0, "G")

    tip = window.tools_panel.buttons["select"].toolTip()
    assert "cycles with" in tip
    assert "Lasso" not in tip


def test_the_eraser_tip_keeps_its_key_through_a_refusal_and_back(window):
    """A document the Eraser refuses rewrites its row's tip; the next one it
    accepts must restore the bound key, not only the base wording."""
    doc = _indexed_document()
    opaque = doc.palette.entries.copy()
    opaque[:, 3] = 255
    refused = _indexed_document()
    refused.palette = Palette(entries=opaque, trns_length=None)
    button = window.tools_panel.buttons["eraser"]

    window.tools_panel.set_document(refused)
    assert not button.isEnabled()
    window.tools_panel.set_document(doc)
    assert button.isEnabled()
    assert button.toolTip().endswith("  (E)")


def test_selecting_an_unknown_tool_changes_nothing(window):
    """The panel offers only built tools, and the window is the second gate:
    a name it cannot build must leave the canvas holding the tool it had."""
    before = window.canvas.tool
    window.select_tool("no-such-tool")
    assert window.canvas.tool is before


def test_pressing_b_selects_the_brush_through_the_real_shortcut(window, sample_png):
    """`select_tool("brush")` elsewhere in this file calls the method
    directly; this drives the same effect through Qt's own shortcut
    dispatch (window activation, focus, the action's enabled state), the
    way `TOOL_DEFAULT_KEYS["brush"] = "B"` is actually reached by a user.
    Needs a document open: tool-select actions are disabled with nothing
    open, so the shortcut is a no-op without one."""
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    assert window.canvas.tool.name != "brush"
    QTest.keyClick(window.canvas, Qt.Key_B)
    assert window.canvas.tool.name == "brush"


def test_pressing_e_selects_the_eraser_but_not_where_it_is_refused(window, sample_png):
    """The Brush test above, for `TOOL_DEFAULT_KEYS["eraser"] = "E"`, plus the
    case the key must not win: on an indexed palette with no transparent
    index the Eraser's action is disabled, so `E` leaves the tool alone."""
    opaque_entries = np.array([[0, 0, 0, 255], [255, 0, 0, 255]], dtype=np.uint8)
    refusing = Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((4, 4), np.uint8), name="Background")],
        palette=Palette(entries=opaque_entries, trns_length=2),
    )
    window._adopt_document(refusing, None)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    assert window.canvas.tool.name != "eraser"
    QTest.keyClick(window.canvas, Qt.Key_E)
    assert window.canvas.tool.name != "eraser"

    window.load_path(sample_png)
    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_E)
    assert window.canvas.tool.name == "eraser"


def test_pressing_a_selects_the_spray_through_the_real_shortcut(window, sample_png):
    """The Brush test above, for `TOOL_DEFAULT_KEYS["spray"] = "A"`."""
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    assert window.canvas.tool.name != "spray"
    QTest.keyClick(window.canvas, Qt.Key_A)
    assert window.canvas.tool.name == "spray"


def test_pressing_r_selects_the_recolour_tool_through_the_real_shortcut(
    window, sample_png
):
    """The Brush test above, for `TOOL_DEFAULT_KEYS["recolour"] = "R"`: the
    command row is generated per tool, so a missing key ships the tool
    unbound rather than unlisted, and only a real key press notices."""
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    assert window.canvas.tool.name != "recolour"
    QTest.keyClick(window.canvas, Qt.Key_R)
    assert window.canvas.tool.name == "recolour"


def test_pressing_d_selects_the_shapes_tool_through_the_real_shortcut(
    window, sample_png
):
    """The Brush test above, for `TOOL_DEFAULT_KEYS["shapes"] = "D"`: the
    command row is generated per tool, so a missing key ships the tool
    unbound rather than unlisted, and only a real key press notices."""
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    assert window.canvas.tool.name != "shapes"
    QTest.keyClick(window.canvas, Qt.Key_D)
    assert window.canvas.tool.name == "shapes"


def test_pressing_c_selects_the_clone_stamp_through_the_real_shortcut(
    window, sample_png
):
    """The Shapes test above, for `TOOL_DEFAULT_KEYS["clone"] = "C"`. A bare
    `C` is a different sequence from Copy's `Ctrl+C`, and only a real key press
    shows the two do not clash into Qt activating neither."""
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    assert window.canvas.tool.name != "clone"
    QTest.keyClick(window.canvas, Qt.Key_C)
    assert window.canvas.tool.name == "clone"


def test_pressing_c_over_the_canvas_shows_the_no_source_pointer_without_a_move(
    window, qapp, sample_png
):
    """The pointer is re-asked at the last hover point when the tool changes,
    so it says "no source" before the mouse moves again. Revert: drop the
    `_apply_tool_cursor` call from `refresh_tool_footprint`."""
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    canvas = window.canvas
    canvas.setFocus(Qt.OtherFocusReason)
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    at = QPointF(canvas.mapFromScene(QPointF(3.5, 2.5)))
    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, at, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    )
    assert canvas.tool.name != "clone"
    assert canvas.viewport().cursor().shape() != Qt.ForbiddenCursor

    QTest.keyClick(canvas, Qt.Key_C)

    assert canvas.tool.name == "clone"
    assert canvas.viewport().cursor().shape() == Qt.ForbiddenCursor


def test_with_a_clone_source_set_moving_over_its_canvas_shows_the_normal_pointer(
    window, qapp, sample_png
):
    """Every move asks the tool about the pointer through a fresh context, so
    the source has to be recognised as this document's on each one. Revert:
    anchor to the press's context rather than its document."""
    window.load_path(sample_png)
    window.select_tool("clone")
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    def at(x, y):
        return QPointF(canvas.mapFromScene(QPointF(x + 0.5, y + 0.5)))

    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, at(1, 1), Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    )
    assert canvas.viewport().cursor().shape() == Qt.ForbiddenCursor
    canvas.mousePressEvent(
        QMouseEvent(
            QEvent.MouseButtonPress, at(1, 1), Qt.LeftButton, Qt.LeftButton, Qt.ControlModifier
        )
    )
    canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.MouseButtonRelease, at(1, 1), Qt.LeftButton, Qt.NoButton, Qt.ControlModifier
        )
    )
    for x, y in ((2, 1), (5, 3), (7, 5), (3, 4)):
        canvas.mouseMoveEvent(
            QMouseEvent(QEvent.MouseMove, at(x, y), Qt.NoButton, Qt.NoButton, Qt.NoModifier)
        )
        assert canvas._tool_cursor != Qt.ForbiddenCursor
        assert canvas.viewport().cursor().shape() == Qt.BitmapCursor, "the clone badge"


def test_pressing_l_selects_the_line_tool_through_the_real_shortcut(
    window, sample_png
):
    """The Clone Stamp test above, for `TOOL_DEFAULT_KEYS["line"] = "L"`: a
    tool with an empty key in that table still builds a menu row, just with no
    shortcut, and nothing else would catch it - only a real key press does."""
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    assert window.canvas.tool.name != "line"
    QTest.keyClick(window.canvas, Qt.Key_L)
    assert window.canvas.tool.name == "line"


def test_pressing_t_selects_the_text_tool_through_the_real_shortcut(
    window, sample_png
):
    """The Clone Stamp test above, for `TOOL_DEFAULT_KEYS["text"] = "T"`."""
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    assert window.canvas.tool.name != "text"
    QTest.keyClick(window.canvas, Qt.Key_T)
    assert window.canvas.tool.name == "text"


def test_pressing_g_selects_the_gradient_tool_through_the_real_shortcut(
    window, sample_png
):
    """The Clone Stamp test above, for `TOOL_DEFAULT_KEYS["gradient"] = "G"`.

    Otherwise silent: a missing row in that table ships the tool unbound
    with no test failure anywhere else, since `_tool_commands()` still
    generates a menu row for it with an empty sequence."""
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    assert window.canvas.tool.name != "gradient"
    QTest.keyClick(window.canvas, Qt.Key_G)
    assert window.canvas.tool.name == "gradient"


@pytest.mark.parametrize(
    ("key", "name", "fields"),
    [
        (Qt.Key_D, "shapes", ["shape", "style", "width", "antialias", "blend"]),
        (Qt.Key_G, "gradient", ["shape", "repeat", "mode", "blend"]),
        (
            Qt.Key_L,
            "line",
            [
                "width", "tip", "hardness", "antialias", "edge", "blend", "style", "nodes",
                "start_cap", "end_cap", "cap_size",
            ],
        ),
    ],
    ids=["D", "G", "L"],
)
def test_a_live_tools_key_puts_its_own_options_and_a_greyed_finish_on_the_strip(
    window, sample_png, key, name, fields
):
    """Revert: drop the `options_strip.set_tool` call from `select_tool`. The
    strip keeps the previous tool's fields."""
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, key)

    assert window.canvas.tool.name == name
    assert list(window.options_strip.fields) == fields
    assert window.options_strip.finish_button.isEnabled() is False


def test_the_gradients_alpha_mode_on_the_strip_greys_blend(window):
    """The window's slot restates every field on `option_changed`, so flipping
    Mode re-greys Blend with no wiring of its own."""
    window._adopt_document(_rgba_document(), None)
    window.select_tool("gradient")
    blend = window.options_strip.fields["blend"]
    assert blend.isEnabled() is True
    window.options_strip.set_option("mode", "alpha")
    assert blend.isEnabled() is False
    window.options_strip.set_option("mode", "colour")
    assert blend.isEnabled() is True


def test_a_filled_shapes_style_on_the_strip_leaves_width_live(window, sample_png):
    """Filled draws no outline, but Width stays editable there, so it can be
    set before switching to a style that has one."""
    window.load_path(sample_png)
    window.select_tool("shapes")
    style = window.options_strip.fields["style"]
    width = window.options_strip.fields["width"]
    assert width.isEnabled() is True

    style.setCurrentIndex(style.findData("filled"))
    assert window.canvas.tool.option("style") == "filled"
    assert width.isEnabled() is True
    width.setValue(7)
    assert window.canvas.tool.option("width") == 7

    style.setCurrentIndex(style.findData("outline"))
    assert width.isEnabled() is True
    assert width.value() == 7


def test_switching_images_drops_the_clone_stamps_source(window, sample_png, tmp_path):
    """A switch resyncs the active tool against the incoming image, and the
    Clone Stamp must decline to re-raise a source set on a different one. Not
    even on returning: the source was dropped at the switch, not hidden."""
    from daubed.tools.base import MOD_CTRL

    other = tmp_path / "other.png"
    other.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.load_path(other)
    window.activate_document(0)
    window.select_tool("clone")
    context = window.canvas.tool_context()
    window.canvas.tool.on_press(context, 1, 1, MOD_CTRL)
    window.canvas.tool.on_release(context, 1, 1, MOD_CTRL)
    assert window.canvas.clone_source == Point(1, 1)

    window.activate_document(1)
    assert window.canvas.clone_source is None
    window.activate_document(0)
    assert window.canvas.clone_source is None


def test_opening_an_image_drops_the_clone_stamps_source_like_a_switch(
    window, sample_png, tmp_path
):
    """**Named control.** Opening a file is a document switch too, so it
    resyncs the tool the way the test above pins: returning to the first
    image without ever touching the opened one finds no source there."""
    from daubed.tools.base import MOD_CTRL

    other = tmp_path / "other.png"
    other.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.select_tool("clone")
    context = window.canvas.tool_context()
    window.canvas.tool.on_press(context, 1, 1, MOD_CTRL)
    window.canvas.tool.on_release(context, 1, 1, MOD_CTRL)
    assert window.canvas.clone_source == Point(1, 1)

    window.load_path(other)
    assert window.canvas.clone_source is None
    window.activate_document(0)
    assert window.canvas.clone_source is None


def test_a_new_image_drops_the_clone_stamps_source_like_an_open(window, sample_png):
    """File > New shares `_adopt_document` with an open, so it resyncs the
    tool the same way: the source set on the first image stays gone after
    returning to it."""
    from daubed.tools.base import MOD_CTRL

    window.load_path(sample_png)
    window.select_tool("clone")
    context = window.canvas.tool_context()
    window.canvas.tool.on_press(context, 1, 1, MOD_CTRL)
    window.canvas.tool.on_release(context, 1, 1, MOD_CTRL)
    assert window.canvas.clone_source == Point(1, 1)

    window.new_file(Size(8, 6))
    assert window.canvas.clone_source is None
    window.activate_document(0)
    assert window.canvas.clone_source is None


def test_opening_a_daub_with_a_selection_shows_its_readout(window, tmp_path):
    """Opening runs the same selection resync a document switch does, so a
    selection restored from a `.daub` reports its size on arrival rather
    than only after the next edit touches it."""
    from daubed.io import daub_doc

    document = Document(
        size=Size(8, 6),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((6, 8, 4), np.uint8), name="L")],
    )
    document.selection = Selection.from_rect(Rect(1, 1, 4, 3))
    path = tmp_path / "selected.daub"
    daub_doc.save(document, path)

    window.load_path(path)

    assert window.document.selection is not None
    assert window.status_message == "Sel. 4x3, 12px"


def test_a_tool_default_survives_a_restart(qapp, settings):
    """**Set to a value that differs from the schema default**, deliberately.

    A test asserting "a fresh tool starts at its user default" passes whether
    or not the defaults path exists at all whenever the two happen to agree,
    so size 11 against Brush's schema default of 7 makes this able to fail.
    Verified by reverting `_apply_default_options` and watching it go red.
    """
    first = MainWindow(settings=settings)
    first.set_startup_tool("brush")
    first.set_tool_option_default("brush", "size", 11)
    first.set_tool_option_default("brush", "spacing", 3)
    first.close()
    first.deleteLater()

    second = MainWindow(settings=settings)
    try:
        assert second.canvas.tool.option("size") == 11
        assert second.canvas.tool.option("spacing") == 3
        # The strip is a view, so it has to have been told as well.
        assert second.options_strip.fields["size"].value() == 11
    finally:
        second.close()
        second.deleteLater()


def test_a_string_valued_tool_default_survives_a_restart(qapp, settings):
    """The int-valued case above goes through `QSettings` as a native type;
    a `ChoiceOption` like the Brush's `edge` goes through it as text, a
    distinct round-trip this project has been bitten by before for other
    string/bool-typed settings."""
    first = MainWindow(settings=settings)
    first.set_tool_option_default("brush", "edge", "stipple")
    first.close()
    first.deleteLater()

    second = MainWindow(settings=settings)
    try:
        second.select_tool("brush")
        assert second.canvas.tool.option("edge") == "stipple"
    finally:
        second.close()
        second.deleteLater()


def test_a_toolbar_edit_lasts_the_session_and_no_longer(qapp, settings):
    """The other half of "defaults win at startup", and the half a user
    notices: the strip edits the tool, never the stored default.

    The default is set to 11 first: the tool has to come back at neither the
    schema default nor what the toolbar was left showing.
    """
    first = MainWindow(settings=settings)
    first.set_startup_tool("brush")
    first.select_tool("brush")
    first.set_tool_option_default("brush", "size", 11)
    first.options_strip.fields["size"].setValue(19)
    assert first.canvas.tool.option("size") == 19
    first.close()
    first.deleteLater()

    second = MainWindow(settings=settings)
    try:
        assert second.canvas.tool.option("size") == 11
    finally:
        second.close()
        second.deleteLater()


#: The refusing stub's unbuilt option, and the live value it starts at.
STUB_UNBUILT_REASON = "Not built yet: the stub's depth."
STUB_SEEDED_DEPTH = 3


def register_refusing_stub(register_addon_tool) -> str:
    """File an addon stub declaring one unbuilt option, `depth`, and return
    its name: no shipped tool declares one since the Recolour's tolerance
    was built, and an addon still may.

    Its live value differs from the schema default, a value `set_option`
    could never have written, standing in for one an older build's default
    left behind: a writer that skipped the `is_built` filter would store it,
    where pruning would hide an unfiltered write of the default itself.
    """
    from daubed.core.options import IntOption
    from daubed.tools import Tool

    def seeded(self):
        Tool.__init__(self)
        self._options["depth"] = STUB_SEEDED_DEPTH

    register_addon_tool(
        options_schema=lambda self: (
            IntOption("depth", "Depth", 0, 4, 2, unbuilt_reason=STUB_UNBUILT_REASON),
        ),
        __init__=seeded,
    )
    return "demo_addon"


def test_an_unbuilt_option_is_never_written_to_the_config(qapp, settings, register_addon_tool):
    """Storing a refused option would put a value in the file that nothing
    can ever read back, and the next build to implement it would silently
    inherit a number the user never chose.

    Inherited from the retired `_storable_options` and pointed at what
    replaced it. `Load From Toolbar` is now the only path that reads a tool's
    live values wholesale, so it is the one that has to do the filtering,
    and the refusing stub's depth is the option that proves it, being
    declared, owned and refused by `set_option`.
    """
    name = register_refusing_stub(register_addon_tool)
    window = MainWindow(settings=settings)
    try:
        window.select_tool(name)
        tool = window.canvas.tool
        assert tool.option("depth") != tool.find_option("depth").default
        window.load_tool_defaults_from_toolbar()
        assert name not in settings.tool_defaults
    finally:
        window.close()
        window.deleteLater()


def test_a_choice_control_is_wide_enough_for_its_longest_label(qapp):
    """Reported from a running window: the wand's Match control rendered as
    "Contigu".

    The strip first carried the Layers dock's combo-width mitigation, which was the
    wrong lesson to transfer. Capping a combo's width matters in the Layers
    *dock*, because a dock is floored by the widest thing in it, so one long
    label sets the width of the whole panel. A toolbar floors nothing, and the
    density gate measures this band's height. So the cap bought nothing and
    ate the label: measured at 80px against the 85px "Contiguous" needs for
    its text alone, before the arrow and the frame.

    Asserted against the font's own measurement of the label rather than
    against a pixel constant, so it keeps meaning something at another font
    size, which is the whole reason the number went wrong in the first
    place.
    """
    from PyQt5.QtWidgets import QComboBox

    window = MainWindow()
    try:
        for name in ("select", "ellipse", "lasso", "wand"):
            window.select_tool(name)
            for option, field in window.options_strip.fields.items():
                if not isinstance(field, QComboBox):
                    continue
                longest = max(
                    (field.itemText(i) for i in range(field.count())), key=len
                )
                needed = field.fontMetrics().horizontalAdvance(longest)
                assert field.sizeHint().width() > needed, (
                    f"{name}'s {option} combo is {field.sizeHint().width()}px "
                    f"for a label needing {needed}px: {longest!r} will elide"
                )
    finally:
        window.close()
        window.deleteLater()


def test_a_tool_selected_after_startup_still_gets_its_stored_options(
    qapp, settings
):
    """A tool instance is built the first time it is selected, so a single
    restore sweep at construction reaches only the tool the window opens with.

    Measured before it was fixed: the wand's Match setting was written to the
    file correctly and read back as the default every time, because
    `self._tools` had no wand in it when the sweep ran. Invisible for as long
    as the pencil was the only tool with anything to store.
    """
    first = MainWindow(settings=settings)
    try:
        first.select_tool("wand")
        first.set_tool_option_default("wand", "match", "global")
        first.close()
    finally:
        first.deleteLater()
    assert settings.tool_defaults["wand"]["match"] == "global"

    second = MainWindow(settings=settings)
    try:
        second.select_tool("wand")
        assert second.canvas.tool.option("match") == "global"
        # The strip is a view, so it has to have been told as well.
        assert second.options_strip.fields["match"].currentData() == "global"
    finally:
        second.close()
        second.deleteLater()


def test_a_per_tool_key_cannot_set_the_shared_combine_mode(qapp, settings):
    """One value, four tools, so a per-tool key for it would be four copies of
    one truth, and the last one read would decide what the others got.

    **The risk moved from the write path to the read path** when the store
    became a defaults tier: nothing walks the tools writing their options any
    more, but a hand-edited file still can, and `combine` defeats every guard
    phrased against the schema. `find_option` returns it and reports it built,
    so `_apply_default_options` would hand it to `set_option`, which the
    selection tools override to write the shared class attribute.

    Asserted against the tool rather than against the file, because the file
    is not where this can go wrong now.
    """
    from daubed.core.selection import SelectionMode
    from daubed.tools.select import COMBINE_OPTION

    settings.tool_defaults = {"select": {COMBINE_OPTION: "subtract"}}
    window = MainWindow(settings=settings)
    try:
        window.select_tool("select")
        assert (
            window.canvas.tool.option(COMBINE_OPTION) == SelectionMode.REPLACE.value
        )
    finally:
        window.close()
        window.deleteLater()


def test_a_sticky_combine_mode_does_not_survive_a_restart(qapp, settings):
    """A Subtract left selected is a mode the user has no reason to go looking
    for a session later, so a *toolbar* mode is still session-only.

    Unchanged in substance by the defaults tier, and worth keeping for exactly
    that reason: the mode is persistable now, so "it came back" would no
    longer be self-evidently a bug and this is what says it still is. What
    persists is a default set deliberately on the settings page, which the
    next test covers.
    """
    from daubed.core.selection import SelectionMode
    from daubed.tools.select import COMBINE_OPTION

    first = MainWindow(settings=settings)
    try:
        first.select_tool("lasso")
        first.canvas.tool.set_option(COMBINE_OPTION, SelectionMode.SUBTRACT.value)
        first.close()
    finally:
        first.deleteLater()

    second = MainWindow(settings=settings)
    try:
        second.select_tool("lasso")
        assert (
            second.canvas.tool.option(COMBINE_OPTION) == SelectionMode.REPLACE.value
        )
    finally:
        second.close()
        second.deleteLater()


def test_a_default_selection_mode_reaches_all_four_tools_at_startup(qapp, settings):
    """Set once on the page, applied to the shared attribute at construction,
    so every selection tool opens on it, which is the whole point of the
    mode being shared rather than four values."""
    from daubed.core.selection import SelectionMode
    from daubed.tools.select import COMBINE_OPTION

    first = MainWindow(settings=settings)
    first.set_default_selection_mode(SelectionMode.UNION.value)
    first.close()
    first.deleteLater()

    second = MainWindow(settings=settings)
    try:
        for name in ("select", "ellipse", "lasso", "wand"):
            second.select_tool(name)
            assert (
                second.canvas.tool.option(COMBINE_OPTION)
                == SelectionMode.UNION.value
            ), name
    finally:
        second.close()
        second.deleteLater()


def test_a_stored_option_is_clamped_and_a_stale_one_ignored(
    qapp, settings, register_addon_tool
):
    """A config written by an older build is a real case, and the settings
    layer's rule is that a broken one degrades to something usable."""
    name = register_refusing_stub(register_addon_tool)
    settings.tool_defaults = {
        "pencil": {"size": 19999, "wobble": 3},
        name: {"depth": 1},
        "no-such-tool": {"radius": 2},
    }
    window = MainWindow(settings=settings)
    try:
        assert window.canvas.tool.option("size") == 1
        assert window.tool_option_default("pencil", "size") == 1
        assert settings.tool_defaults["pencil"]["size"] == 19999
        # A refused option is not restored, whatever a settings file says.
        window.select_tool(name)
        assert window.canvas.tool.option("depth") == STUB_SEEDED_DEPTH
    finally:
        window.close()
        window.deleteLater()


def test_a_colour_shaped_value_stored_against_a_number_is_skipped(qapp, settings):
    """The store keeps a four-number list for any option, since a colour is
    one; a number's `clamp` cannot read it. Revert: hand it to `set_option`
    and `clamp` unguarded (red: the window fails to build)."""
    settings.tool_defaults = {"text": {"size": [1, 2, 3, 4], "line_spacing": 5}}
    window = MainWindow(settings=settings)
    try:
        window.select_tool("text")
        assert window.canvas.tool.option("size") == 16
        assert window.canvas.tool.option("line_spacing") == 5
        assert window.tool_option_default("text", "size") == 16
    finally:
        window.close()
        window.deleteLater()


def test_a_stored_tip_restores_clamps_and_prunes_back_to_round(qapp, settings):
    """A stored Square comes back as Square, a tip this build does not have
    clamps to Round, and promoting Round again stores nothing, since Round is
    the schema default and the store holds only the diff."""
    settings.tool_defaults = {"brush": {"tip": "square"}, "eraser": {"tip": "diamond"}}
    window = MainWindow(settings=settings)
    try:
        window.select_tool("brush")
        assert window.canvas.tool.option("tip") == "square"
        window.select_tool("eraser")
        assert window.canvas.tool.option("tip") == "round"
        window.select_tool("brush")
        window.canvas.tool.set_option("tip", "round")
        window.load_tool_defaults_from_toolbar()
        assert "brush" not in settings.tool_defaults
    finally:
        window.close()
        window.deleteLater()


def test_the_alpha_mode_option_restores_independently_per_tool(qapp, settings):
    """`ALPHA_MODE_SCHEMA`/`ALPHA_MODE_TIP` (`tools/fill.py`) appeared in no
    test file before this: nothing asserted the option reaches a real window
    or survives a real settings round-trip, unlike the generic restore path
    already pinned for other options above and at `:6664`ish below."""
    from daubed.tools.fill import (
        ALPHA_MODE_OPTION,
        ALPHA_MODE_PREMULTIPLIED,
        ALPHA_MODE_STRAIGHT,
    )

    settings.tool_defaults = {"fill": {"alpha_mode": ALPHA_MODE_STRAIGHT}}
    window = MainWindow(settings=settings)
    try:
        window.select_tool("fill")
        assert window.canvas.tool.option(ALPHA_MODE_OPTION) == ALPHA_MODE_STRAIGHT
        window.select_tool("wand")
        assert window.canvas.tool.option(ALPHA_MODE_OPTION) == ALPHA_MODE_PREMULTIPLIED
        window.select_tool("recolour")
        assert window.canvas.tool.option(ALPHA_MODE_OPTION) == ALPHA_MODE_PREMULTIPLIED
    finally:
        window.close()
        window.deleteLater()


def test_the_brushes_antialias_flag_survives_a_restart(qapp, tmp_path):
    """The first per-tool flag to reach a later run at all.

    Text has declared `BoolOption`s since it shipped (Bold, Italic,
    Anti-alias), but none of them ever survived a restart: the store excluded
    `bool` outright until it started holding JSON, so this path has never been
    exercised end to end before.

    **Through a fresh `QSettings` over the same file**, not the instance that
    wrote it: a same-process round trip is served from Qt's own cache and
    cannot see a value narrowed on the way out. **And asserted with `is`**,
    since `1 == True` in Python and an equality check alone stays green
    against exactly the narrowing this guards.
    """
    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import WindowSettings

    path = tmp_path / "daubED.ini"
    first_settings = WindowSettings(QSettings(str(path), QSettings.IniFormat))
    first = MainWindow(settings=first_settings)
    try:
        first.select_tool("brush")
        first.options_strip.fields["antialias"].setChecked(True)
        assert first.canvas.tool.option("antialias") is True
        first.load_tool_defaults_from_toolbar()
        first_settings.flush()
    finally:
        first.close()
        first.deleteLater()

    second_settings = WindowSettings(QSettings(str(path), QSettings.IniFormat))
    assert second_settings.tool_defaults["brush"]["antialias"] is True
    second = MainWindow(settings=second_settings)
    try:
        second.select_tool("brush")
        assert second.canvas.tool.option("antialias") is True
    finally:
        second.close()
        second.deleteLater()


def test_recolours_flood_and_hardness_survive_a_restart_per_tool(qapp, tmp_path):
    """Hardness stays editable at size 1 and persists independently per tool."""
    from PyQt5.QtCore import QSettings

    from daubed.tools.brush import BrushTool
    from daubed.tools.select import MATCH_CONTIGUOUS
    from daubed.ui.settings import WindowSettings
    from tests.qt_teardown import dispose

    path = tmp_path / "daubED.ini"
    first_settings = WindowSettings(QSettings(str(path), QSettings.IniFormat))
    first = MainWindow(settings=first_settings)
    try:
        first.select_tool("recolour")
        fields = first.options_strip.fields
        fields["size"].setValue(3)
        fields["hardness"].setValue(40)
        flood = fields["flood"]
        flood.setCurrentIndex(flood.findData(MATCH_CONTIGUOUS))
        fields["size"].setValue(1)
        assert fields["hardness"].isEnabled()
        assert fields["hardness"].value() == 40
        first.load_tool_defaults_from_toolbar()
        first_settings.flush()
    finally:
        first.close()
        dispose(qapp, first)

    second = MainWindow(settings=WindowSettings(QSettings(str(path), QSettings.IniFormat)))
    try:
        second.select_tool("recolour")
        assert second.canvas.tool.option("hardness") == 40
        assert second.canvas.tool.option("flood") == MATCH_CONTIGUOUS
        second.select_tool("brush")
        brush_default = {o.name: o.default for o in BrushTool().options_schema()}
        assert second.canvas.tool.option("hardness") == brush_default["hardness"]
    finally:
        second.close()
        dispose(qapp, second)


def test_recolours_tolerance_group_survives_a_restart_per_tool(qapp, tmp_path):
    """Promoted with Per channel on, where Tolerance has no effect: the
    stored 30 persists beside the Hue limit. The Fill's group is a separate setting
    and stays at its defaults."""
    from PyQt5.QtCore import QSettings

    from daubed.tools.fill import FillTool
    from daubed.ui.settings import WindowSettings
    from tests.qt_teardown import dispose

    path = tmp_path / "daubED.ini"
    first_settings = WindowSettings(QSettings(str(path), QSettings.IniFormat))
    first = MainWindow(settings=first_settings)
    try:
        first.select_tool("recolour")
        fields = first.options_strip.fields
        fields["tolerance"].setValue(30)
        fields["per_channel"].setChecked(True)
        fields["hue_tolerance"].setValue(25)
        assert fields["tolerance"].value() == 30, "still showing the stored value"
        first.load_tool_defaults_from_toolbar()
        first_settings.flush()
    finally:
        first.close()
        dispose(qapp, first)

    second = MainWindow(settings=WindowSettings(QSettings(str(path), QSettings.IniFormat)))
    try:
        second.select_tool("recolour")
        tool = second.canvas.tool
        assert (tool.option("tolerance"), tool.option("hue_tolerance")) == (30, 25)
        assert tool.option("per_channel") is True
        second.select_tool("fill")
        fill_default = {o.name: o.default for o in FillTool().options_schema()}
        for name in ("tolerance", "per_channel", "hue_tolerance"):
            assert second.canvas.tool.option(name) == fill_default[name], name
    finally:
        second.close()
        dispose(qapp, second)


def test_an_options_strip_size_edit_resizes_the_outline_without_a_move(window):
    """The Brush is never live, so this has to fire ahead of
    `_tool_options_changed`'s live-tool early exit, not behind it."""
    from PyQt5.QtCore import QPointF, QRectF

    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    canvas = window.canvas
    canvas.zoom_actual()
    for _ in range(12):
        canvas.zoom_in()
    pos = canvas.mapFromScene(QPointF(2.5, 2.5))
    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, QPointF(pos), Qt.NoButton, Qt.NoButton,
                    Qt.NoModifier)
    )
    item = canvas._footprint_item
    assert item.isVisible()
    assert not canvas.tool_is_live

    window.options_strip.fields["size"].setValue(11)
    assert canvas.tool.option("size") == 11
    assert item.path.boundingRect() == QRectF(0, 0, 11, 11)


# ----------------------------------------------------------------------
# The tool size commands
# ----------------------------------------------------------------------

#: Tool to `(option, minimum, maximum)` the size commands move. Written out
#: from the schemas as they were decided, not read from them or from the
#: window's own table, so a change to either shows up here.
SIZE_COMMAND_TARGETS = {
    "brush": ("size", 1, 65),
    "eraser": ("size", 1, 65),
    "recolour": ("size", 1, 65),
    "spray": ("size", 3, 65),
    "clone": ("size", 3, 65),
    "smudge": ("size", 1, 65),
    "effect_brush": ("size", 1, 65),
    "smart_fill_brush": ("size", 1, 65),
    "liquify": ("size", 1, 256),
    "shapes": ("width", 1, 32),
    "line": ("width", 1, 65),
    "text": ("size", 4, 512),
}

SIZE_ACTIONS = ("tool-size-decrease", "tool-size-increase")


def _size_actions_enabled(window) -> tuple[bool, bool]:
    return tuple(window._actions[command_id].isEnabled() for command_id in SIZE_ACTIONS)


def _option_emits(window) -> list[int]:
    emitted: list[int] = []
    window.options_strip.option_changed.connect(lambda: emitted.append(1))
    return emitted


def test_pencil_size_field_and_commands_are_disabled_but_tip_and_spacing_stay_live(window):
    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    assert _size_actions_enabled(window) == (True, True), "a document permits sizing"
    window.select_tool("pencil")
    tool = window.canvas.tool
    fields = window.options_strip.fields
    reason = "Pencil is always 1 px. Use Brush for larger strokes."

    assert (fields["size"].minimum(), fields["size"].maximum()) == (1, 1)
    assert fields["size"].value() == 1
    assert not fields["size"].isEnabled()
    assert fields["size"].toolTip() == fields["size"].statusTip() == reason
    assert _size_actions_enabled(window) == (False, False)
    fields["size"].setValue(19)
    window.options_strip.set_option("size", 25)
    for steps, command in zip((-1, 1), SIZE_ACTIONS):
        window._actions[command].trigger()
        assert window.adjust_tool_size(steps) is False
    assert tool.option("size") == fields["size"].value() == 1

    assert fields["tip"].isEnabled()
    assert fields["spacing"].isEnabled()
    fields["tip"].setCurrentIndex(fields["tip"].findData("square"))
    fields["spacing"].setValue(3)
    assert tool.option("tip") == "square"
    assert tool.option("spacing") == 3


def test_the_size_commands_step_each_tools_own_size_by_one_between_its_bounds(window):
    """One unit each way, odd and even alike, clamped by the schema, through
    the triggered actions. Every other tool's options and the document stay
    exactly as they were: a size key is an option edit, not an edit."""
    window._adopt_document(_indexed_document(), None)
    document = window.document
    commands.set_selection(document, Selection.from_rect(Rect(1, 1, 3, 2)))
    pixels = document.layers[0].pixels.copy()
    items = document.history.undo_items()
    selection = document.selection
    for name in SIZE_COMMAND_TARGETS:
        window.select_tool(name)
    window._tools["shapes"].set_option("style", "outline")
    untouched = {name: dict(tool.options) for name, tool in window._tools.items()}
    decrease, increase = (window._actions[command_id] for command_id in SIZE_ACTIONS)

    for name, (option, low, high) in SIZE_COMMAND_TARGETS.items():
        window.select_tool(name)
        tool = window.canvas.tool
        assert _size_actions_enabled(window) == (True, True), name
        tool.set_option(option, low)
        window.options_strip.refresh()
        emitted = _option_emits(window)
        decrease.trigger()
        assert tool.option(option) == low and emitted == [], f"{name} below its floor"
        increase.trigger()
        assert tool.option(option) == low + 1, name
        increase.trigger()
        assert tool.option(option) == low + 2, name
        assert window.options_strip.fields[option].value() == low + 2, name
        tool.set_option(option, high)
        window.options_strip.refresh()
        del emitted[:]
        increase.trigger()
        assert tool.option(option) == high and emitted == [], f"{name} above its ceiling"
        assert _size_actions_enabled(window) == (True, True), "enabled at a bound"
        decrease.trigger()
        assert tool.option(option) == high - 1, name
        assert len(emitted) == 1, "one write, one notification"
        tool.set_option(option, untouched[name][option])
        for other, values in untouched.items():
            assert window._tools[other].options == values, f"{name} moved {other}"

    assert np.array_equal(document.layers[0].pixels, pixels)
    assert document.history.undo_items() == items
    assert document.selection is selection


def test_a_direct_size_call_clamps_large_steps_and_refuses_zero(window):
    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    tool = window.canvas.tool
    tool.set_option("size", 7)

    assert window.adjust_tool_size(0) is False
    assert tool.option("size") == 7
    assert window.adjust_tool_size(1000) is True
    assert tool.option("size") == 65
    assert window.adjust_tool_size(1) is False
    assert window.adjust_tool_size(-1000) is True
    assert tool.option("size") == 1
    assert window.adjust_tool_size(-3) is False
    assert window.adjust_tool_size(3) is True
    assert tool.option("size") == 4


def test_the_large_size_commands_step_by_the_stored_setting_read_at_each_press(
    persistent_window, settings
):
    """Default 5; a changed setting reaches the very next press with no
    rebuild; enabled exactly where the one-unit pair is."""
    from daubed.ui.settings import DEFAULT_TOOL_SIZE_STEP

    window = persistent_window
    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    tool = window.canvas.tool
    tool.set_option("size", 20)
    window.options_strip.refresh()
    decrease = window._actions["tool-size-decrease-large"]
    increase = window._actions["tool-size-increase-large"]

    assert window.tool_size_step == DEFAULT_TOOL_SIZE_STEP == 5
    increase.trigger()
    assert tool.option("size") == 25
    window.set_tool_size_step(12)
    assert settings.tool_size_step == 12
    decrease.trigger()
    assert tool.option("size") == 13
    assert window.options_strip.fields["size"].value() == 13

    window.select_tool("pencil")
    assert (decrease.isEnabled(), increase.isEnabled()) == (False, False)
    window.select_tool("brush")
    assert (decrease.isEnabled(), increase.isEnabled()) == (True, True)

    window.reset_tool_defaults()
    assert settings.tool_size_step == DEFAULT_TOOL_SIZE_STEP


def _alt_wheel(window, delta: int):
    """One Alt+wheel notch to the canvas viewport, the way Qt delivers it, on
    the horizontal axis Qt's xcb plugin moves an Alt notch to."""
    from PyQt5.QtCore import QPoint
    from PyQt5.QtGui import QWheelEvent

    viewport = window.canvas.viewport()
    event = QWheelEvent(
        QPointF(20, 20),
        QPointF(viewport.mapToGlobal(QPoint(20, 20))),
        QPoint(0, 0),
        QPoint(delta, 0),
        Qt.NoButton,
        Qt.AltModifier,
        Qt.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewport, event)
    return event


def test_alt_wheel_over_the_canvas_steps_the_tool_size(window):
    """Alt+wheel's default, end to end."""
    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    tool = window.canvas.tool
    tool.set_option("size", 7)

    for delta, expected in ((120, 8), (-120, 7), (-120, 6)):
        _alt_wheel(window, delta)
        assert tool.option("size") == expected
        assert window.options_strip.fields["size"].value() == expected


def test_pencil_size_wheel_is_consumed_without_resizing_zooming_or_scrolling(window):
    window._adopt_document(_stroke_document("indexed"), None)
    window.select_tool("pencil")
    canvas = window.canvas
    canvas.set_zoom_index(ZOOM_STEPS.index(64.0))
    bars = (canvas.horizontalScrollBar(), canvas.verticalScrollBar())
    for bar in bars:
        assert bar.maximum() > bar.minimum(), "the canvas can really scroll"
        bar.setValue((bar.minimum() + bar.maximum()) // 2)
    before = tuple(bar.value() for bar in bars)
    emitted = _option_emits(window)

    for delta in (120, -120):
        assert _alt_wheel(window, delta).isAccepted()
        assert canvas.tool.option("size") == 1
        assert canvas.scale == 64.0
        assert tuple(bar.value() for bar in bars) == before
    assert emitted == []


def _alt_tap(window, qapp, between=lambda: None):
    """Alt pressed and released on an active window, `between` run while it
    is held; returns the menu bar's active action afterwards."""
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window), "the premise: the window is active"
    QTest.keyPress(window, Qt.Key_Alt, Qt.AltModifier)
    between()
    QTest.keyRelease(window, Qt.Key_Alt, Qt.NoModifier)
    qapp.processEvents()
    return window.menuBar().activeAction()


def _leave_menu_bar_navigation(window, qapp) -> None:
    if window.menuBar().activeAction() is not None:
        QTest.keyClick(window.menuBar(), Qt.Key_Escape)
        qapp.processEvents()


def test_a_bare_alt_tap_opens_the_menu_bar_for_the_keyboard(window, qapp):
    """The harness for the next test, which means nothing unless this passes:
    Fusion's Alt-key navigation arms on a bare Alt press and opens on its
    release, and this platform delivers that."""
    try:
        assert _alt_tap(window, qapp) is not None
    finally:
        _leave_menu_bar_navigation(window, qapp)


# Control: drop the `notch_taken` call from `wheelEvent`: red.
def test_alt_wheel_over_the_canvas_does_not_leave_the_menu_bar_open(window, qapp):
    """The menu bar disarms its Alt tap on a click, a move or a focus change,
    never on a wheel, so without the canvas doing it every Alt+wheel would end
    with the next letter typed opening a menu instead of reaching the tool."""
    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    tool = window.canvas.tool
    tool.set_option("size", 7)
    try:
        active = _alt_tap(window, qapp, lambda: _alt_wheel(window, 120))
        assert tool.option("size") == 8, "the premise: the canvas took the notch"
        assert active is None
    finally:
        _leave_menu_bar_navigation(window, qapp)


def _alt_repeat(window) -> None:
    """One auto-repeat of a held Alt, as Windows sends it: a shortcut override
    then a press, both marked as repeats, to where `QTest.keyPress` sends."""
    from PyQt5.QtGui import QKeyEvent

    for kind in (QEvent.ShortcutOverride, QEvent.KeyPress):
        QApplication.sendEvent(window, QKeyEvent(kind, Qt.Key_Alt, Qt.AltModifier, "", True))


# Control: drop the repeat branch from the canvas's Alt tap guard: red.
def test_a_repeating_alt_after_the_wheel_still_leaves_the_menu_bar_closed(window, qapp):
    """A repeated Alt re-arms the menu bar's tap after the notch disarmed it,
    so the disarm has to follow every repeat until Alt goes up."""
    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    tool = window.canvas.tool
    tool.set_option("size", 7)

    def wheel_then_repeat():
        _alt_wheel(window, 120)
        _alt_repeat(window)
        _alt_repeat(window)

    try:
        active = _alt_tap(window, qapp, wheel_then_repeat)
        assert tool.option("size") == 8, "the premise: the canvas took the notch"
        assert active is None
    finally:
        _leave_menu_bar_navigation(window, qapp)


# Control: never clear the guard (neither on release nor on a fresh press): red.
def test_a_repeating_alt_tap_after_an_alt_wheel_still_opens_the_menu_bar(window, qapp):
    """The wheel gesture ends with its Alt: a later tap with no wheel, held
    long enough to repeat, opens the menu bar as it always did."""
    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    try:
        assert _alt_tap(window, qapp, lambda: _alt_wheel(window, 120)) is None, (
            "the premise: the wheel gesture kept the menu bar closed"
        )
        assert _alt_tap(window, qapp, lambda: _alt_repeat(window)) is not None
    finally:
        _leave_menu_bar_navigation(window, qapp)


# Control: drop the fresh-press clear from the canvas's Alt tap guard: red.
def test_a_fresh_alt_press_ends_a_wheel_gesture_whose_release_was_missed(window, qapp):
    """An Alt released while another program had the keyboard never reaches
    this one; the next real press starts over rather than inheriting it."""
    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window), "the premise: the window is active"
    from PyQt5.QtGui import QKeyEvent

    # Sent by hand rather than through QTest, which would want its release.
    for kind in (QEvent.ShortcutOverride, QEvent.KeyPress):
        QApplication.sendEvent(window, QKeyEvent(kind, Qt.Key_Alt, Qt.AltModifier))
    _alt_wheel(window, 120)
    try:
        assert _alt_tap(window, qapp, lambda: _alt_repeat(window)) is not None
    finally:
        _leave_menu_bar_navigation(window, qapp)


@pytest.mark.parametrize("busy_with", ["operation", "modal"])
def test_a_size_call_is_refused_while_the_window_is_busy(window, monkeypatch, busy_with):
    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    tool = window.canvas.tool
    tool.set_option("size", 7)
    if busy_with == "operation":
        window._operation_running = True
    else:
        _modal_up(monkeypatch)

    assert window.adjust_tool_size(1) is False
    window._actions["tool-size-increase"].trigger()
    assert tool.option("size") == 7


def test_tools_without_a_size_take_no_size_command(window, register_addon_tool):
    """A tolerance, the shared combine mode and an addon's own `size` are
    numbers, but none of them is what these keys mean."""
    from daubed.core.options import IntOption

    register_addon_tool(
        options_schema=lambda self: (IntOption("size", "Size", 1, 9, 3),),
    )
    window._adopt_document(_indexed_document(), None)
    for name, option in (("fill", "tolerance"), ("select", "combine"), ("demo_addon", "size")):
        window.select_tool(name)
        tool = window.canvas.tool
        before = tool.option(option)
        assert _size_actions_enabled(window) == (False, False), name
        assert window.adjust_tool_size(1) is False, name
        assert window.adjust_tool_size(-1) is False, name
        assert tool.option(option) == before, name


def test_filled_shapes_keeps_its_width_and_the_size_commands_live(window):
    """Width stays live on Filled, so the keys do too and move the stored
    Width, ready for a style with an outline."""
    window._adopt_document(_indexed_document(), None)
    window.select_tool("shapes")
    tool = window.canvas.tool
    window.options_strip.set_option("style", "outline")
    tool.set_option("width", 5)
    assert _size_actions_enabled(window) == (True, True)

    window.options_strip.set_option("style", "filled")
    assert _size_actions_enabled(window) == (True, True)
    assert window.adjust_tool_size(1) is True
    assert tool.option("width") == 6
    assert window.options_strip.fields["width"].value() == 6
    assert window.adjust_tool_size(-1) is True
    assert tool.option("width") == 5


def test_the_size_commands_follow_the_document_and_the_tools_availability(window):
    """No document, an Eraser this palette refuses, and closing the last
    document all grey both commands; each way back lights them again."""
    assert window.document is None
    assert _size_actions_enabled(window) == (False, False)
    assert window.adjust_tool_size(1) is False

    refusing = _no_transparent_index_document()
    window.select_tool("brush")
    window._adopt_document(refusing, None)
    window._adopt_document(_indexed_document(), None, append=True)
    assert _size_actions_enabled(window) == (True, True)
    window.select_tool("eraser")
    size = window.canvas.tool.option("size")
    window.activate_document(0)
    assert window.document is refusing
    assert _size_actions_enabled(window) == (False, False)
    assert window.adjust_tool_size(1) is False
    assert window.canvas.tool.option("size") == size
    window.activate_document(1)
    assert _size_actions_enabled(window) == (True, True)

    window.select_tool("fill")
    assert _size_actions_enabled(window) == (False, False)
    window.select_tool("brush")
    assert _size_actions_enabled(window) == (True, True)

    window.close_document(1)
    window.close_document(0)
    assert window.document is None
    assert _size_actions_enabled(window) == (False, False)


# Control: drop the emit from `ToolOptionsStrip.set_option`; the option still
# moves, but the field and the outline stay at 3 and this goes red.
def test_a_size_key_resizes_the_outline_and_keeps_tip_live(window):
    """The field and footprint follow size keys while Tip stays editable."""
    from PyQt5.QtCore import QPointF, QRectF

    window._adopt_document(_indexed_document(), None)
    window.select_tool("brush")
    canvas = window.canvas
    canvas.tool.set_option("size", 3)
    window.options_strip.refresh()
    canvas.zoom_actual()
    for _ in range(12):
        canvas.zoom_in()
    pos = canvas.mapFromScene(QPointF(2.5, 2.5))
    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, QPointF(pos), Qt.NoButton, Qt.NoButton,
                    Qt.NoModifier)
    )
    item = canvas._footprint_item
    assert item.path.boundingRect() == QRectF(0, 0, 3, 3)

    window._actions["tool-size-increase"].trigger()
    assert canvas.tool.option("size") == 4
    assert item.path.boundingRect() == QRectF(0, 0, 4, 4)
    assert window.options_strip.fields["size"].value() == 4

    window._actions["tool-size-decrease"].trigger()
    window._actions["tool-size-decrease"].trigger()
    assert window.options_strip.fields["size"].value() == 2
    assert window.options_strip.fields["tip"].isEnabled() is True
    window._actions["tool-size-increase"].trigger()
    assert canvas.tool.option("size") == 3
    assert window.options_strip.fields["tip"].isEnabled() is True


def test_a_size_key_rewidens_a_pending_shape_and_one_undo_takes_it_back(
    window, qapp, sample_png
):
    window.load_path(sample_png)
    document = window.document
    original = document.layers[0].pixels.copy()
    items = document.history.undo_items()
    block = _pending_shape(window, qapp, style="outline")
    origin = block.origin
    thin = block.mask.copy()
    assert not thin[1, 1], "a width-1 ring leaves the inside uncovered"

    assert window.adjust_tool_size(1) is True
    wide = window.canvas.floating_block
    assert window.canvas.tool.option("width") == 2
    assert window.canvas.tool_is_live is True
    assert wide.mask.shape == thin.shape
    assert wide.mask[1, 1], "the preview re-rendered with a second ring"
    assert wide.origin == origin, "the pending geometry stayed put"
    assert document.history.undo_items() == items
    assert np.array_equal(document.layers[0].pixels, original)

    window.canvas.commit_tool()
    assert len(document.history.undo_items()) == len(items) + 1
    landed = document.layers[0].pixels.copy()
    assert not np.array_equal(landed, original)
    window.undo()
    assert np.array_equal(document.layers[0].pixels, original)


def test_a_pending_line_takes_every_width_step_and_shows_one_by_three(
    window, qapp, sample_png
):
    """Adjacent widths can draw the same line, so the visible check is 1
    against 3, while each single step is still a step."""
    window.load_path(sample_png)
    document = window.document
    window.select_tool("line")
    window.canvas.tool.set_option("width", 1)
    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 2), (7, 2))
    assert window.canvas.tool_is_live is True
    items = document.history.undo_items()
    thin = window.canvas.floating_block.mask.copy()

    assert window.adjust_tool_size(1) is True
    assert window.canvas.tool.option("width") == 2
    assert window.options_strip.fields["width"].value() == 2
    assert window.adjust_tool_size(1) is True
    assert window.canvas.tool.option("width") == 3
    assert window.options_strip.fields["width"].value() == 3
    assert window.canvas.tool_is_live is True
    wide = window.canvas.floating_block.mask
    assert wide.shape != thin.shape or not np.array_equal(wide, thin)
    assert int(wide.sum()) > int(thin.sum()), "a wider line covers more"
    assert document.history.undo_items() == items

    window.canvas.commit_tool()
    assert len(document.history.undo_items()) == len(items) + 1


def test_a_size_key_rerenders_live_text_without_landing_it(window, qapp, monkeypatch):
    window.new_file()
    document = window.document
    window.select_tool("text")
    window.canvas.tool.set_option("size", 10)
    _press_and_type(window.canvas, (5, 5), "Hi")
    assert window.canvas.tool_is_live is True
    items = document.history.undo_items()
    small = window.canvas.floating_block.pixels.copy()

    for _ in range(6):
        assert window.adjust_tool_size(1) is True
    assert window.canvas.tool.option("size") == 16
    assert window.canvas.tool_is_live is True
    assert window.canvas.floating_block.pixels.shape != small.shape
    assert document.history.undo_items() == items


def _held_stroke(window, qapp, points):
    """Press at the first image point and move through the rest, leaving the
    button down. Returns a release callable. Every caller releases."""
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    def at(point):
        return QPointF(canvas.mapFromScene(QPointF(*point)))

    canvas.mousePressEvent(
        QMouseEvent(QEvent.MouseButtonPress, at(points[0]), Qt.LeftButton,
                    Qt.LeftButton, Qt.NoModifier)
    )
    for point in points[1:]:
        canvas.mouseMoveEvent(
            QMouseEvent(QEvent.MouseMove, at(point), Qt.NoButton, Qt.LeftButton,
                        Qt.NoModifier)
        )

    def more(point):
        canvas.mouseMoveEvent(
            QMouseEvent(QEvent.MouseMove, at(point), Qt.NoButton, Qt.LeftButton,
                        Qt.NoModifier)
        )

    def release(point):
        canvas.mouseReleaseEvent(
            QMouseEvent(QEvent.MouseButtonRelease, at(point), Qt.LeftButton,
                        Qt.NoButton, Qt.NoModifier)
        )

    return more, release


def _stroke_document(kind):
    if kind == "indexed":
        entries = np.array(
            [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]],
            dtype=np.uint8,
        )
        return Document(
            size=Size(24, 16),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=np.full((16, 24), 3, np.uint8), name="L0")],
            palette=Palette(entries=entries, trns_length=4),
        )
    pixels = np.zeros((16, 24, 4), np.uint8)
    pixels[..., 2] = 200
    pixels[..., 3] = 255
    return Document(size=Size(24, 16), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


@pytest.mark.parametrize("kind", ["indexed", "truecolour"])
@pytest.mark.parametrize("entry", ["direct", "default", "startup", "legacy-radius"])
def test_pencil_entrypoints_clamp_oversized_sizes_and_paint_one_pixel_lines(
    qapp, settings, entry, kind
):
    from tests.qt_teardown import dispose

    if entry in ("startup", "legacy-radius"):
        settings.tool_defaults = {
            "pencil": {"radius" if entry == "legacy-radius" else "size": 11}
        }
    window = MainWindow(settings=settings)
    try:
        document = _stroke_document(kind)
        window._adopt_document(document, None)
        tool = window.canvas.tool
        assert tool.name == "pencil"
        if entry == "direct":
            tool.set_option("size", 11)
        elif entry == "default":
            window.set_tool_option_default("pencil", "size", 11)
        assert tool.option("size") == 1
        assert window.tool_option_default("pencil", "size") == 1
        if entry in ("startup", "legacy-radius"):
            assert settings.tool_defaults == {
                "pencil": {"size": 23 if entry == "legacy-radius" else 11}
            }, "raw storage is migrated, not generally sanitized"
        before = document.layers[0].pixels.copy()
        value = 1 if kind == "indexed" else (250, 30, 90, 128)
        if kind == "indexed":
            window.palette_panel.strip.set_selected(value)
        else:
            window.colours_panel.set_primary(value)
        _drag_on_canvas(window, qapp, Qt.LeftButton, (4, 8), (16, 8))
        expected = before.copy()
        expected[8, 4:17] = value
        np.testing.assert_array_equal(document.layers[0].pixels, expected)
    finally:
        window.close()
        dispose(qapp, window)


@pytest.mark.parametrize("kind", ["indexed", "truecolour"])
def test_a_pencil_detour_keeps_the_same_brush_options_and_undoable_line(window, qapp, kind):
    document = _stroke_document(kind)
    window._adopt_document(document, None)
    window.select_tool("brush")
    brush = window.canvas.tool
    distinctive = {"size": 17, "hardness": 30, "tip": "square", "spacing": 3}
    for option, value in distinctive.items():
        window.options_strip.set_option(option, value)
    before_options = dict(brush.options)
    before = document.layers[0].pixels.copy()
    value = 1 if kind == "indexed" else (250, 30, 90, 128)
    if kind == "indexed":
        window.palette_panel.strip.set_selected(value)
    else:
        window.colours_panel.set_primary(value)

    window._tool_actions["pencil"].trigger()
    assert window.canvas.tool.option("size") == 1
    _drag_on_canvas(window, qapp, Qt.LeftButton, (4, 8), (16, 8))
    expected = before.copy()
    expected[8, 4:17] = value
    np.testing.assert_array_equal(document.layers[0].pixels, expected)
    assert len(document.history.undo_items()) == 1
    assert document.history.undo_description == "Pencil"

    window._tool_actions["brush"].trigger()
    assert window.canvas.tool is brush
    assert dict(brush.options) == before_options
    for option, value in distinctive.items():
        field = window.options_strip.fields[option]
        read = field.currentData if option == "tip" else field.value
        assert read() == value
    window.undo()
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    window.redo()
    np.testing.assert_array_equal(document.layers[0].pixels, expected)
    assert window.canvas.tool is brush
    assert dict(brush.options) == before_options


#: `(tool, document kind, starting size, step, options)` for the two strokes
#: whose paint path changes with size: a hardness-75 Brush at 3 shrinking to
#: 2 would drop its coverage buffer, and a translucent Recolour at 1 growing
#: to 2 would stop replacing and start blending.
HELD_STROKES = [
    ("brush", "indexed", 3, -1, {"hardness": 75}),
    ("recolour", "truecolour", 1, 1, {}),
]


@pytest.mark.parametrize("route", ["menu", "repeat", "reopen"])
def test_normal_map_does_not_cancel_a_held_pencil_stroke(window, qapp, monkeypatch, route):
    from daubed.ui.operation_dialog import OperationDialog

    document = _stroke_document("truecolour")
    window._adopt_document(document, None)
    window.colours_panel.set_primary((255, 255, 0, 255))
    window.select_tool("pencil")
    window._remember_effect("normal_map", {"depth": 23})
    monkeypatch.setattr(OperationDialog, "exec_", lambda _: QDialog.Rejected)
    _more, release = _held_stroke(window, qapp, [(4, 8), (8, 8)])
    try:
        assert window.canvas.stroke_in_progress
        at_press = document.active_layer.pixels.copy()
        if route == "menu":
            window.run_operation("normal_map")
        else:
            window.repeat_last_effect(reopen=route == "reopen")
        assert window.canvas.stroke_in_progress
        assert window.document is document and len(window._docset) == 1
        assert window.status_message == main_window.FINISH_CANVAS_EDIT
        np.testing.assert_array_equal(document.active_layer.pixels, at_press)
    finally:
        release((8, 8))
    assert len(document.history.undo_items()) == 1


# Control: drop the `stroke_in_progress` test from `adjust_tool_size`; both
# cases go red on the option value at the first assertion after the press.
@pytest.mark.parametrize("name, kind, size, step, extra", HELD_STROKES)
def test_a_size_key_during_a_held_stroke_is_ignored_and_not_queued(
    window, qapp, name, kind, size, step, extra
):
    results = []
    for press_keys in (False, True):
        window._adopt_document(_stroke_document(kind), None, append=True)
        document = window.document
        original = document.layers[0].pixels.copy()
        if kind == "indexed":
            window.palette_panel.strip.set_selected(1)
        else:
            window.colours_panel.set_primary((255, 255, 0, 128))
        window.select_tool(name)
        tool = window.canvas.tool
        tool.set_option("size", size)
        for option, value in extra.items():
            tool.set_option(option, value)
        window.options_strip.refresh()
        more, release = _held_stroke(window, qapp, [(4, 8), (8, 8)])
        try:
            assert window.canvas.stroke_in_progress is True
            if press_keys:
                at_press = document.layers[0].pixels.copy()
                window._actions[SIZE_ACTIONS[step > 0]].trigger()
                assert tool.option("size") == size
                assert window.adjust_tool_size(step) is False
                assert tool.option("size") == size
                assert window.options_strip.fields["size"].value() == size
                assert np.array_equal(document.layers[0].pixels, at_press)
            more((12, 8))
            more((16, 8))
        finally:
            release((16, 8))
        assert window.canvas.stroke_in_progress is False
        assert tool.option("size") == size, "nothing queued for the release"
        assert len(document.history.undo_items()) == 1
        results.append(document.layers[0].pixels.copy())
        window.undo()
        assert np.array_equal(document.layers[0].pixels, original)
        window.redo()

    assert np.array_equal(results[0], results[1]), "the stroke was not disturbed"
    assert window.adjust_tool_size(step) is True, "a key after the release acts"
    assert window.canvas.tool.option("size") == size + step


# Control: have `adjust_tool_size` call `set_tool_option_default` instead of
# the strip's write; the stored default turns 12 and this goes red.
def test_a_size_key_lasts_the_session_and_leaves_the_saved_default(qapp, settings):
    """The size command is a strip edit: it survives tool and document
    switches, a fresh window restarts at the stored default, and only Load
    From Toolbar promotes it."""
    from tests.qt_teardown import dispose

    first = MainWindow(settings=settings)
    try:
        first.set_startup_tool("brush")
        first.set_tool_option_default("brush", "size", 11)
        first._adopt_document(_indexed_document(), None)
        first.select_tool("brush")
        assert first.adjust_tool_size(1) is True
        assert first.canvas.tool.option("size") == 12
        first.select_tool("pencil")
        first._adopt_document(_indexed_document(), None, append=True)
        first.select_tool("brush")
        assert first.canvas.tool.option("size") == 12
        assert first.tool_option_default("brush", "size") == 11
        first.set_keybind("tool-size-increase", 0, "Ctrl+Alt+]")
    finally:
        first.close()
        dispose(qapp, first)

    second = MainWindow(settings=settings)
    try:
        assert second.canvas.tool.option("size") == 11
        assert second.keybinds_for("tool-size-increase") == ("Ctrl+Alt+]",)
        assert second.keybinds_for("tool-size-decrease") == ("[",)
        second._adopt_document(_indexed_document(), None)
        assert second.adjust_tool_size(1) is True
        second.load_tool_defaults_from_toolbar()
    finally:
        second.close()
        dispose(qapp, second)

    third = MainWindow(settings=settings)
    try:
        assert third.canvas.tool.option("size") == 12
        third.set_tool_option_default(
            "brush", "size", TOOL_CLASSES["brush"]().option("size")
        )
        assert "size" not in settings.tool_defaults.get("brush", {})
    finally:
        third.close()
        dispose(qapp, third)


def test_a_window_with_no_settings_still_has_working_options(qapp):
    """`settings=None` means persist nothing, which must not mean crash on
    the way out."""
    window = MainWindow()
    window.select_tool("brush")
    window.options_strip.fields["size"].setValue(5)
    assert window.canvas.tool.option("size") == 5
    window.close()
    window.deleteLater()


def test_a_window_with_no_settings_reports_shipped_tool_defaults(qapp):
    """The dialog reads through these methods precisely so it works against a
    window that persists nothing, so they have to answer, not raise."""
    window = MainWindow()
    try:
        assert window.tool_option_default("pencil", "size") == 1
        assert window.startup_tool == "pencil"
        assert window.default_selection_mode == "replace"
        # And a write applies live without a store to write to.
        window.select_tool("brush")
        window.set_tool_option_default("brush", "size", 9)
        assert window.canvas.tool.option("size") == 9
    finally:
        window.close()
        window.deleteLater()


def test_the_window_opens_on_the_startup_tool_with_nothing_loaded(qapp, settings):
    """**With no document open**, which is the case a test that opened one
    first would pass straight over.

    `_install_tool` runs from `__init__` before anything is loaded, and
    `select_tool` is a direct call the action-enablement gate does not cover.
    That gate is there because tool shortcuts once installed a tool the Tools
    panel refused to offer: two controls disagreeing about the same state,
    with the shortcut winning. Widening which tool the window opens on is the
    change that could reintroduce it, so all three views are asserted to
    agree rather than just the canvas.
    """
    first = MainWindow(settings=settings)
    first.set_startup_tool("wand")
    first.close()
    first.deleteLater()

    second = MainWindow(settings=settings)
    try:
        assert second._document is None, "the case this test exists for"
        assert second.canvas.tool.name == "wand"
        assert second.tools_panel.selected_tool == "wand"
        assert second._tool_actions["wand"].isChecked() is True
        assert second.options_strip.tool is second.canvas.tool
    finally:
        second.close()
        second.deleteLater()


def test_a_document_swap_refuses_or_restores_the_eraser_through_both_surfaces(window):
    """The tab-switch path left unverified when `EraserTool` landed:
    does `activate_document` reach the same two wiring points a palette edit
    does (`ToolsPanel.set_document` via `_hand_out_document`,
    `_update_tool_actions` via `_update_document_actions`), both driven by
    `_rebind_canvas_to`'s call to `_after_history_change`? Answered here
    rather than assumed.
    """
    from daubed.tools.eraser import NO_EMPTY_TO_ERASE_TO

    opaque_entries = np.array([[0, 0, 0, 255], [255, 0, 0, 255]], dtype=np.uint8)
    refusing = Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((4, 4), np.uint8), name="Background")],
        palette=Palette(entries=opaque_entries, trns_length=2),
    )
    allowing = _indexed_document()  # index 0 is fully transparent

    window._adopt_document(refusing, None)
    window._adopt_document(allowing, None, append=True)

    window.activate_document(0)
    assert window.tools_panel.buttons["eraser"].isEnabled() is False
    assert window._tool_actions["eraser"].isEnabled() is False
    assert window._tool_actions["eraser"].statusTip() == NO_EMPTY_TO_ERASE_TO

    window.activate_document(1)
    assert window.tools_panel.buttons["eraser"].isEnabled() is True
    assert window._tool_actions["eraser"].isEnabled() is True
    assert window._tool_actions["eraser"].statusTip() != NO_EMPTY_TO_ERASE_TO


def _no_transparent_index_document() -> Document:
    """Every pixel is index 1, so an erase that fell back to index 0 shows."""
    opaque_entries = np.array(
        [[0, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ones((6, 8), np.uint8), name="Background")],
        palette=Palette(entries=opaque_entries, trns_length=3),
    )


def test_a_swap_to_a_refusing_image_keeps_the_eraser_checked_and_inert(window, qapp):
    """The Eraser stays the selected tool, greyed, rather than the window
    quietly switching tools, and a drag on the canvas then writes nothing and
    records nothing."""
    refusing = _no_transparent_index_document()
    window._adopt_document(refusing, None)
    window._adopt_document(_indexed_document(), None, append=True)
    window.select_tool("eraser")
    window.activate_document(0)
    assert window.document is refusing
    before = refusing.layers[0].pixels.copy()

    button = window.tools_panel.buttons["eraser"]
    assert button.isEnabled() is False
    assert button.isChecked() is True
    assert window._tool_actions["eraser"].isChecked() is True
    assert window.canvas.tool.name == "eraser"

    _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 1), (5, 3))

    np.testing.assert_array_equal(refusing.layers[0].pixels, before)
    assert not refusing.history.can_undo


def test_recolouring_an_entry_transparent_lets_the_eraser_in_and_erase_to_it(
    window, monkeypatch
):
    """Through Recolour Entry, not a reopen: the action and the Tools row
    both un-grey, and the erase that follows writes the entry just made
    transparent."""
    from daubed.tools.eraser import NO_EMPTY_TO_ERASE_TO

    document = _no_transparent_index_document()
    document.layers[0].pixels[:] = 2
    window._adopt_document(document, None)
    action = window._tool_actions["eraser"]
    assert action.isEnabled() is False

    window.palette_panel.strip.set_selected(1)
    monkeypatch.setattr(window, "_ask_for_colour", lambda current, title: (9, 9, 9, 0))
    window.recolour_palette_entry()

    assert action.isEnabled() is True
    assert action.statusTip() != NO_EMPTY_TO_ERASE_TO
    assert window.tools_panel.buttons["eraser"].isEnabled() is True

    window.select_tool("eraser")
    context = window.canvas.tool_context()
    window.canvas.tool.on_press(context, 3, 3)
    window.canvas.tool.on_release(context, 3, 3)
    assert document.layers[0].pixels[3, 3] == 1
    assert document.history.undo_description == "Eraser"


def test_setting_a_startup_tool_does_not_change_the_current_one(qapp, settings):
    """The one preference on the page that is read at next launch. Switching
    the user's tool out from under them because they set a *startup*
    preference is the change nobody asked for."""
    window = MainWindow(settings=settings)
    try:
        assert window.canvas.tool.name == "pencil"
        window.set_startup_tool("wand")
        assert window.canvas.tool.name == "pencil"
        assert window.startup_tool == "wand"
    finally:
        window.close()
        window.deleteLater()


def test_a_startup_tool_no_build_offers_still_leaves_a_tool_installed(
    qapp, settings
):
    """`select_tool` returns early on a name it cannot build and says nothing,
    so a stale config naming a removed tool would otherwise open a window with
    whatever tool it had, which is none."""
    settings.backend.setValue("tools/startup_tool", "no-such-tool")
    window = MainWindow(settings=settings)
    try:
        assert window.canvas.tool is not None
        assert window.canvas.tool.name == "pencil"
    finally:
        window.close()
        window.deleteLater()


def test_a_default_applies_to_a_live_tool_and_its_strip(qapp, settings):
    """Applied now rather than at next use, and the reason is uniformity: a
    tool not yet selected this session would pick a new default up the moment
    it was selected while an already-selected one would not, and the two are
    indistinguishable to the user."""
    window = MainWindow(settings=settings)
    try:
        window.select_tool("brush")
        window.set_tool_option_default("brush", "size", 13)
        assert window.canvas.tool.option("size") == 13
        assert window.options_strip.fields["size"].value() == 13
    finally:
        window.close()
        window.deleteLater()


def test_load_from_toolbar_promotes_the_current_tool_and_prunes(qapp, settings):
    """**Asserted against the raw stored JSON**, not through the property.

    A round trip through `tool_defaults` passes whether or not pruning
    happened, so only the blob discriminates: `spacing` is left at its schema
    default here and must not appear, while `size` must.
    """
    window = MainWindow(settings=settings)
    try:
        window.select_tool("brush")
        window.options_strip.fields["size"].setValue(15)
        assert window.load_tool_defaults_from_toolbar() == "Brush"
        assert settings.backend.value("tools/defaults") == '{"brush": {"size": 15}}'
    finally:
        window.close()
        window.deleteLater()


def test_load_from_toolbar_on_a_selection_tool_takes_the_shared_mode(
    qapp, settings
):
    """The shared mode has no per-tool home to be promoted into, so it is the
    one value this path has to route to its own scalar key."""
    from daubed.core.selection import SelectionMode
    from daubed.tools.select import COMBINE_OPTION

    window = MainWindow(settings=settings)
    try:
        window.select_tool("lasso")
        window.canvas.tool.set_option(COMBINE_OPTION, SelectionMode.SUBTRACT.value)
        window.load_tool_defaults_from_toolbar()
        assert settings.default_selection_mode == SelectionMode.SUBTRACT.value
        assert "lasso" not in settings.tool_defaults
    finally:
        window.close()
        window.deleteLater()


def test_reset_puts_every_default_back_including_the_unbuilt_tools(
    qapp, settings, register_addon_tool
):
    """`owned_options` keeps unbuilt options so a page can render them
    disabled, so an unfiltered reset would raise on the refusing stub's depth
    the moment anyone pressed the button."""
    name = register_refusing_stub(register_addon_tool)
    window = MainWindow(settings=settings)
    try:
        window.set_tool_option_default("pencil", "spacing", 11)
        window.set_default_selection_mode("union")
        window.set_startup_tool("wand")
        window.select_tool(name)  # so an unbuilt option is in `_tools`

        window.reset_tool_defaults()

        assert settings.tool_defaults == {}
        assert window.startup_tool == "pencil"
        assert window.default_selection_mode == "replace"
        assert window.tool_option_default("pencil", "size") == 1
        assert window._tools["pencil"].option("size") == 1
        assert window._tools["pencil"].option("spacing") == 1
    finally:
        window.close()
        window.deleteLater()


def test_a_default_for_a_tool_this_session_lacks_survives_editing_another(
    qapp, tmp_path
):
    """The data loss the preservation branch exists to stop, end to end.

    An entry under a name no tool in this build answers to is most likely a
    tool the user has installed and is not running right now, so erasing it
    means one unrelated edit silently discards every option they ever set for
    anything absent.

    **Asserted on the stored JSON**, not through `tool_defaults`: the property
    round-trips whatever is in the file, so it reads the same whether the
    entry was preserved or written back from a live tool.
    """
    import json

    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import KEY_TOOL_DEFAULTS, WindowSettings

    backend = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    backend.setValue(KEY_TOOL_DEFAULTS, json.dumps({"no-such-tool": {"radius": 2}}))
    window = MainWindow(settings=WindowSettings(backend))
    try:
        window.set_tool_option_default("brush", "size", 11)

        stored = json.loads(backend.value(KEY_TOOL_DEFAULTS))
        assert stored == {"no-such-tool": {"radius": 2}, "brush": {"size": 11}}
    finally:
        window.close()
        window.deleteLater()


def test_a_store_from_before_a_migration_opens_migrated_and_is_written_back_once(qapp, tmp_path):
    """A store from before the stroke tools took a Size: the Brush (the
    startup tool here) opens at 19 for radius 9. Pencil's migrated size 7 is
    retained in storage but clamps to 1. The store holds no radius and no
    Eraser entry, since radius 3 is size 7, its default, and is pruned.
    The Text tool's stored Anti-alias tick opens as Smooth rendering.

    **Asserted on the stored JSON.** Controls: skip the migration in
    `_read_tool_defaults` (the Brush opens at 7, red); skip the write-back
    (the store keeps its radii, red)."""
    import json

    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import KEY_TOOL_DEFAULTS, WindowSettings

    backend = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    backend.setValue(
        KEY_TOOL_DEFAULTS,
        json.dumps({
            "brush": {"radius": 9}, "pencil": {"radius": 3}, "eraser": {"radius": 3},
            "text": {"antialias": True},
        }),
    )
    settings = WindowSettings(backend)
    settings.startup_tool = "brush"
    window = MainWindow(settings=settings)
    try:
        assert window.canvas.tool.name == "brush"
        assert window.canvas.tool.option("size") == 19
        assert window.options_strip.fields["size"].value() == 19
        stored = json.loads(backend.value(KEY_TOOL_DEFAULTS))
        assert stored == {
            "brush": {"size": 19}, "pencil": {"size": 7}, "text": {"rendering": "smooth"},
        }
        window.select_tool("pencil")
        assert window.canvas.tool.option("size") == 1
        assert window.tool_option_default("pencil", "size") == 1
        assert window.options_strip.fields["size"].value() == 1
        window.select_tool("text")
        assert window.canvas.tool.option("rendering") == "smooth"
    finally:
        window.close()
        window.deleteLater()


def test_a_store_with_nothing_to_migrate_is_not_written_at_startup(qapp, tmp_path):
    """A plain startup never rewrites the store. Fixed with an entry the
    writer would prune, so a write shows. Control: write back whatever the
    migration says (the entry is pruned, red)."""
    import json

    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import KEY_TOOL_DEFAULTS, WindowSettings

    raw = json.dumps({"pencil": {"size": 1, "spacing": 3}})
    backend = QSettings(str(tmp_path / "config.ini"), QSettings.IniFormat)
    backend.setValue(KEY_TOOL_DEFAULTS, raw)
    window = MainWindow(settings=WindowSettings(backend))
    try:
        assert window.canvas.tool.option("spacing") == 3
        assert backend.value(KEY_TOOL_DEFAULTS) == raw
    finally:
        window.close()
        window.deleteLater()


def test_reset_leaves_the_entries_for_tools_this_session_lacks(qapp, settings):
    """The button resets what the page shows, and the page cannot show an
    absent tool's options at all. Clearing the whole blob would make Reset All
    the single fastest way to lose settings for everything not loaded."""
    settings.tool_defaults = {"no-such-tool": {"radius": 2}, "pencil": {"size": 11}}
    window = MainWindow(settings=settings)
    try:
        window.reset_tool_defaults()

        assert settings.tool_defaults == {"no-such-tool": {"radius": 2}}
    finally:
        window.close()
        window.deleteLater()


@pytest.fixture
def stub_tool():
    """A tool class for a test to file in the live registry, cleaned up after.

    The teardown is the point rather than tidiness: a stub left in the shared
    registry outlives the test that filed it and turns up in an unrelated
    module, which under this suite's randomised order is a failure nobody can
    reproduce from the report. Cleaned up even when the body raises.

    It declares an option it also keeps, because ownership is the intersection
    of the two: a stub declaring nothing would report no owned options whether
    or not the cache had noticed it, and the test would pass for no reason.
    """
    from daubed.core.options import IntOption
    from daubed.tools import TOOL_REGISTRY
    from daubed.tools.base import Tool

    class StubTool(Tool):
        name = "stub"
        title = "Stub"
        # Required of anything filed after the seal: the panel row it gets is
        # generated, so there is nowhere else for a tip to come from.
        status_tip = "A stub tool, filed by a test rather than shipped."

        def options_schema(self):
            return (IntOption("width", "Width", 1, 9, 3),)

    assert set(StubTool().options) == {"width"}
    try:
        yield StubTool
    finally:
        TOOL_REGISTRY.reset_addons()


def test_a_tool_filed_after_the_window_was_built_still_owns_its_options(
    qapp, settings, stub_tool
):
    """The defaults cache answers from the registry as it is, not as it was.

    Building a window asks which options the startup tool owns, which is what
    used to seal that cache for the rest of the session. Anything filed after
    that point then owned nothing: its stored options were read out of the
    config and dropped again on every load, with no error raised anywhere and
    nothing on screen to show for it. Rebuilding when the registry's
    generation moves is what makes the answer current instead of first.
    """
    from daubed.tools import TOOL_REGISTRY
    from daubed.tools.defaults import owned_options

    window = MainWindow(settings=settings)
    try:
        TOOL_REGISTRY.register(stub_tool)

        assert {option.name for option in owned_options("stub")} == {"width"}
    finally:
        window.close()
        window.deleteLater()


def test_a_window_built_over_an_addon_tool_offers_it_on_every_surface(
    qapp, settings, register_addon_tool
):
    """An addon tool is a first-class tool, at the level a user meets it.

    Panels, menus and the keybind table are all generated as the window is
    built, which is why addons load before it: a tool filed afterwards would
    be in the registry and on no surface at all. The reverse failure is what
    this pins. With a tool in the registry and no row generated for it, the
    panel's own constructor raised `KeyError` before the window existed, so
    "the app starts" and "the row is there" were one question rather than two.

    `_actions` is asserted because `test_commands.py` requires every registry
    row to have an action behind it, and a keybind row with no action is a
    binding that edits nothing while looking exactly like one that works.
    """
    register_addon_tool()
    window = MainWindow(settings=settings)
    try:
        assert "demo_addon" in window.tools_panel.buttons
        assert "tool-demo_addon" in window._actions

        window.select_tool("demo_addon")

        assert window.tools_panel.selected_tool == "demo_addon"
        assert window._actions["tool-demo_addon"].isChecked() is True
    finally:
        window.close()
        window.deleteLater()


def test_a_tool_that_leaves_the_registry_stops_owning_anything(qapp, stub_tool):
    """The other direction, and the one a cache written over rather than
    cleared gets wrong: the name is gone but the entry for it survives the
    rebuild, so it keeps reporting owned options for the rest of the
    session."""
    from daubed.tools import TOOL_REGISTRY
    from daubed.tools.defaults import owned_options

    TOOL_REGISTRY.register(stub_tool)
    assert owned_options("stub")

    TOOL_REGISTRY.reset_addons()

    assert owned_options("stub") == ()


# ----------------------------------------------------------------------
# Selection: menus, the overlay, and the routes into it
# ----------------------------------------------------------------------


def test_select_all_selects_the_whole_image_and_shows_it(window, sample_png):
    window.load_path(sample_png)
    window.select_all()

    assert window.document.selection == Selection.all_of(window.document.size)
    # The canvas is a view: it is told, it never reads the document to find out.
    assert window.canvas.selection == window.document.selection


def test_deselect_clears_the_selection_and_the_overlay(window, sample_png):
    window.load_path(sample_png)
    window.select_all()
    window.deselect()

    assert window.document.selection is None
    assert window.canvas.selection is None
    assert not window.canvas.ants_running


def test_deselect_is_disabled_until_something_is_selected(window, sample_png):
    """Gated on `selection is not None`, not on it covering less than
    everything: "nothing selected" and "all selected" are different states and
    only the second has anything to clear."""
    deselect = window._actions["edit-deselect"]
    assert not deselect.isEnabled()

    window.load_path(sample_png)
    assert not deselect.isEnabled()

    window.select_all()
    assert deselect.isEnabled()

    window.deselect()
    assert not deselect.isEnabled()


def test_select_all_is_disabled_until_a_document_is_open(window, sample_png):
    assert not window._actions["edit-select-all"].isEnabled()
    window.load_path(sample_png)
    assert window._actions["edit-select-all"].isEnabled()


def test_deselecting_twice_records_only_one_edit(window, sample_png):
    """A stray Escape must not fill the undo stack with steps that do nothing
    when taken."""
    window.load_path(sample_png)
    window.select_all()
    window.deselect()
    depth = len(window.document.history.undo_items())
    window.deselect()
    assert len(window.document.history.undo_items()) == depth


def test_escape_on_the_canvas_deselects(window, sample_png):
    """The canvas asks; the window records. Escape reaching straight into the
    document would be an unrecorded edit from a widget that does not own one."""
    window.load_path(sample_png)
    window.select_all()

    window.canvas.deselect_requested.emit()
    assert window.document.selection is None


def test_undoing_a_selection_puts_the_overlay_back(window, sample_png):
    """The overlay has three ways to change (a tool, a menu, an undo), and
    only one of them goes through a stroke."""
    window.load_path(sample_png)
    window.select_all()
    selection = window.document.selection
    window.deselect()
    assert window.canvas.selection is None

    window.undo()
    assert window.document.selection == selection
    assert window.canvas.selection == selection


def test_deselect_with_no_document_does_nothing(window):
    window.deselect()
    assert window.document is None


# ----------------------------------------------------------------------
# Selection area readout: the status bar message, not a permanent widget
# ----------------------------------------------------------------------


def test_select_all_shows_the_selection_s_size_and_pixel_count(window, sample_png):
    window.load_path(sample_png)
    window.select_all()

    size = window.document.size
    assert window.status_message == f"Sel. {size.w}x{size.h}, {size.w * size.h}px"


def test_deselect_clears_the_readout(window, sample_png):
    window.load_path(sample_png)
    window.select_all()
    assert window.status_message != ""

    window.deselect()
    assert window.status_message == ""


def test_undoing_a_selection_restores_the_readout(window, sample_png):
    window.load_path(sample_png)
    window.select_all()
    message = window.status_message
    window.deselect()

    window.undo()
    assert window.status_message == message


def test_a_warning_is_not_stomped_by_a_later_deselect(window, sample_png):
    """Pins section 3's guard on `_show_selection_readout`: a Deselect that
    runs after a save warning must not blank it just because a selection
    readout was showing before the warning arrived. Nothing before this
    plan covered it."""
    window.load_path(sample_png)
    window.select_all()
    window.document.warnings.append("a test warning")
    window._report_warnings(window.document)
    assert window.status_message == "a test warning"

    window.deselect()
    assert window.status_message == "a test warning"


def test_a_pencil_stroke_leaves_the_message_area_alone(window, sample_png):
    """Pins the guard on `_sync_selection`'s tail: it runs on *every* stroke
    via `_after_stroke`, not only on a selection change, so without the guard
    a pencil stroke would re-push the (unchanged) selection message over
    whatever else was showing."""
    window.load_path(sample_png)
    window.select_all()
    window.document.warnings.append("a test warning")
    window._report_warnings(window.document)
    assert window.status_message == "a test warning"

    window.select_tool("pencil")
    window._after_stroke()
    assert window.status_message == "a test warning"


def test_a_live_rect_select_drag_updates_the_message_mid_drag(
    window, sample_png, qapp
):
    """Drives a real drag rather than `select_all()`: a prior defect in this
    codebase's other readouts was invisible precisely because nothing
    exercised a tool-driven change, only the menu actions."""
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    window.load_path(sample_png)
    window.select_tool("select")
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    def at(point):
        return QPointF(canvas.mapFromScene(QPointF(*point)))

    canvas.mousePressEvent(
        QMouseEvent(
            QEvent.MouseButtonPress, at((1, 1)), Qt.LeftButton, Qt.LeftButton,
            Qt.NoModifier,
        )
    )
    canvas.mouseMoveEvent(
        QMouseEvent(
            QEvent.MouseMove, at((4, 3)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
        )
    )
    assert window.status_message == "Sel. 4x3, 12px"

    canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.MouseButtonRelease, at((4, 3)), Qt.LeftButton, Qt.NoButton,
            Qt.NoModifier,
        )
    )
    assert window.status_message == "Sel. 4x3, 12px"
    assert window.document.selection == Selection.from_rect(Rect(1, 1, 4, 3))


def test_escape_mid_drag_restores_the_previous_selection_s_readout(
    window, sample_png, qapp
):
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    window.load_path(sample_png)
    window.select_all()
    previous = window.status_message

    window.select_tool("select")
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    def at(point):
        return QPointF(canvas.mapFromScene(QPointF(*point)))

    canvas.mousePressEvent(
        QMouseEvent(
            QEvent.MouseButtonPress, at((1, 1)), Qt.LeftButton, Qt.LeftButton,
            Qt.NoModifier,
        )
    )
    canvas.mouseMoveEvent(
        QMouseEvent(
            QEvent.MouseMove, at((4, 3)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
        )
    )
    assert window.status_message != previous

    window.canvas.cancel_stroke()
    assert window.status_message == previous


@pytest.mark.parametrize("tool_name", ["select", "ellipse", "lasso", "wand"])
@pytest.mark.parametrize("cancel", [False, True], ids=["release", "cancel"])
@pytest.mark.parametrize("modifiers", [Qt.NoModifier, Qt.ControlModifier], ids=["replace", "add"])
def test_selection_preview_hides_existing_only_for_replace_through_the_window(
    window, qapp, tool_name, cancel, modifiers
):
    """Revert: drop hide_existing at any callback hop, or hide for all modes."""
    window.new_file(Size(16, 12))
    original = Selection.from_rect(Rect(10, 7, 4, 4))
    commands.set_selection(window.document, original)
    window._after_selection_change()
    window.select_tool(tool_name)
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    depth = len(window.document.history.undo_items())
    pixels = window.document.active_layer.pixels.copy()

    def event(kind, point, mods=Qt.NoModifier):
        canvas_event = QMouseEvent(
            kind, QPointF(canvas.mapFromScene(QPointF(*point))),
            Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton,
            Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton,
            mods,
        )
        handler = {
            QEvent.MouseButtonPress: canvas.mousePressEvent,
            QEvent.MouseMove: canvas.mouseMoveEvent,
            QEvent.MouseButtonRelease: canvas.mouseReleaseEvent,
        }[kind]
        handler(canvas_event)

    event(QEvent.MouseButtonPress, (2, 2), modifiers)
    try:
        shown = modifiers == Qt.ControlModifier
        assert canvas._item._shows_committed_selection is shown
        assert canvas.ants_running is shown
        event(QEvent.MouseMove, (5, 2), Qt.AltModifier)
        event(QEvent.MouseMove, (5, 5))
        assert canvas.selection_preview is not None
        assert canvas._item._shows_committed_selection is shown
        assert canvas.ants_running is shown
        assert window.document.selection is original
        assert len(window.document.history.undo_items()) == depth
        if cancel:
            assert canvas.cancel_stroke()
    finally:
        event(QEvent.MouseButtonRelease, (2, 5))

    assert canvas.selection_preview is None
    assert canvas._item._shows_committed_selection
    assert canvas.ants_running
    np.testing.assert_array_equal(window.document.active_layer.pixels, pixels)
    if cancel:
        assert window.document.selection is original
        assert len(window.document.history.undo_items()) == depth
    else:
        assert window.document.selection is not original
        assert len(window.document.history.undo_items()) == depth + 1
        window.undo()
        assert window.document.selection == original


def test_a_shape_drag_previews_without_touching_the_selection_readout(
    window, sample_png, qapp
):
    """Why the Shapes tool previews through the floating-block callback and
    not through the selection band: the band also drives the selection-area
    readout, so a shape drag routed through it would put a selection size in
    the status bar with nothing selected at all.

    Driven through the real widget rather than a hand-built context, because
    the readout is the window's half of that callback and a tool-level test
    cannot see it.
    """
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    window.load_path(sample_png)
    window.select_tool("shapes")
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    def at(point):
        return QPointF(canvas.mapFromScene(QPointF(*point)))

    before = window.status_message
    canvas.mousePressEvent(
        QMouseEvent(
            QEvent.MouseButtonPress, at((1, 1)), Qt.LeftButton, Qt.LeftButton,
            Qt.NoModifier,
        )
    )
    canvas.mouseMoveEvent(
        QMouseEvent(
            QEvent.MouseMove, at((4, 3)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
        )
    )
    # The preview really is up, so the two readout assertions are not vacuous.
    assert canvas.floating_block is not None
    assert window._selection_readout is None
    assert window.status_message == before

    canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.MouseButtonRelease, at((4, 3)), Qt.LeftButton, Qt.NoButton,
            Qt.NoModifier,
        )
    )
    # Pending after the release: still previewed, nothing written yet.
    assert canvas.floating_block is not None
    assert window._selection_readout is None
    assert window.status_message == before
    assert not window.document.history.can_undo

    window.commit_or_deselect()
    assert canvas.floating_block is None
    assert window._selection_readout is None
    assert window.status_message == before
    assert window.document.history.can_undo


def test_the_selection_readout_fits_the_message_area_for_the_dominant_asset_size(
    qapp, sample_png
):
    """Measured: the message area at the default window size has no room for
    the word "Selection" once a document is wide enough, which is why the
    format is `Sel. w x h, n px` instead. This project's own dominant asset
    size, 128x128, fits with margin to spare.
    Read via `currentMessage()` on purpose, unlike the rest of this file:
    that is what the bar actually painted, which is what a too-narrow
    message area would have cut.

    **Themed before construction, not via the shared `window` fixture.**
    The available width is font-metric-sensitive, and theme state leaks
    through the session-wide `QApplication`: whatever an alphabetically-
    earlier module left behind can flip it depending on run order. 128x128
    has margin enough that this is the only guard it needs, unlike the
    near-boundary sizes this file deliberately does not pin an exact
    fits-or-elides outcome for.
    """
    apply_theme(qapp)
    window = MainWindow()
    try:
        _laid_out(window)
        window.load_path(sample_png)
        window._show_selection_readout(Selection.all_of(Size(128, 128)))
        shown = window.statusBar().currentMessage()
        assert shown == "Sel. 128x128, 16384px"
        assert "…" not in shown
    finally:
        window.close()
        window.deleteLater()


def test_a_hover_tip_clearing_wipes_the_readout_until_the_next_selection_change(
    window, sample_png
):
    """Accepted limitation, the same one the rotation readout already has:
    `statusTip` routes straight to `showMessage`/`clearMessage`, bypassing
    `_show_status_message` entirely, so a hover tip ending wipes a
    no-timeout readout with nothing to restore it until the selection next
    changes."""
    window.load_path(sample_png)
    window.select_all()
    assert window.status_message != ""

    window.statusBar().showMessage("")  # what ending a hover tip does
    assert window.status_message == ""


def test_a_non_rectangular_selection_reports_its_pixel_count_not_the_bounding_box_area(
    window, sample_png
):
    """The headline test of the pilot. `_format_selection` must read
    `selection.pixel_count`, not `bounds.w * bounds.h`: every other readout
    test in this file uses a rectangle, where the two are equal by
    definition, so none of them would notice a regression to the bounding
    box. Same ring shape as `test_selection.py`'s own hole fixture."""
    window.load_path(sample_png)
    mask = np.ones((6, 6), dtype=bool)
    mask[2:4, 2:4] = False
    selection = Selection.from_mask(Rect(0, 0, 6, 6), mask)
    commands.set_selection(window.document, selection)
    window._after_selection_change()

    assert selection.pixel_count == 6 * 6 - 4
    assert window.status_message == f"Sel. 6x6, {selection.pixel_count}px"


def test_an_ellipse_drag_reports_its_actual_pixel_count(window, sample_png, qapp):
    """A live drag through `_on_selection_preview`, unlike the committed
    selection above. An ellipse mask is not its own bounding box either, so
    this also happens to catch the same bounding-box mutation, on a
    different route."""
    window.load_path(sample_png)
    window.select_tool("ellipse")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 0), (5, 5))

    selection = window.document.selection
    assert selection is not None
    assert selection.pixel_count < selection.bounds.w * selection.bounds.h
    b = selection.bounds
    assert window.status_message == f"Sel. {b.w}x{b.h}, {selection.pixel_count}px"


def test_a_lasso_drag_reports_its_actual_pixel_count(window, sample_png, qapp):
    """Also through `_on_selection_preview`, with a genuine polygon rather
    than a two-point drag: `_region_for` returns `None` under three points,
    so a straight `_drag_on_canvas` press-move-release cannot exercise this
    tool at all."""
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    window.load_path(sample_png)
    window.select_tool("lasso")
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    def at(point):
        return QPointF(canvas.mapFromScene(QPointF(*point)))

    points = [(1, 1), (6, 1), (3, 5)]
    canvas.mousePressEvent(
        QMouseEvent(
            QEvent.MouseButtonPress, at(points[0]), Qt.LeftButton, Qt.LeftButton,
            Qt.NoModifier,
        )
    )
    for point in points[1:]:
        canvas.mouseMoveEvent(
            QMouseEvent(
                QEvent.MouseMove, at(point), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
            )
        )
    canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.MouseButtonRelease, at(points[-1]), Qt.LeftButton, Qt.NoButton,
            Qt.NoModifier,
        )
    )

    selection = window.document.selection
    assert selection is not None
    assert selection.pixel_count < selection.bounds.w * selection.bounds.h
    b = selection.bounds
    assert window.status_message == f"Sel. {b.w}x{b.h}, {selection.pixel_count}px"


def test_a_wand_press_reports_through_the_committed_route(window, sample_png, qapp):
    """The wand holds its region through the press like the drag tools, and
    the readout after the release is the committed selection's, arriving
    through `_sync_selection` once the release has recorded it."""
    window.load_path(sample_png)
    window.select_tool("wand")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 0), (0, 0))

    selection = window.document.selection
    assert selection is not None
    b = selection.bounds
    assert window.status_message == f"Sel. {b.w}x{b.h}, {selection.pixel_count}px"


def _press_wand_on_canvas(window, qapp, point=(0, 0), modifiers=Qt.NoModifier):
    """Press the left button on the canvas at an image point, holding
    `modifiers` for the press alone, and return a callable that releases it
    there with none."""
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    at = QPointF(canvas.mapFromScene(QPointF(*point)))
    canvas.mousePressEvent(
        QMouseEvent(QEvent.MouseButtonPress, at, Qt.LeftButton, Qt.LeftButton, modifiers)
    )

    def release():
        canvas.mouseReleaseEvent(
            QMouseEvent(
                QEvent.MouseButtonRelease, at, Qt.LeftButton, Qt.NoButton, Qt.NoModifier
            )
        )

    return release


def test_escape_during_a_wand_press_cancels_it_with_no_history_item(
    window, sample_png, qapp
):
    """**Named control.** Press, Escape, release: the press held its region
    rather than recording it, so Escape leaves nothing behind for Undo."""
    from PyQt5.QtGui import QKeyEvent

    window.load_path(sample_png)
    window.select_tool("wand")
    document = window.document
    items = len(document.history.undo_items())

    release = _press_wand_on_canvas(window, qapp)
    assert document.selection is None, "a press alone records nothing"
    window.canvas.keyPressEvent(
        QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    )
    release()

    assert document.selection is None
    assert len(document.history.undo_items()) == items


def test_holding_the_wand_shows_its_region_and_size_then_the_release_lands_it(
    window, sample_png, qapp
):
    """While held: the canvas carries the region as a preview and the status
    bar reports its size, with nothing selected yet. On release the same
    region is selected and Edit > Undo names the step.

    Revert: drop the readout call from `_on_selection_preview`. The status bar
    says nothing about the region until the release.
    """
    window.load_path(sample_png)
    window.select_tool("wand")
    # Global, so the region is every index-0 pixel rather than one lone cell.
    window.canvas.tool.set_option("match", "global")
    document = window.document
    items = len(document.history.undo_items())

    release = _press_wand_on_canvas(window, qapp)
    held = window.canvas.selection_preview
    assert held is not None
    assert held.pixel_count == int((document.layers[0].pixels == 0).sum()) > 1
    assert document.selection is None
    b = held.bounds
    assert window.status_message == f"Sel. {b.w}x{b.h}, {held.pixel_count}px"
    release()

    assert window.canvas.selection_preview is None
    assert document.selection == held
    assert len(document.history.undo_items()) == items + 1
    assert window._actions["edit-undo"].text() == "&Undo Select"


@pytest.mark.parametrize("released", [True, False])
def test_focus_loss_during_a_wand_press_cancels_it_like_a_drag(
    window, sample_png, qapp, released
):
    """**Named control.** The wand is never live, so losing focus mid-press
    cancels it as an ordinary stroke whether or not a release follows, and
    leaves nothing stroking for a later press to inherit."""
    from PyQt5.QtGui import QFocusEvent

    window.load_path(sample_png)
    window.select_tool("wand")
    document = window.document
    items = len(document.history.undo_items())

    release = _press_wand_on_canvas(window, qapp)
    assert not window.canvas.tool_is_live
    window.canvas.focusOutEvent(QFocusEvent(QFocusEvent.FocusOut))
    if released:
        release()

    assert document.selection is None
    assert len(document.history.undo_items()) == items
    assert not window.canvas._stroking
    assert window.canvas.tool._anchor is None


# ----------------------------------------------------------------------
# A strip edit re-runs the last Wand click
# ----------------------------------------------------------------------
#
# A red ramp, one column per shade 40 steps apart, then greys: from a seed in
# column 1, 16 % (41 steps) takes columns 0..2 and 32 % (82 steps) 0..3.

RAMP_THREE = 16
RAMP_FOUR = 32


def _ramp_document() -> Document:
    row = [(40 * (i + 1), 10 * i, 10 * i, 255) for i in range(6)]
    row += [(v, v, v, 255) for v in (30, 90, 160, 230)]
    pixels = np.array([row, row], dtype=np.uint8)
    return Document(
        size=Size(10, 2), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _ramp_columns(*xs) -> Selection:
    mask = np.zeros((2, 10), dtype=bool)
    mask[:, list(xs)] = True
    span = bounding_rect_of_mask(mask)
    return Selection.from_mask(span, mask[span.slices()])


def _open_ramp_with_the_wand(window, tmp_path):
    from daubed.io import daub_doc

    path = tmp_path / "ramp.daub"
    daub_doc.save(_ramp_document(), path)
    window.load_path(path)
    window.select_tool("wand")
    return path


def _wand_click(window, qapp, x):
    """A canvas click on column `x`, at the pixel's corner: a centre point
    rounds into the next column on the way to view coordinates."""
    _press_wand_on_canvas(window, qapp, (x, 0))()


def _drain_rerun(window, qapp, seconds: float = 5.0) -> None:
    import time

    deadline = time.monotonic() + seconds
    while window._rerun_timer.isActive():
        assert time.monotonic() < deadline, "re-run still pending"
        QTest.qWait(5)
    qapp.processEvents()


# Control: dropping `_after_stroke()` from `_rerun_last_gesture` left the
# canvas's selection and Copy's enabled state stale; red.
def test_a_strip_tolerance_edit_redraws_the_wand_click_in_place(window, qapp, tmp_path):
    _open_ramp_with_the_wand(window, tmp_path)
    document = window.document
    _wand_click(window, qapp, 1)
    rows = window.history_panel.list.count()
    assert document.selection == _ramp_columns(1)

    window.options_strip.fields["tolerance"].setValue(RAMP_THREE)
    _drain_rerun(window, qapp)
    assert document.selection == _ramp_columns(0, 1, 2)
    assert window.canvas.selection == document.selection
    assert window.history_panel.list.count() == rows

    # Mode does not re-run. A Subtract click on column 2 at 16 % takes 1..3
    # out, leaving 0, and its re-tune to 32 % takes 0..4: nothing is left.
    mode = window.options_strip.fields["combine"]
    mode.setCurrentIndex(mode.findData(SelectionMode.SUBTRACT.value))
    _drain_rerun(window, qapp)
    assert document.selection == _ramp_columns(0, 1, 2)
    _wand_click(window, qapp, 2)
    assert document.selection == _ramp_columns(0)
    assert window._actions["edit-copy"].isEnabled() is True

    window.options_strip.fields["tolerance"].setValue(RAMP_FOUR)
    _drain_rerun(window, qapp)
    assert document.selection is None
    assert window.canvas.selection is None
    assert window._actions["edit-copy"].isEnabled() is False


def _open_islands(window, tmp_path, tool, kind="indexed"):
    """The Fill tests' islands, saved and opened, with `tool` chosen."""
    from daubed.io import daub_doc
    from tests.test_fill_tool import islands_doc

    path = tmp_path / f"islands-{kind}.daub"
    daub_doc.save(islands_doc(kind), path)
    window.load_path(path)
    window.select_tool(tool)
    return window.document


def _mask_of(document) -> np.ndarray:
    if document.selection is None:
        return np.zeros((document.size.h, document.size.w), dtype=bool)
    return document.selection.to_mask(document.size)


def test_a_real_shift_wand_click_selects_every_island_and_a_strip_edit_keeps_it_global(
    window, qapp, tmp_path
):
    """Shift for the press only: A and B selected, the readout and Copy
    following, one History row, the Match control still on Contiguous. A
    Tolerance edit afterwards takes C too, in that row. A plain click is
    local again, and Ctrl+Shift and Alt+Shift add and take away every match."""
    from tests.test_fill_tool import (
        ISLAND_NEAR_PERCENT,
        SLOT_A,
        SLOT_B,
        SLOT_C,
        island_cells,
    )

    document = _open_islands(window, tmp_path, "wand")
    rows = window.history_panel.list.count()
    _press_wand_on_canvas(window, qapp, (3, 3), Qt.ShiftModifier)()
    np.testing.assert_array_equal(_mask_of(document), island_cells(SLOT_A, SLOT_B))
    selection = document.selection
    b = selection.bounds
    assert window.status_message == f"Sel. {b.w}x{b.h}, {selection.pixel_count}px"
    assert selection.pixel_count == 18
    assert window._actions["edit-copy"].isEnabled() is True
    assert window.history_panel.list.count() == rows + 1
    match = window.options_strip.fields["match"]
    assert match.currentData() == "contiguous"
    assert window.canvas.tool.option("match") == "contiguous"

    window.options_strip.fields["tolerance"].setValue(ISLAND_NEAR_PERCENT)
    _drain_rerun(window, qapp)
    np.testing.assert_array_equal(_mask_of(document), island_cells(SLOT_A, SLOT_B, SLOT_C))
    assert window.canvas.selection == document.selection
    assert window.history_panel.list.count() == rows + 1

    window.options_strip.fields["tolerance"].setValue(0)
    _drain_rerun(window, qapp)
    _press_wand_on_canvas(window, qapp, (3, 3))()
    np.testing.assert_array_equal(_mask_of(document), island_cells(SLOT_A))
    _press_wand_on_canvas(window, qapp, (3, 3), Qt.ControlModifier | Qt.ShiftModifier)()
    np.testing.assert_array_equal(_mask_of(document), island_cells(SLOT_A, SLOT_B))
    _press_wand_on_canvas(window, qapp, (3, 3), Qt.AltModifier | Qt.ShiftModifier)()
    assert document.selection is None
    assert window._actions["edit-copy"].isEnabled() is False


# Control: dropping `forget_rerun()` from `set_tool_option_default` let the
# Mode edit re-run the old click at the Settings value; red.
def test_a_settings_default_or_reset_all_ends_the_re_tune_window(window, qapp, tmp_path):
    _open_ramp_with_the_wand(window, tmp_path)
    document = window.document
    _wand_click(window, qapp, 1)
    items = document.history.undo_items()

    window.set_tool_option_default("wand", "tolerance", RAMP_FOUR)
    _drain_rerun(window, qapp)
    mode = window.options_strip.fields["combine"]
    mode.setCurrentIndex(mode.findData(SelectionMode.UNION.value))
    _drain_rerun(window, qapp)
    assert document.selection == _ramp_columns(1)
    window.options_strip.fields["tolerance"].setValue(RAMP_THREE)
    _drain_rerun(window, qapp)
    assert document.selection == _ramp_columns(1)
    assert document.history.undo_items() == items

    mode.setCurrentIndex(mode.findData(SelectionMode.REPLACE.value))
    _wand_click(window, qapp, 1)
    clicked = document.selection
    items = document.history.undo_items()
    window.reset_tool_defaults()
    mode = window.options_strip.fields["combine"]
    mode.setCurrentIndex(mode.findData(SelectionMode.UNION.value))
    _drain_rerun(window, qapp)
    assert document.selection is clicked
    assert document.history.undo_items() == items


def test_a_strip_edit_after_switching_away_and_back_re_runs_nothing(
    window, qapp, tmp_path
):
    _open_ramp_with_the_wand(window, tmp_path)
    document = window.document
    _wand_click(window, qapp, 1)
    items = document.history.undo_items()

    window.select_tool("select")
    window.select_tool("wand")
    window.options_strip.fields["tolerance"].setValue(RAMP_THREE)
    _drain_rerun(window, qapp)
    assert document.selection == _ramp_columns(1)
    assert document.history.undo_items() == items


def _modal_up(monkeypatch):
    """`QApplication.activeModalWidget` answering a stand-in until cleared."""
    up = [object()]
    monkeypatch.setattr(QApplication, "activeModalWidget", staticmethod(lambda: up[0]))
    return up


# Control: removing the busy guard from `_rerun_last_gesture` re-ran inside
# both, for the operation and for the modal; red.
@pytest.mark.parametrize("busy_with", ["operation", "modal"])
def test_a_re_run_waits_while_the_window_is_busy(
    window, qapp, tmp_path, monkeypatch, busy_with
):
    _open_ramp_with_the_wand(window, tmp_path)
    document = window.document
    _wand_click(window, qapp, 1)
    clicked = document.selection
    items = document.history.undo_items()
    window.canvas.tool.set_option("tolerance", RAMP_THREE)

    if busy_with == "operation":
        window._operation_running = True
    else:
        modal = _modal_up(monkeypatch)
    # Called once, directly: a drain would never end while it keeps re-arming.
    window._rerun_last_gesture()
    assert document.selection is clicked
    assert document.history.undo_items() == items
    assert window._rerun_timer.isActive()

    if busy_with == "operation":
        window._operation_running = False
    else:
        modal[0] = None
    _drain_rerun(window, qapp)
    assert document.selection == _ramp_columns(0, 1, 2)
    assert len(document.history.undo_items()) == len(items)


def test_the_re_run_interval_follows_the_expected_cost(window, tmp_path):
    """Both halves count: the tool's own compute and the window's refresh."""
    _open_ramp_with_the_wand(window, tmp_path)
    tool = window.canvas.tool
    budget = main_window.RERUN_SYNC_BUDGET_MS

    def interval(tool_ms, refresh_ms):
        tool.rerun_cost_ms = tool_ms
        window._rerun_refresh_ms = refresh_ms
        window._schedule_rerun()
        window._rerun_timer.stop()
        return window._rerun_timer.interval()

    assert interval(budget - 10, 10) == 0
    assert interval(budget - 10, 11) == main_window.RERUN_SETTLE_MS
    assert interval(budget + 1, 0) == main_window.RERUN_SETTLE_MS


# Control: dropping `_flush_pending_rerun()` from `_write_to` saved the click's
# selection and left the document dirty once the timer fired; red.
def test_a_save_with_a_re_run_pending_writes_the_re_tuned_selection(
    window, qapp, tmp_path
):
    from daubed.io import daub_doc

    path = _open_ramp_with_the_wand(window, tmp_path)
    document = window.document
    _wand_click(window, qapp, 1)
    window.options_strip.fields["tolerance"].setValue(RAMP_THREE)
    assert window._rerun_timer.isActive()

    assert window.save_file() is True
    _drain_rerun(window, qapp)
    assert daub_doc.load(path).selection == _ramp_columns(0, 1, 2)
    assert document.history.is_clean


# Control: dropping `_flush_pending_rerun()` from `_activate_tool`, or from
# `activate_document`, lost the pending edit; red.
@pytest.mark.parametrize("switch", ["tool", "document"])
def test_a_switch_with_a_re_run_pending_lands_it_first(window, qapp, tmp_path, switch):
    from daubed.io import daub_doc

    other = tmp_path / "other.daub"
    daub_doc.save(_ramp_document(), other)
    window.load_path(other)
    _open_ramp_with_the_wand(window, tmp_path)
    document = window.document
    _wand_click(window, qapp, 1)
    items = len(document.history.undo_items())
    window.options_strip.fields["tolerance"].setValue(RAMP_THREE)
    assert window._rerun_timer.isActive()

    if switch == "tool":
        window.select_tool("select")
    else:
        window.activate_document(
            next(i for i, entry in enumerate(window._docset) if entry.document is not document)
        )
    _drain_rerun(window, qapp)
    assert document.selection == _ramp_columns(0, 1, 2)
    assert len(document.history.undo_items()) == items


# Control: dropping `_flush_pending_rerun()` from `close_document`, or from
# `closeEvent`, read the saved click as clean and closed with no prompt; red.
@pytest.mark.parametrize("close", ["tab", "window"])
def test_a_close_with_a_re_run_pending_asks_about_it(window, qapp, tmp_path, prompt, close):
    _open_ramp_with_the_wand(window, tmp_path)
    document = window.document
    _wand_click(window, qapp, 1)
    document.history.mark_clean()
    window.options_strip.fields["tolerance"].setValue(RAMP_THREE)
    assert window._rerun_timer.isActive()
    asked = prompt.calls

    if close == "tab":
        window.close_document(window._docset.active_index)
    else:
        window.close()
    assert prompt.calls == asked + 1


# ----------------------------------------------------------------------
# A strip edit or a colour change re-runs the last fill
# ----------------------------------------------------------------------

FILL_COLOUR = (12, 200, 90, 255)


def _ramp_fill_columns(document, colour=FILL_COLOUR) -> list[int]:
    hit = (document.layers[0].pixels == np.array(colour, dtype=np.uint8)).all(axis=2)
    assert (hit[0] == hit[1]).all()
    return [int(x) for x in np.flatnonzero(hit[0])]


def _filled_ramp_in_window(window, qapp, tmp_path):
    _open_ramp_with_the_wand(window, tmp_path)
    window.select_tool("fill")
    window.colours_panel.set_primary(FILL_COLOUR)
    _drain_rerun(window, qapp)
    _wand_click(window, qapp, 1)
    assert _ramp_fill_columns(window.document) == [1]
    return window.document


# Control: dropping `_after_stroke()` from `_rerun_last_gesture` left the
# layer thumbnail showing the narrow fill; red.
def test_a_strip_tolerance_edit_redraws_the_fill_in_place(window, qapp, tmp_path):
    document = _filled_ramp_in_window(window, qapp, tmp_path)
    rows = window.history_panel.list.count()
    thumbnail = _layer_icon_bytes(window, 0)

    window.options_strip.fields["tolerance"].setValue(RAMP_THREE)
    _drain_rerun(window, qapp)
    assert _ramp_fill_columns(document) == [0, 1, 2]
    assert window.history_panel.list.count() == rows
    shown = _layer_icon_bytes(window, 0)
    assert shown != thumbnail
    window._after_stroke()
    assert _layer_icon_bytes(window, 0) == shown


def test_a_real_shift_fill_takes_every_island_and_a_strip_edit_keeps_it_global(
    window, qapp, tmp_path
):
    """Shift for the press only: A and B take the colour as one History row,
    and a Tolerance edit after it takes C in that same row. The next plain
    click fills D alone, and the stored Fill options gained nothing."""
    from tests.test_fill_tool import (
        ISLAND_NEAR_PERCENT,
        SLOT_A,
        SLOT_B,
        SLOT_C,
        SLOT_D,
        island_cells,
    )

    document = _open_islands(window, tmp_path, "fill", kind="rgba")
    window.colours_panel.set_primary(FILL_COLOUR)
    _drain_rerun(window, qapp)
    stored = window.canvas.tool.options
    rows = window.history_panel.list.count()

    def painted():
        return (document.layers[0].pixels == np.array(FILL_COLOUR, dtype=np.uint8)).all(axis=2)

    _press_wand_on_canvas(window, qapp, (3, 3), Qt.ShiftModifier)()
    np.testing.assert_array_equal(painted(), island_cells(SLOT_A, SLOT_B))
    assert window.history_panel.list.count() == rows + 1

    window.options_strip.fields["tolerance"].setValue(ISLAND_NEAR_PERCENT)
    _drain_rerun(window, qapp)
    np.testing.assert_array_equal(painted(), island_cells(SLOT_A, SLOT_B, SLOT_C))
    assert window.history_panel.list.count() == rows + 1

    _press_wand_on_canvas(window, qapp, (3, 8))()
    np.testing.assert_array_equal(painted(), island_cells(SLOT_A, SLOT_B, SLOT_C, SLOT_D))
    assert window.history_panel.list.count() == rows + 2
    assert set(window.canvas.tool.options) == set(stored)


def test_a_primary_colour_change_re_colours_the_last_fill_in_place(window, qapp, tmp_path):
    document = _filled_ramp_in_window(window, qapp, tmp_path)
    rows = window.history_panel.list.count()
    window.options_strip.fields["tolerance"].setValue(RAMP_THREE)
    _drain_rerun(window, qapp)

    window.colours_panel.set_primary((1, 2, 3, 255))
    _drain_rerun(window, qapp)
    assert _ramp_fill_columns(document) == []
    assert _ramp_fill_columns(document, (1, 2, 3, 255)) == [0, 1, 2]
    assert window.history_panel.list.count() == rows


# Controls: dropping the strip's `selected` connection to `_schedule_rerun`
# left the fill index 2; dropping `has_rerun` from Enter's enabled rule left
# `edit-commit` disabled after the fill; red.
def test_a_palette_pick_re_colours_the_fill_and_enter_ends_that(
    window, qapp, sample_png, monkeypatch
):
    asked = []
    monkeypatch.setattr(window, "_ask_for_colour", lambda *args: asked.append(args))
    _shown_and_active(window)
    window.load_path(sample_png)
    document = window.document
    assert document.selection is None
    strip = window.palette_panel.strip
    window.select_tool("fill")
    strip.set_selected(2)
    _drain_rerun(window, qapp)
    pixels = document.layers[0].pixels
    assert pixels[0, 1] == 1
    _wand_click(window, qapp, 1)
    assert pixels[0, 1] == 2
    rows = window.history_panel.list.count()
    commit = window._actions["edit-commit"]
    assert commit.isEnabled() is True

    strip.set_selected(0)
    _drain_rerun(window, qapp)
    assert pixels[0, 1] == 0
    assert window.history_panel.list.count() == rows

    strip.setFocus(Qt.OtherFocusReason)
    qapp.processEvents()
    QTest.keyClick(strip, Qt.Key_Return)
    qapp.processEvents()
    assert asked == []
    assert commit.isEnabled() is False

    before = pixels.copy()
    strip.set_selected(1)
    _drain_rerun(window, qapp)
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert window.history_panel.list.count() == rows


# Control: adding the drawing value to the Wand's re-run inputs made the
# palette pick flood again; red.
def test_a_palette_pick_after_a_wand_click_neither_floods_nor_records(
    window, qapp, sample_png, monkeypatch
):
    from daubed.tools import select as select_module

    window.load_path(sample_png)
    document = window.document
    window.select_tool("wand")
    _wand_click(window, qapp, 1)
    selection = document.selection
    items = document.history.undo_items()
    assert selection is not None
    real = select_module.matching_pixels
    floods = []

    def counting(*args, **kwargs):
        floods.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(select_module, "matching_pixels", counting)
    window.palette_panel.strip.set_selected(2)
    _drain_rerun(window, qapp)
    assert floods == []
    assert document.selection is selection
    assert document.history.undo_items() == items


# Control: dropping `_update_commit_action()` from `_activate_tool` left Enter
# lit with no window open; red.
def test_switching_away_from_the_fill_greys_enter(window, qapp, tmp_path):
    _filled_ramp_in_window(window, qapp, tmp_path)
    window.deselect()
    commit = window._actions["edit-commit"]
    assert commit.isEnabled() is True
    window.select_tool("pencil")
    assert commit.isEnabled() is False


def test_a_wand_click_lights_enter_with_no_selection_left_to_clear(window, qapp, tmp_path):
    """A Subtract click that empties the selection still leaves a re-tune
    window, so Enter has a job; any recorded edit then closes it."""
    _open_ramp_with_the_wand(window, tmp_path)
    document = window.document
    _wand_click(window, qapp, 1)
    mode = window.options_strip.fields["combine"]
    mode.setCurrentIndex(mode.findData(SelectionMode.SUBTRACT.value))
    _drain_rerun(window, qapp)
    _wand_click(window, qapp, 1)
    assert document.selection is None
    assert window.canvas.tool.has_rerun is True
    assert window._actions["edit-commit"].isEnabled() is True
    window.undo()
    assert window.canvas.tool.has_rerun is False


def _type_and_return(qapp, widget, text) -> None:
    widget.setFocus(Qt.OtherFocusReason)
    qapp.processEvents()
    widget.selectAll()
    QTest.keyClicks(widget, text)
    QTest.keyClick(widget, Qt.Key_Return)
    qapp.processEvents()


# Control: dropping `claim_return` from the hex field let Enter end the window
# first, so the typed colour never re-coloured the fill; red.
def test_return_in_the_hex_field_re_colours_the_fill_rather_than_ending_it(
    window, qapp, tmp_path
):
    _shown_and_active(window)
    document = _filled_ramp_in_window(window, qapp, tmp_path)
    rows = window.history_panel.list.count()
    _type_and_return(qapp, window.colours_panel.hex_edit, "0000FFFF")
    _drain_rerun(window, qapp)
    assert _ramp_fill_columns(document, (0, 0, 255, 255)) == [1]
    assert window.history_panel.list.count() == rows


# Control: dropping the delegate's `createEditor` claim sent Return to Enter,
# and the rename never landed; red.
def test_return_in_the_layer_rename_editor_lands_the_rename_after_a_fill(
    window, qapp, tmp_path
):
    _shown_and_active(window)
    document = _filled_ramp_in_window(window, qapp, tmp_path)
    rows = window.layers_panel.list
    rows.setFocus(Qt.OtherFocusReason)
    rows.editItem(rows.item(0))
    qapp.processEvents()
    _type_and_return(qapp, QApplication.focusWidget(), "Sky")
    assert document.layers[0].name == "Sky"


def _shown_wheel_dock(window):
    dock = window.colour_wheel_dock
    dock.show()
    dock.raise_()
    return dock


@pytest.mark.parametrize(
    "spin",
    [
        lambda window: window.palette_preview_dock.first_spin,
        lambda window: window.palette_preview_dock.last_spin,
        lambda window: window.palette_preview_dock.speed_spin,
        lambda window: _shown_wheel_dock(window).fields["v"].spin,
        lambda window: _shown_wheel_dock(window).fields["a"].spin,
        lambda window: _shown_wheel_dock(window).hex_edit,
    ],
    ids=["cycle-first", "cycle-last", "cycle-speed", "wheel-v", "wheel-a", "wheel-hex"],
)
def test_a_dock_spin_box_keeps_return_while_enter_is_lit(window, qapp, tmp_path, spin):
    """No assertion on what the box does with the key, only that Enter's
    action does not take it: the re-tune window is still open after."""
    _shown_and_active(window)
    _filled_ramp_in_window(window, qapp, tmp_path)
    box = spin(window)
    box.parentWidget().window().show()
    QApplication.setActiveWindow(box.window())
    box.setFocus(Qt.OtherFocusReason)
    qapp.processEvents()
    assert box.hasFocus()
    QTest.keyClick(box, Qt.Key_Return)
    qapp.processEvents()
    assert window.canvas.tool.has_rerun is True


def test_redoing_a_selection_restores_the_readout(window, sample_png):
    window.load_path(sample_png)
    window.select_all()
    message = window.status_message
    window.undo()

    window.redo()
    assert window.status_message == message


def test_a_large_selection_s_readout_reads_sensibly_through_status_message(
    window, sample_png
):
    """The "reads sensibly when abbreviated" bullet, asserted through the
    full `status_message` rather than the elided `currentMessage()`: this
    tests the composed string itself, not the window's current width, unlike
    `test_the_selection_readout_fits_the_message_area_for_the_dominant_asset_size`
    above."""
    window.load_path(sample_png)
    window._show_selection_readout(Selection.all_of(Size(99999, 88888)))
    assert window.status_message == f"Sel. 99999x88888, {99999 * 88888}px"


# ----------------------------------------------------------------------
# Tools: one registry, and the eyedropper's route back
# ----------------------------------------------------------------------


def test_every_registered_tool_can_actually_be_installed(window):
    """The unified registry, asserted rather than assumed. `select_tool`
    returns early on a name it does not know, so a panel row for a tool the
    window cannot build is a button that silently does nothing."""
    for name in TOOL_CLASSES:
        window.select_tool(name)
        assert window.canvas.tool is not None
        assert window.canvas.tool.name == name


def test_selecting_a_tool_twice_keeps_the_same_instance(window):
    """Options live on the instance, so a fresh one per selection would reset
    the brush size every time the user visited another tool."""
    window.select_tool("pencil")
    first = window.canvas.tool
    window.select_tool("fill")
    window.select_tool("pencil")
    assert window.canvas.tool is first


def test_a_picked_index_lands_in_the_palette_panel(window, sample_png):
    window.load_path(sample_png)
    window._picked_value(2)
    assert window.palette_panel.selected_index == 2


def test_a_picked_colour_lands_in_the_colours_panel(window, sample_png):
    window.load_path(sample_png)
    window._picked_value((10, 20, 30, 255))
    assert window.colours_panel.primary_color == (10, 20, 30, 255)


def test_the_tool_context_carries_every_callback(window, sample_png):
    """Without these a tool's previews and its picked colour go nowhere, and
    the default no-ops mean nothing raises to say so."""
    window.load_path(sample_png)
    context = window.canvas.tool_context()
    assert context.show_selection_preview == window._on_selection_preview
    assert context.show_floating_preview == window.canvas.set_floating_block
    assert context.show_offset_preview == window.canvas.set_offset_preview
    assert context.show_transform_frame == window._on_transform_frame
    assert context.show_pixels_in_hand == window.canvas.set_pixels_in_hand
    assert context.show_clone_source == window.canvas.set_clone_source
    assert context.pick_value == window._picked_value
    assert context.return_to_previous_tool == window._request_previous_tool
    assert context.show_hint == window._set_tool_hint


def test_the_tool_context_carries_the_views_current_scale(window, sample_png):
    """The crosshair hit-tests in screen space, so a context built with a
    stale or default scale would make the handle the wrong size at every zoom
    but one, and silently, since it still grabs *somewhere*."""
    window.load_path(sample_png)
    window.canvas.zoom_actual()
    assert window.canvas.tool_context().scale == window.canvas.scale
    window.canvas.zoom_in()
    assert window.canvas.tool_context().scale == window.canvas.scale


# ----------------------------------------------------------------------
# Clipboard
# ----------------------------------------------------------------------


def test_copy_needs_a_selection_and_paste_needs_something_held(window, sample_png):
    window.load_path(sample_png)
    assert window._actions["edit-copy"].isEnabled() is False
    assert window._actions["edit-paste"].isEnabled() is False

    window.select_all()
    assert window._actions["edit-copy"].isEnabled() is True
    assert window._actions["edit-cut"].isEnabled() is True
    assert window._actions["edit-paste"].isEnabled() is False

    window.copy()
    assert window._actions["edit-paste"].isEnabled() is True


def test_cut_stays_clickable_on_a_palette_with_no_transparent_index(
    window, sample_png
):
    """**Not greyed**: unlike the locked/hidden cases just below.

    A missing transparent index is a fact about the *palette*, invisible
    anywhere the Layers panel shows, so a disabled action here would be a
    dead end: nothing to click, nothing to explain why. Cut stays live and
    `cut()` refuses out loud instead, which is what the user actually hits
    when they try: the reported gap was that the old greyed-out version
    never gave a message at all, because a disabled QAction cannot be
    triggered to produce one.
    """
    window.load_path(sample_png)
    entries = np.array(
        [[9, 9, 9, 255], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    window.document.palette = Palette(entries=entries)
    window.select_all()
    before = window.document.layers[0].pixels.copy()

    assert window._actions["edit-copy"].isEnabled() is True
    cut = window._actions["edit-cut"]
    assert cut.isEnabled() is True
    assert "no transparent index" in cut.statusTip()

    assert window.cut() is False
    assert "no transparent index" in window.status_message
    assert np.array_equal(window.document.layers[0].pixels, before)


@pytest.mark.parametrize("field", ["locked", "visible"])
def test_cut_refuses_a_layer_the_tools_would_refuse_too(window, sample_png, field):
    """The menu and the tools have to agree about the same layer. Copy is
    unaffected in both cases: it reads rather than writes."""
    window.load_path(sample_png)
    window.select_all()
    setattr(window.document.active_layer, field, field == "locked")
    window._update_document_actions()
    before = window.document.layers[0].pixels.copy()

    assert window._actions["edit-cut"].isEnabled() is False
    assert window._actions["edit-copy"].isEnabled() is True
    assert window.cut() is False, "and a direct call refuses too, not just the menu"
    assert np.array_equal(window.document.layers[0].pixels, before)


@pytest.mark.parametrize("field", ["locked", "visible"])
def test_the_window_and_the_tools_word_a_refused_layer_the_same(
    window, sample_png, field
):
    window.load_path(sample_png)
    setattr(window.document.active_layer, field, field == "locked")

    ok, reason = window._active_layer_writable()
    assert (ok, reason) == window.canvas.tool_context().can_paint()
    assert reason.endswith("is locked." if field == "locked" else "is hidden.")


def test_a_press_on_a_locked_layer_says_why_in_the_status_bar(
    window, qapp, sample_png
):
    """Revert: drop `show_status=` from the window's tool context. The press
    is still refused, but silently, which reads as a broken tool."""
    window.load_path(sample_png)
    layer = window.document.active_layer
    layer.locked = True
    before = layer.pixels.copy()
    window.select_tool("pencil")

    _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 1), (6, 4))

    assert window.status_message == f"{layer.name} is locked."
    assert np.array_equal(layer.pixels, before)
    assert not window.document.history.can_undo


def test_paste_onto_a_locked_layer_names_the_layer_and_why(window, sample_png):
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.deselect()
    layer = window.document.active_layer
    layer.locked = True
    before = layer.pixels.copy()

    assert window.paste() is False

    assert window.status_message == f"{layer.name} is locked."
    assert window.canvas.tool_is_live is False
    assert np.array_equal(layer.pixels, before)


def test_cut_empties_the_selection_and_records_one_step(window, sample_png):
    window.load_path(sample_png)
    window.select_all()
    before = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())

    assert window.cut() is True

    empty = window.document.palette.transparent_index
    assert (window.document.layers[0].pixels == empty).all()
    assert window.document.selection is None, "cut deselects: there is nothing there"
    assert len(window.document.history.undo_items()) == steps + 1

    window.undo()
    assert np.array_equal(window.document.layers[0].pixels, before)


def test_erase_selection_is_bound_to_delete_and_needs_a_selection(window, sample_png):
    window.load_path(sample_png)
    action = window._actions["edit-erase-selection"]
    assert action.shortcut() == QKeySequence("Delete")
    assert action.isEnabled() is False

    window.select_all()
    assert action.isEnabled() is True


def test_erase_selection_erases_keeps_the_selection_and_records_one_step(
    window, sample_png
):
    """Unlike Cut, the selection survives: Paint.NET's Erase Selection leaves
    it for the fill that usually comes next."""
    window.load_path(sample_png)
    window.select_all()
    selection = window.document.selection
    before = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())

    assert window.erase_selection() is True

    empty = window.document.palette.transparent_index
    assert (window.document.layers[0].pixels == empty).all()
    assert window.document.selection == selection
    assert len(window.document.history.undo_items()) == steps + 1
    assert window.document.history.undo_description == "Erase Selection"

    window.undo()
    assert np.array_equal(window.document.layers[0].pixels, before)


@pytest.mark.parametrize("field", ["locked", "visible"])
def test_erase_selection_refuses_a_layer_the_tools_would_refuse_too(
    window, sample_png, field
):
    window.load_path(sample_png)
    window.select_all()
    setattr(window.document.active_layer, field, field == "locked")
    window._update_document_actions()
    before = window.document.layers[0].pixels.copy()

    assert window._actions["edit-erase-selection"].isEnabled() is False
    assert window.erase_selection() is False
    assert np.array_equal(window.document.layers[0].pixels, before)


def test_erase_selection_stays_clickable_and_refuses_with_no_transparent_index(
    window, sample_png
):
    from daubed.tools.eraser import NO_EMPTY_TO_ERASE_TO

    window.load_path(sample_png)
    entries = np.array(
        [[9, 9, 9, 255], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    window.document.palette = Palette(entries=entries)
    window.select_all()
    before = window.document.layers[0].pixels.copy()

    action = window._actions["edit-erase-selection"]
    assert action.isEnabled() is True
    assert action.statusTip() == NO_EMPTY_TO_ERASE_TO

    assert window.erase_selection() is False
    assert window.status_message == NO_EMPTY_TO_ERASE_TO
    assert np.array_equal(window.document.layers[0].pixels, before)


def test_erase_selection_lands_a_floating_piece_then_erases_it_where_it_sits(
    window, sample_png
):
    """Commit then erase, as `deselect()` commits first: dropping the piece
    would lose it with no history item to bring it back."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    assert window.canvas.tool_is_live is True
    steps = len(window.document.history.undo_items())

    assert window.erase_selection() is True

    assert window.canvas.tool_is_live is False
    empty = window.document.palette.transparent_index
    assert (window.document.layers[0].pixels == empty).all()
    assert window.document.selection is not None
    assert len(window.document.history.undo_items()) == steps + 2
    assert window.document.history.undo_description == "Erase Selection"


def test_delete_drops_a_fresh_paste_made_with_nothing_selected(window, sample_png):
    """No selection to erase, so Delete does what Escape does: the piece goes,
    the layer is as it was, and no history item is added."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.deselect()
    before = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())
    action = window._actions["edit-erase-selection"]
    assert action.isEnabled() is False

    window.paste()
    assert window.document.selection is None
    assert window.canvas.tool_is_live is True
    assert action.isEnabled() is True

    assert window.erase_selection() is True

    assert window.canvas.tool_is_live is False
    assert np.array_equal(window.document.layers[0].pixels, before)
    assert len(window.document.history.undo_items()) == steps
    assert action.isEnabled() is False


def test_delete_leaves_a_whole_image_lift_floating(window, sample_png):
    """A lift with nothing selected also floats with no selection, but it cut
    its pixels out, and a cancel would put them back rather than delete them."""
    window.load_path(sample_png)
    window.select_tool("move")
    tool = window._tools["move"]
    assert tool._lift(window.canvas.tool_context()) is True
    assert window.document.selection is None
    window._update_clipboard_actions()

    assert window._actions["edit-erase-selection"].isEnabled() is False
    assert window.erase_selection() is False
    assert window.canvas.tool_is_live is True


def _shown_and_active(window):
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)


def test_a_real_delete_key_with_the_canvas_focused_erases_the_selection(
    window, sample_png
):
    window.load_path(sample_png)
    window.select_all()
    steps = len(window.document.history.undo_items())
    _shown_and_active(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_Delete)

    empty = window.document.palette.transparent_index
    assert (window.document.layers[0].pixels == empty).all()
    assert len(window.document.history.undo_items()) == steps + 1
    assert window.document.history.undo_description == "Erase Selection"


def test_delete_in_an_options_strip_spin_box_edits_the_field_not_the_image(
    window, sample_png
):
    """The spin box claims Delete through `ShortcutOverride`, so the key
    removes a digit and the selection's pixels stay where they are."""
    window.load_path(sample_png)
    window.select_all()
    window.select_tool("brush")
    field = window.options_strip.fields["size"]
    field.setValue(12)
    before = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())
    _shown_and_active(window)
    QApplication.processEvents()
    field.setFocus(Qt.OtherFocusReason)
    QApplication.processEvents()
    assert QApplication.focusWidget() is field
    field.lineEdit().setCursorPosition(0)

    QTest.keyClick(field, Qt.Key_Delete)

    assert field.value() == 2
    assert np.array_equal(window.document.layers[0].pixels, before)
    assert len(window.document.history.undo_items()) == steps


@pytest.mark.parametrize("key", [Qt.Key_Return, Qt.Key_Enter])
@pytest.mark.parametrize("tool, option", [("brush", "size"), ("wand", "tolerance")])
def test_enter_in_an_options_strip_spin_box_applies_only_the_option(
    window, sample_png, key, tool, option
):
    window.load_path(sample_png)
    window.select_all()
    window.select_tool(tool)
    field = window.options_strip.fields[option]
    spin = getattr(field, "spin", field)
    selection = window.document.selection
    steps = len(window.document.history.undo_items())
    _shown_and_active(window)
    QApplication.processEvents()
    spin.setFocus(Qt.OtherFocusReason)
    spin.lineEdit().selectAll()
    QTest.keyClicks(spin, "12")

    QTest.keyClick(spin, key)

    assert spin.value() == 12
    assert window._tools[tool].option(option) == 12
    assert window.document.selection == selection
    assert len(window.document.history.undo_items()) == steps

    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_Return)
    assert window.document.selection is None
    assert window.document.history.undo_description == "Deselect"


def test_enter_in_an_options_strip_spin_box_does_not_commit_a_pending_shape(
    window, qapp, sample_png
):
    window.load_path(sample_png)
    window.select_all()
    _pending_shape(window, qapp, style="outline")
    assert window.canvas.tool_is_live
    steps = len(window.document.history.undo_items())
    field = window.options_strip.fields["width"]
    _shown_and_active(window)
    QApplication.processEvents()
    field.setFocus(Qt.OtherFocusReason)
    field.lineEdit().selectAll()
    QTest.keyClicks(field, "12")

    QTest.keyClick(field, Qt.Key_Return)

    assert field.value() == 12
    assert window.canvas.tool_is_live
    assert window.document.selection is not None
    assert len(window.document.history.undo_items()) == steps


def test_a_copy_and_paste_inside_one_indexed_image_keeps_its_indices(
    window, sample_png
):
    """The end-to-end version of the clipboard module's central guarantee,
    through the real menu slots rather than the core functions."""
    window.load_path(sample_png)
    window.select_all()
    original = window.document.layers[0].pixels.copy()

    window.copy()
    window.paste()
    window.canvas.commit_tool()

    assert np.array_equal(window.document.layers[0].pixels, original)


def test_paste_hands_the_piece_to_the_move_tool_live(window, sample_png):
    """Which is the whole answer to "where does a paste land": nowhere yet."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.deselect()

    assert window.paste() is True

    assert window.canvas.tool is window._tools["move"]
    assert window.canvas.tool_is_live is True
    assert window.canvas.floating_block is not None


def test_pasting_while_a_piece_floats_lands_the_first_one(window, sample_png):
    """Two floating pieces would be a second concept, and dropping the first
    silently is the data loss the focus-loss path exists to prevent."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    steps = len(window.document.history.undo_items())

    window.paste()

    assert len(window.document.history.undo_items()) == steps + 1
    assert window.canvas.tool_is_live is True, "the second one is floating now"


def test_deselecting_a_floating_piece_lands_it_first(window, sample_png):
    """**Two undo steps, deliberately.** The move is one thing that happened
    and the deselect is another, so the first Ctrl+Z putting the moved
    selection back before the second takes the move is the honest reading.
    That is a different shape from the defect the move itself avoids, where
    one drag would have produced a second item that does nothing visible.
    """
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    assert window.canvas.tool_is_live is True
    steps = len(window.document.history.undo_items())

    window.deselect()

    assert window.canvas.tool_is_live is False, "the piece landed rather than vanishing"
    assert len(window.document.history.undo_items()) == steps + 2
    assert window.document.selection is None


@pytest.mark.parametrize("tool_name", ["move", "bounds"])
def test_choosing_a_move_tool_raises_its_frame_over_the_selection(
    window, sample_png, tool_name
):
    """**The user's report, at the level that fixes it.** The tool having an
    `adopt_selection` is only half the answer: the window is what calls it,
    and before this it called only the bounds tool's."""
    window.load_path(sample_png)
    window.select_all()
    pixels = window.document.layers[0].pixels.copy()
    steps = len(window.document.history.undo_items())

    window.select_tool(tool_name)

    assert window.canvas.transform_frame is not None
    assert window.canvas.floating_block is None, "nothing was lifted"
    # Against a baseline rather than against zero: `select_all` above records a
    # selection step of its own, which is not what this is measuring.
    assert len(window.document.history.undo_items()) == steps
    assert np.array_equal(window.document.layers[0].pixels, pixels), (
        "picking a tool is not an edit"
    )


def test_switching_between_the_two_move_tools_leaves_exactly_one_frame_up(
    window, sample_png
):
    """**The ordering hazard in the window's own sync.** Standing a tool down
    pushes `show_transform_frame(None)` at the shared canvas, so a single pass
    over the lazily-filled tool dict can clear the frame the active tool just
    raised, for some orders of first use and not others. Driven in both
    directions for that reason.
    """
    window.load_path(sample_png)
    window.select_all()

    for name in ("bounds", "move", "bounds", "move"):
        window.select_tool(name)
        assert window.canvas.transform_frame is not None, (
            f"the frame went missing after switching to {name}"
        )

    window.select_tool("pencil")
    assert window.canvas.transform_frame is None, "and a third tool clears it"


def _drag_on_canvas(window, qapp, button, start, end):
    """Drive a real drag through the canvas, in image coordinates.

    Through `QMouseEvent` rather than by calling the tool, because the layer
    this is checking is the one the tool tests cannot see: `mousePressEvent`
    gates the secondary button on `wants_secondary_drag` before any tool hears
    about it, and `_stroke_modifiers` is what turns the button back into
    `MOD_SECONDARY` on the moves that follow.
    """
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    def at(point):
        return QPointF(canvas.mapFromScene(QPointF(*point)))

    canvas.mousePressEvent(
        QMouseEvent(
            QEvent.MouseButtonPress, at(start), button, button, Qt.NoModifier
        )
    )
    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, at(end), Qt.NoButton, button, Qt.NoModifier)
    )
    canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.MouseButtonRelease, at(end), button, Qt.NoButton, Qt.NoModifier
        )
    )


def test_a_tool_driven_selection_regreys_operation_menu_items(
    window, sample_png, qapp
):
    """**The user's report: an addon operation's menu item stayed enabled
    after a selection, and did nothing when chosen.** Not addon-specific: any
    operation whose `availability` reads `document.selection`
    (such as a palette adjustment's `palette_space.refuse_indexed_selection`)
    was affected, because `_after_stroke` never called
    `_update_operation_actions`. Only `select_all`/`deselect`, via
    `_after_selection_change`, did. `run_operation` still refused to apply on
    the stale-enabled action, so the defect was invisible corruption-wise and
    visible only as "the menu item looks live but does nothing".

    Driven through a real rect-select drag rather than `select_all()`, since
    that is the path that was missing the update.
    """
    window.load_path(sample_png)
    window.select_tool("select")
    action = window._operation_actions["invert"]
    assert action.isEnabled() is True, "nothing selected yet, on an indexed doc"

    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 0), (5, 5))

    assert window.document.selection is not None, "the drag should have selected"
    assert action.isEnabled() is False, (
        "Invert refuses a selection on an indexed document, and the menu "
        "item must reflect that the moment the selection is made, not only "
        "after Select All/Deselect"
    )


@pytest.mark.parametrize("name", ["dents", "frosted_glass", "vanishing_point"])
def test_a_tool_driven_indexed_selection_leaves_distortion_available(
    window, sample_png, qapp, name
):
    assert window.load_path(sample_png)
    window.select_tool("select")
    action = window._actions[f"effects-{name}"]
    assert action.isEnabled()

    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 0), (5, 5))

    assert window.document.selection is not None
    assert action.isEnabled()


@pytest.mark.parametrize(
    "name",
    [
        "colorize",
        "tint",
        "sepia",
        "black_and_white",
        "black_and_white_mix",
        "color_balance",
        "channel_mixer",
        "match_colours",
        "shift_to_target",
        "exposure",
        "shadows_highlights",
        "vibrance",
        "white_balance",
        "gradient_map",
        "metallize",
        "posterize",
        "auto_level",
        "auto_level_midtones",
        "auto_contrast",
        # The two alpha adjustments refuse for the same shape of reason
        # through `alpha_space.refuse_indexed_selection_for_alpha`, so each
        # can regress this independently too.
        "set_alpha_max",
        "alpha_threshold",
        # Refuses only when the palette has no transparent entry, so its leg
        # loads an opaque-palette document instead of `sample_png`.
        "colour_key",
    ],
)
def test_a_tool_driven_selection_regreys_the_recolouring_menu_items(
    window, sample_png, tmp_path, qapp, name
):
    """Each new adjustment can regress the canvas-drag regrey independently, since each
    reads `document.selection` through its own availability check and each
    has its own menu action. Driven through a real rect-select drag rather
    than `select_all()`, because that is the path that was missing the
    update: dropping `_update_operation_actions()` from `_after_stroke`
    leaves every one of these looking live while refusing to apply.
    """
    path = sample_png
    if name == "colour_key":
        opaque = _indexed_document()
        entries = opaque.palette.entries.copy()
        entries[:, 3] = 255
        path = tmp_path / "opaque_palette.png"
        png_doc.save(
            Document(
                size=opaque.size,
                kind=PixelKind.INDEX8,
                layers=opaque.layers,
                palette=Palette(entries=entries, trns_length=None),
            ),
            path,
        )
    assert window.load_path(path)
    window.select_tool("select")
    action = window._operation_actions[name]
    assert action.isEnabled() is True, "nothing selected yet, on an indexed doc"

    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 0), (5, 5))

    assert window.document.selection is not None, "the drag should have selected"
    assert action.isEnabled() is False, (
        f"{name} refuses a selection on an indexed document, and the menu "
        "item must reflect that the moment the selection is made"
    )


@pytest.mark.parametrize("name", ["grid", "checkerboard", "stripes", "maze"])
def test_a_tool_driven_selection_keeps_patterns_enabled(window, sample_png, qapp, name):
    window.load_path(sample_png)
    window.select_tool("select")
    action = window._operation_actions[name]
    assert action.isEnabled()

    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 0), (5, 5))

    assert window.document.selection is not None
    assert action.isEnabled()


def test_a_tool_driven_selection_enables_crop_to_selection(window, sample_png, qapp):
    """Hanging Crop's enablement off `_update_document_actions` alone would
    reproduce the stale-menu bug on a different menu, since a rect-select drag
    commits its selection through `_after_stroke`, not through
    `select_all`/`deselect`. Driven through a real drag for the same reason
    the operations-menu regression test above is: that is the path
    `_update_document_actions`'s own sweep never reaches.
    """
    window.load_path(sample_png)
    window.select_tool("select")
    action = window._actions["image-crop"]
    assert action.isEnabled() is False, "nothing selected yet"

    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 0), (5, 5))

    assert window.document.selection is not None, "the drag should have selected"
    assert action.isEnabled() is True, (
        "Crop to Selection needs document.selection is not None, and the menu "
        "item must reflect that the moment the selection is made, not only "
        "after Select All/Deselect"
    )


def test_a_crop_through_the_window_refits_the_scene_rect_without_rezooming(
    window, sample_png, qapp
):
    """`_after_history_change` calls `canvas.sync_document_size()` on every
    history change, geometry or not, which is the whole reason it lives
    there rather than on a geometry-only hook: undo has to reach it too.
    Driven through the real window and a real crop, not a hand-built
    document swapped in behind the canvas's back, so this actually exercises
    `canvas.set_document`'s compositor rather than a canvas that never had
    one.
    """
    # Shown, and settled with `processEvents` before anything is measured:
    # an unshown window's viewport size can still be drifting between calls,
    # which would make the scene rect's overscroll margin move for a reason
    # that has nothing to do with `sync_document_size`.
    window.show()
    qapp.processEvents()
    window.load_path(sample_png)
    window.canvas.zoom_actual()
    qapp.processEvents()
    scale_before = window.canvas.scale
    scene_before = window.canvas.scene().sceneRect()

    window.document.selection = Selection.from_rect(Rect(0, 0, 4, 3))
    window.crop_to_selection()

    assert window.document.size == Size(4, 3)
    assert window.canvas.scale == scale_before, "the zoom level itself must not move"
    scene_after_crop = window.canvas.scene().sceneRect()
    assert scene_after_crop != scene_before
    assert scene_after_crop.width() < scene_before.width()

    window.undo()

    assert window.document.size == Size(8, 6)
    assert window.canvas.scale == scale_before, "undo must not rezoom either"
    assert window.canvas.scene().sceneRect() == scene_before


@pytest.mark.parametrize(
    "tool_name, washed",
    [("move", False), ("bounds", True)],
    ids=["move-drops-the-wash", "bounds-keeps-it"],
)
def test_the_wash_goes_when_the_move_tool_takes_the_selection(
    window, sample_png, tool_name, washed
):
    """**The user's report: the tint should go on the tool switch, not on the
    first click.** It already went on the click, because a floating piece
    answers "which side of this line is selected" by itself, and once the
    frame is up over pixels about to move, so does the frame.

    **Bounds is parametrised in deliberately.** It raises a band and a quad and
    no floating block, exactly as pre-lift Move does, so the two are
    indistinguishable to the canvas and the difference is a fact the tool
    pushes. Bounds keeps its wash because it carries no pixels: inside a
    bounding-box frame, the wash is still the only thing saying which cells a
    lasso actually selected.

    Asserted through the window rather than on the tool, because the chain that
    has broken twice is `_sync_transform_frames` -> `adopt_selection` -> `_show`
    -> callback -> setter, and every link of it is invisible from the tool.
    """
    window.load_path(sample_png)
    window.select_all()

    window.select_tool(tool_name)

    assert window.canvas.transform_frame is not None, "the frame is up either way"
    assert window.canvas.floating_block is None, "and nothing is lifted either way"
    assert window.canvas.pixels_in_hand is not washed
    assert window.canvas._item._preview_marks_pixels_in_hand is not washed


def test_the_wash_comes_back_when_the_move_tool_hands_the_selection_back(
    window, sample_png
):
    window.load_path(sample_png)
    window.select_all()
    window.select_tool("move")
    assert window.canvas.pixels_in_hand is True

    window.select_tool("pencil")

    assert window.canvas.pixels_in_hand is False


def test_choosing_a_tool_hands_the_canvas_its_dock_icon(qapp, register_addon_tool):
    """The badge on the pointer is the dock button's icon, looked up from the
    dock's own rows, and an addon tool, which has no icon, hands over None."""
    register_addon_tool()
    window = MainWindow()
    try:
        window.select_tool("brush")
        assert window.canvas._tool_icon == "tool-brush"
        window.select_tool("select")
        assert window.canvas._tool_icon == "tool-select"
        window.select_tool("demo_addon")
        assert window.canvas._tool_icon is None
        window.select_tool("move")
        assert window.canvas._tool_icon == "tool-move"
    finally:
        window.close()
        window.deleteLater()


def _cursor_pixels(cursor) -> bytes:
    image = cursor.pixmap().toImage()
    return bytes(image.bits().asstring(image.byteCount()))


def _hover_the_canvas_middle(window, sample_png):
    """Open `sample_png` zoomed in and return a hover at the image's middle."""
    from PyQt5.QtCore import QPointF

    window.load_path(sample_png)
    canvas = window.canvas
    canvas.zoom_actual()
    for _ in range(8):
        canvas.zoom_in()
    size = window.document.size
    pos = QPointF(canvas.mapFromScene(QPointF(size.w / 2 + 0.5, size.h / 2 + 0.5)))

    def hover():
        canvas.mouseMoveEvent(
            QMouseEvent(QEvent.MouseMove, pos, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
        )

    return hover


def test_each_tool_shows_its_own_badge_over_the_canvas_and_the_arrow_over_docks(
    window, sample_png
):
    """Hovered through `mouseMoveEvent`, per dock row: the pointer is that
    row's own icon cursor, and the docks beside the canvas keep the arrow."""
    from daubed.ui.tool_cursor import tool_cursor
    from daubed.ui.tools_panel import rows

    hover = _hover_the_canvas_middle(window, sample_png)
    canvas = window.canvas
    seen = {}
    for name, icon, _label, _tip in rows():
        window.select_tool(name)
        hover()
        shape = canvas.viewport().cursor().shape()
        wanted = tool_cursor(icon, canvas.devicePixelRatioF())
        seen[name] = shape if shape != Qt.BitmapCursor else (
            _cursor_pixels(canvas.viewport().cursor()) == _cursor_pixels(wanted)
        )
        for dock in (window.layers_panel, window.options_strip):
            assert dock.cursor().shape() == Qt.ArrowCursor, (name, dock)

    # The Clone Stamp has no source yet, so it says so instead.
    assert seen.pop("clone") == Qt.ForbiddenCursor
    # The Pan tool's open hand is a handle-like answer, so it wins the badge.
    assert seen.pop("pan") == Qt.OpenHandCursor
    assert seen == {name: True for name in seen}


def test_the_canvas_scroll_bars_keep_the_arrow_under_a_badge(window, sample_png):
    hover = _hover_the_canvas_middle(window, sample_png)
    window.select_tool("pencil")
    hover()
    canvas = window.canvas
    assert canvas.viewport().cursor().shape() == Qt.BitmapCursor
    for bar in (canvas.horizontalScrollBar(), canvas.verticalScrollBar()):
        assert bar.cursor().shape() == Qt.ArrowCursor


def test_the_pre_lift_handles_show_their_cursors_on_hover(window, sample_png, qapp):
    """**The hover path is a third layer, and it is guarded separately.** The
    tool answering `cursor_at` is not enough on its own: the canvas decides
    when to ask, and eight live handles under a plain arrow would say they
    were not grabbable at the one moment the frame exists to say they are.

    Driven through `mouseMoveEvent` rather than by calling `cursor_at`, because
    calling the tool is exactly the layer that cannot see a guard in the canvas.
    """
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    window.load_path(sample_png)
    window.select_all()
    window.select_tool("move")
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    size = window.document.size

    corner = QPointF(canvas.mapFromScene(QPointF(size.w, size.h)))
    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, corner, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    )

    assert not window.canvas.floating_block, "still nothing lifted"
    assert canvas.viewport().cursor().shape() == Qt.SizeFDiagCursor, (
        "the bottom-right handle must say it resizes before it is grabbed"
    )


def test_a_pending_lines_handle_replaces_the_badge_and_the_badge_returns_off_it(
    window, sample_png, qapp
):
    """At 16x a handle's reach is well under a pixel, so the far corner is
    off every handle and should show the Line's own badge again."""
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    from daubed.ui.canvas_widget import ZOOM_STEPS
    from daubed.ui.tool_cursor import tool_cursor

    window.load_path(sample_png)
    window.select_tool("line")
    _draw_line(window, (1, 1), (6, 1), commit=False)
    canvas = window.canvas
    assert canvas.tool_is_live
    canvas.set_zoom_index(ZOOM_STEPS.index(16.0))
    canvas.center_on_image()
    qapp.processEvents()

    def hover(x, y):
        at = QPointF(canvas.mapFromScene(QPointF(x, y)))
        canvas.mouseMoveEvent(
            QMouseEvent(QEvent.MouseMove, at, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
        )

    badge = tool_cursor("tool-line", canvas.devicePixelRatioF()).pixmap().toImage()
    hover(3.5, 5.5)
    assert canvas.viewport().cursor().shape() == Qt.BitmapCursor
    hover(6.5, 1.5)  # the far end's handle
    assert canvas.viewport().cursor().shape() == Qt.SizeAllCursor
    hover(3.5, 5.5)
    assert canvas.viewport().cursor().shape() == Qt.BitmapCursor
    assert canvas.viewport().cursor().pixmap().toImage() == badge


@pytest.mark.parametrize(
    "button, expected",
    [(Qt.LeftButton, "resize"), (Qt.RightButton, "rotate")],
    ids=["left-drags-a-handle", "right-drags-a-rotation"],
)
def test_the_move_frame_is_usable_without_a_preparatory_click(
    window, sample_png, qapp, button, expected
):
    """**The user's report, driven the way the user drives it.** Both gestures
    have to work on the *first* press after choosing the tool: the frame is
    drawn from that moment, and a handle that needs a click elsewhere before it
    responds is worse than one that was never drawn.

    The right button is the half that was broken: it used to refuse to lift, so
    it did nothing at all until a left press had floated something.
    """
    window.load_path(sample_png)
    window.select_all()
    window.select_tool("move")
    assert window.canvas.transform_frame is not None
    tool = window._tools["move"]
    size = window.document.size

    if button == Qt.LeftButton:
        # The bottom-right corner handle, dragged outward.
        _drag_on_canvas(
            window, qapp, button, (size.w, size.h), (size.w + 3, size.h + 3)
        )
    else:
        # Anywhere on the frame: the right button rotates from all of it.
        _drag_on_canvas(
            window, qapp, button, (size.w / 2, size.h / 2), (size.w, 0)
        )

    assert tool.is_live is True, "the first press lifted"
    if expected == "resize":
        assert tool._piece.size.w > size.w
    else:
        assert tool._gesture.transform.angle != 0.0


# ----------------------------------------------------------------------
# The secondary button, end to end
# ----------------------------------------------------------------------


def _pencil_drag(window, qapp, sample_png, button):
    """A pencil drag across the image, with the two entries set apart.

    Set apart deliberately: this fixture's palette has index 0 transparent, so
    a seeded second entry and an unset first one are both 0, and a right-drag
    that painted the *primary* would pass.
    """
    window.load_path(sample_png)
    window.select_tool("pencil")
    window.palette_panel.strip.set_selected(1)
    window.palette_panel.strip.set_secondary(2)
    _drag_on_canvas(window, qapp, button, (1, 1), (6, 4))
    return window.document.layers[0].pixels


def test_a_right_drag_paints_the_second_palette_entry(window, qapp, sample_png):
    """The whole feature, through the layer the tool tests cannot see: the
    canvas gates the right button on `wants_secondary_drag` before the pencil
    hears anything, and `_stroke_modifiers` is what carries the button through
    the moves that follow."""
    from daubed.tools.stroke import line_points

    pixels = _pencil_drag(window, qapp, sample_png, Qt.RightButton)
    for x, y in line_points(1, 1, 6, 4):
        assert pixels[y, x] == 2, f"({x}, {y}) did not take the second entry"


def test_a_left_drag_still_paints_the_first_palette_entry(window, qapp, sample_png):
    from daubed.tools.stroke import line_points

    pixels = _pencil_drag(window, qapp, sample_png, Qt.LeftButton)
    for x, y in line_points(1, 1, 6, 4):
        assert pixels[y, x] == 1, f"({x}, {y}) did not take the first entry"


def test_under_no_overpainting_a_drag_on_a_tile_copy_edits_nothing_and_reads_the_pixel_shown(
    window, qapp, sample_png
):
    """With No Overpainting a copy is a picture of the image, not more of it:
    a pencil drag there paints nothing and records nothing, and the cursor
    readout names the image pixel drawn under the pointer, greyed as a copy."""
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    window.load_path(sample_png)
    window.select_tool("pencil")
    window.palette_panel.strip.set_selected(1)
    window._actions["view-tile-both"].trigger()
    window._actions["view-tile-no-overpaint"].trigger()
    assert window.canvas.ring_axes == (True, True), "the premise: copies show"
    document = window.document
    w = document.size.w
    before = document.layers[0].pixels.copy()
    items = len(document.history.undo_items())
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    inside = QPointF(canvas.mapFromScene(QPointF(2.5, 1.5)))
    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, inside, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    )
    assert window._position_label.text() and window._colour_label.text()

    _drag_on_canvas(window, qapp, Qt.LeftButton, (1 - w, 1), (6 - w, 4))

    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert len(document.history.undo_items()) == items
    assert window._position_label.text() == window._format_position(6, 4)
    assert not window._position_label.isEnabled()
    assert window._colour_label.text() != ""


def test_a_wide_dab_just_past_the_edge_under_no_overpainting_paints_its_in_bounds_part(
    window, qapp, sample_png
):
    """Pressing in the east copy with No Overpainting still reaches the tool,
    which paints the part of its dab that falls on the image, as one history
    item, and nothing wraps to the west edge."""
    window.load_path(sample_png)
    window.select_tool("brush")
    window.canvas.tool.set_option("size", 7)
    window.canvas.tool.set_option("hardness", 100)
    window.palette_panel.strip.set_selected(1)
    window._actions["view-tile-both"].trigger()
    window._actions["view-tile-no-overpaint"].trigger()
    document = window.document
    w, h = document.size.w, document.size.h
    document.layers[0].pixels[:] = 2
    items = len(document.history.undo_items())

    _drag_on_canvas(window, qapp, Qt.LeftButton, (w + 1, h // 2), (w + 1, h // 2))

    pixels = document.layers[0].pixels
    assert (pixels[h // 2, w - 2 :] == 1).all(), pixels.tolist()
    assert (pixels[:, : w - 3] == 2).all(), pixels.tolist()
    assert len(document.history.undo_items()) == items + 1


def test_the_right_button_picks_into_the_second_entry(window, qapp, sample_png):
    """The mirror of what it paints with, and the only way to fill the second
    slot from the image itself."""
    window.load_path(sample_png)
    window.select_tool("eyedropper")
    strip = window.palette_panel.strip
    strip.set_selected(1)
    strip.set_secondary(0)

    # (2, 0) holds index 2: the fixture's pixels are `arange(48) % 3`.
    _drag_on_canvas(window, qapp, Qt.RightButton, (2, 0), (2, 0))

    assert strip.secondary_index == 2
    assert strip.selected_index == 1, "the primary was not touched"


def _pick_after_choosing(window, qapp, sample_png, after_pick=None):
    """Brush, then the Picker (optionally set through its strip combo), then
    a real left-click pick of index 2 at (2, 0)."""
    window.load_path(sample_png)
    window.select_tool("brush")
    window.select_tool("eyedropper")
    picker = window.canvas.tool
    if after_pick is not None:
        combo = window.options_strip.fields["after_pick"]
        combo.setCurrentIndex(combo.findData(after_pick))
        assert picker.option("after_pick") == after_pick
    window.palette_panel.strip.set_selected(1)
    _drag_on_canvas(window, qapp, Qt.LeftButton, (2, 0), (2, 0))
    assert window.palette_panel.strip.selected_index == 2
    return picker


# Control: `_return_to_previous_tool` returning early stays on the Picker: red.
def test_the_picker_can_switch_back_to_the_previous_tool_after_a_pick(
    window, qapp, sample_png
):
    """After the release has finished, not inside it, and in the panel and
    menu as well as on the canvas."""
    picker = _pick_after_choosing(window, qapp, sample_png, "previous")
    assert window.canvas.tool is picker, "deferred past the release handler"
    qapp.processEvents()
    assert window.canvas.tool.name == "brush"
    assert window.tools_panel.buttons["brush"].isChecked()
    assert window._tool_actions["brush"].isChecked()
    assert window.options_strip.fields.get("after_pick") is None


def test_the_picker_stays_after_a_pick_by_default(window, qapp, sample_png):
    picker = _pick_after_choosing(window, qapp, sample_png)
    assert picker.option("after_pick") == "stay"
    qapp.processEvents()
    assert window.canvas.tool is picker


# Control: drop `_return_to_previous_tool`'s requester check and the stale
# request lands on the Fill: red.
def test_a_switch_back_overtaken_by_a_tool_choice_is_dropped(window, qapp, sample_png):
    """A request the user overtook by choosing tools themselves is dropped,
    even when the tool before theirs is not the Picker."""
    _pick_after_choosing(window, qapp, sample_png, "previous")
    window.select_tool("fill")
    window.select_tool("pencil")
    qapp.processEvents()
    assert window.canvas.tool.name == "pencil"


# Control: drop `_return_to_previous_tool`'s `isEnabled` check and the
# switch lands on an Eraser that cannot erase here: red.
def test_the_picker_does_not_switch_back_to_a_tool_this_image_greys(window, qapp):
    opaque_entries = np.array([[0, 0, 0, 255], [255, 0, 0, 255]], dtype=np.uint8)
    pixels = np.zeros((4, 4), np.uint8)
    pixels[0, 2] = 1
    refusing = Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=Palette(entries=opaque_entries, trns_length=2),
    )
    window.select_tool("eraser")
    window.select_tool("eyedropper")
    picker = window.canvas.tool
    picker.set_option("after_pick", "previous")
    window._adopt_document(refusing, None)
    assert window._tool_actions["eraser"].isEnabled() is False
    _drag_on_canvas(window, qapp, Qt.LeftButton, (2, 0), (2, 0))
    assert window.palette_panel.strip.selected_index == 1
    qapp.processEvents()
    assert window.canvas.tool is picker


def test_the_picker_opened_on_has_nothing_to_switch_back_to(qapp, settings, sample_png):
    settings.startup_tool = "eyedropper"
    settings.tool_defaults = {"eyedropper": {"after_pick": "previous"}}
    window = MainWindow(settings=settings)
    try:
        window.load_path(sample_png)
        picker = window.canvas.tool
        assert picker.name == "eyedropper"
        assert picker.option("after_pick") == "previous"
        _drag_on_canvas(window, qapp, Qt.LeftButton, (2, 0), (2, 0))
        qapp.processEvents()
        assert window.canvas.tool is picker
    finally:
        window.close()
        window.deleteLater()


def test_after_picking_persists_only_as_a_change_from_the_default(qapp, settings):
    first = MainWindow(settings=settings)
    try:
        first.set_tool_option_default("eyedropper", "after_pick", "previous")
        assert settings.tool_defaults == {"eyedropper": {"after_pick": "previous"}}
        first.close()
    finally:
        first.deleteLater()

    second = MainWindow(settings=settings)
    try:
        second.select_tool("eyedropper")
        assert second.canvas.tool.option("after_pick") == "previous"
        assert second.options_strip.fields["after_pick"].currentData() == "previous"
        second.set_tool_option_default("eyedropper", "after_pick", "stay")
        assert settings.tool_defaults == {}
    finally:
        second.close()
        second.deleteLater()


def test_an_untouched_document_right_drags_to_its_transparent_entry(
    window, qapp, transparent_two_png
):
    """**The reason the indexed half is worth having**, and the one path the
    panel tests cannot reach: open an image and right-drag, with nothing
    chosen. The default has to survive the whole chain (the panel seeds it,
    the window's tool context carries it, the canvas routes the button), and
    every other test here sets the entry by hand first.
    """
    from daubed.tools.stroke import line_points

    window.load_path(transparent_two_png)
    window.select_tool("pencil")
    assert window.palette_panel.secondary_index == 2, "the seed did not land"

    _drag_on_canvas(window, qapp, Qt.RightButton, (1, 1), (6, 4))

    pixels = window.document.layers[0].pixels
    for x, y in line_points(1, 1, 6, 4):
        assert pixels[y, x] == 2, f"({x}, {y}) is not the transparent entry"


def test_the_swap_command_exchanges_the_two_palette_entries(window, sample_png):
    window.load_path(sample_png)
    strip = window.palette_panel.strip
    strip.set_selected(1)
    strip.set_secondary(2)

    window._actions["palette-swap"].trigger()

    assert strip.selected_index == 2
    assert strip.secondary_index == 1


def test_swapping_two_equal_palette_entries_leaves_the_pair_intact(
    window, sample_png
):
    """The case the setters' early-returns make worth pinning: `set_selected`
    refuses a re-selection, so a swap of a pair that is already equal has one
    half decline. The pair must come out of it unchanged rather than half
    written."""
    window.load_path(sample_png)
    strip = window.palette_panel.strip
    strip.set_selected(2)
    strip.set_secondary(2)

    window._actions["palette-swap"].trigger()

    assert strip.selected_index == 2
    assert strip.secondary_index == 2


def test_the_swap_command_exchanges_the_two_colours_on_a_truecolour_document(
    window, sample_png
):
    """Both kinds, because the pair lives in a different widget on each and
    the Colours panel's own Swap button is disabled on the indexed one, so
    the command is the only thing that reaches both."""
    window.load_path(sample_png)
    window.convert_to_truecolour()
    panel = window.colours_panel
    panel.set_primary((10, 20, 30, 255))
    panel.set_secondary((200, 100, 50, 255))

    window._actions["palette-swap"].trigger()

    assert panel.primary_color == (200, 100, 50, 255)
    assert panel.secondary_color == (10, 20, 30, 255)


def test_the_palette_panel_has_a_visible_swap_control(window, qapp, sample_png):
    """**The command needs a button, not only a key.** The Colours panel's own
    Swap button is the pair's only other visible control, and on an indexed
    document it is both disabled *and* on the dock page that is not showing,
    so without this the swap exists only as an unlabelled key on exactly the
    document kind the command was added for.

    Driven through the button rather than the action, because what is being
    checked is the wiring: a button connected to nothing looks identical in a
    screenshot.

    **And shown, not merely constructed.** `click()` fires on a widget that
    was built and then never added to a layout just as happily as on one the
    user can see, so a test that only clicks it passes with no button in the
    dock at all, measured by dropping the layout row and watching this stay
    green until `isVisible` was added.
    """
    window.load_path(sample_png)
    window.show()
    qapp.processEvents()
    strip = window.palette_panel.strip
    strip.set_selected(1)
    strip.set_secondary(2)

    button = window.palette_panel.swap_button
    assert button.isVisible(), "the button is not in the dock"
    assert button.width() > 0 and button.height() > 0
    assert button.isEnabled()
    button.click()

    assert strip.selected_index == 2
    assert strip.secondary_index == 1
    window.hide()


def test_the_swap_button_follows_the_commands_enabled_state(window):
    """One enabled state, not two. The button takes the command as its default
    action rather than a `clicked` connection, so the panel never gets to
    decide separately whether a swap is possible."""
    button = window.palette_panel.swap_button
    action = window._actions["palette-swap"]
    assert button.defaultAction() is action
    assert not action.isEnabled() and not button.isEnabled()

    action.setEnabled(True)
    assert button.isEnabled(), "the button did not follow the command"


def test_the_swap_button_is_labelled_for_a_narrow_dock(window, sample_png):
    """The command's own label is written for the keybind editor, where it
    sits among a hundred others; the button is in a dock 12.5 font-heights
    wide and next to a palette, where "Swap" is unambiguous.

    **Asserted again after a document is open**, which is the half that
    catches the real failure: a `QToolButton` holding a default action re-reads
    the action's `iconText` whenever it emits `changed`, and enabling it emits
    `changed`, so a short label set on the *button* passes on a fresh window
    and reverts the moment anything is loaded.
    """
    button = window.palette_panel.swap_button
    assert button.text() == "Swap"

    window.load_path(sample_png)
    assert button.text() == "Swap", "the label reverted once the command enabled"
    window.convert_to_truecolour()
    assert button.text() == "Swap"
    assert window._actions["palette-swap"].text() == "Swap Colours"


def test_the_swap_command_is_offered_on_both_document_kinds(window, sample_png):
    """Its neighbour `palette-primary` is truecolour-only, and copying that
    gate would leave the indexed pair with no swap at all: the panel button
    that reaches the other one is disabled there."""
    action = window._actions["palette-swap"]
    assert not action.isEnabled(), "nothing to swap with no document open"

    window.load_path(sample_png)
    assert action.isEnabled()
    window.convert_to_truecolour()
    assert action.isEnabled()


def test_a_selection_change_does_not_clear_a_floating_pieces_frame(
    window, sample_png
):
    """**A collision between two tools, which only the window wires together.**
    `_sync_bounds_frame` runs on every selection change and stands the
    *inactive* bounds tool down; that reset pushes `show_transform_frame(None)`
    and `show_selection_preview(None)`, over whatever the active tool has just
    put there. The tools' own test drives `stand_down` by hand and so pins the
    guard but not the wiring. This one goes through the window, so moving the
    guard or adding a second clearing path here is caught.
    """
    window.load_path(sample_png)
    # The bounds tool has to have been selected once for the window to hold an
    # instance of it at all; that is the state the bug needs.
    window.select_tool("bounds")
    window.select_tool("move")
    window.select_all()
    window.copy()
    window.paste()
    assert window.canvas.transform_frame is not None, "the piece raised a frame"

    window.select_all()

    assert window.canvas.transform_frame is not None, (
        "the inactive bounds tool must not clear the active tool's frame"
    )
    assert window.canvas.floating_block is not None, "and the piece is still up"


def test_the_clipboard_outlives_the_document_it_came_from(window, sample_png):
    """Copy here, close, paste there. Safe rather than merely convenient: the
    block carries its source palette and `adapt` converts through the same
    exact-match-or-refuse path a whole-document conversion uses."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()

    window.close_file()
    assert window.document is None
    window.load_path(sample_png)

    assert window._actions["edit-paste"].isEnabled() is True
    assert window.paste() is True


def test_a_copy_reaches_the_system_clipboard_as_rgba(window, sample_png, qapp):
    """Interop only: this program's own Paste reads the native block, which
    is why an indexed copy can go out as RGBA without losing anything."""
    window.load_path(sample_png)
    window.select_all()

    window.copy()

    image = qapp.clipboard().image()
    assert not image.isNull()
    assert (image.width(), image.height()) == (
        window.document.size.w,
        window.document.size.h,
    )


def test_paste_reads_from_the_system_clipboard_when_the_native_one_is_empty(
    window, sample_png, qapp
):
    """**The missing half of interop, filled in.** Nothing had ever wired
    Paste to read what another program put on the clipboard: `paste()`
    checked only its own native store, so a copy made outside daubED had
    nowhere to land regardless of what the clipboard held."""
    window.load_path(sample_png)
    assert window._clipboard.is_empty

    # (255, 0, 0) opaque: an exact match for `sample_png`'s palette, so this
    # is testing the missing wiring, not the (already-tested) refusal path.
    external = QImage(4, 4, QImage.Format_RGB32)
    external.fill(QColor(255, 0, 0))
    qapp.clipboard().setImage(external)

    assert window._actions["edit-paste"].isEnabled() is True

    assert window.paste() is True
    assert window.canvas.tool_is_live is True
    block = window.canvas.floating_block
    assert block is not None
    assert block.size == Size(4, 4)


def test_a_same_document_copy_and_paste_never_takes_the_rgba_path(
    window, sample_png, qapp
):
    """A same-document Copy/Paste must stay an exact index copy, never a round
    trip out through colour and back.

    **Rewritten**: this test used to plant a foreign image on the system
    clipboard and assert the native block won anyway, which encoded the rule
    that broke pasting from other programs: one Copy inside daubED shadowed
    the system clipboard for the rest of the session. A foreign copy landing
    after ours now correctly wins (see
    `test_another_program_copying_beats_a_stale_native_block`), so the
    invariant is asserted the way it actually holds: our own copy is still
    what the clipboard shows, and the index path is taken because of that."""
    window.load_path(sample_png)
    window.select_all()
    original = window.document.layers[0].pixels.copy()
    window.copy()

    assert window._prefer_native_clipboard() is True
    window.paste()
    window.canvas.commit_tool()

    assert np.array_equal(window.document.layers[0].pixels, original), (
        "an internal round trip must not go through RGBA"
    )


def test_a_copy_puts_a_token_on_the_clipboard_beside_the_image(
    window, sample_png, qapp
):
    """The token is what lets Paste tell our own copy from another program's,
    without asking `ownsClipboard()`, which returns False under the
    offscreen platform even for a copy this very process just made, so a
    precedence rule built on it silently inverts."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()

    mime = qapp.clipboard().mimeData()
    assert mime.hasImage(), "other programs still have to see a plain image"
    assert mime.hasFormat(main_window.CLIPBOARD_TOKEN_MIME)
    assert main_window.system_clipboard_token() == window._clipboard_token


def test_a_token_that_does_not_read_back_falls_back_to_the_native_block(
    window, sample_png, qapp, monkeypatch
):
    """**An unreadable token must cost interop, never fidelity.**

    Whether a platform hands application-specific MIME data back is exactly
    what `offscreen` answers differently from a real desktop: the trap
    `ownsClipboard()` set. If the token cannot be read back, comparing ours
    against None would call our *own* copy foreign and send every
    same-document paste through RGBA, which is the path that can punch a hole
    through a sprite. So Copy stores no token, and Paste prefers the native
    block."""
    window.load_path(sample_png)
    window.select_all()
    monkeypatch.setattr(main_window, "system_clipboard_token", lambda: None)

    window.copy()

    assert window._clipboard_token is None, (
        "a token that cannot be read back must not be recorded as written"
    )
    assert window._prefer_native_clipboard() is True


def test_another_program_copying_beats_a_stale_native_block(
    window, sample_png, qapp
):
    """**The bug "Copy in Krita, Paste in daubED" actually hit.** Preferring
    the native block whenever it was non-empty made it win *forever*: one
    Copy inside daubED and every later paste from another program returned
    daubED's own content instead, with the system clipboard never read.

    A foreign copy is a plain `setImage` with no token, which is exactly what
    another program's copy looks like, so this needs no patching, and the
    branch it covers is reachable the same way it is in real use."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    assert not window._clipboard.is_empty

    # (255, 0, 0) is an exact match for `sample_png`'s palette, so this tests
    # the precedence, not the conversion refusal.
    external = QImage(4, 4, QImage.Format_RGB32)
    external.fill(QColor(255, 0, 0))
    qapp.clipboard().setImage(external)

    assert window._prefer_native_clipboard() is False
    assert window.paste() is True
    block = window.canvas.floating_block
    assert block is not None
    assert block.size == Size(4, 4), (
        "the system clipboard must win once another program has copied"
    )


def test_a_system_clipboard_with_no_image_leaves_the_native_block_in_charge(
    window, sample_png, qapp
):
    """Native wins the tie, and that direction is the load-bearing one: taking
    the RGBA path on a guess can land a pixel on the wrong index, because real
    Doom palettes hold byte-identical duplicate entries. Stale
    content is visible and undoable; a punched hole is neither."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()

    qapp.clipboard().clear()

    assert window._prefer_native_clipboard() is True


def _external_screenshot() -> QImage:
    """An image whose colours no sprite palette has, which is what a Krita
    paint-over or a Flameshot capture actually is."""
    image = QImage(4, 4, QImage.Format_RGB32)
    image.fill(QColor(17, 99, 123))
    return image


def test_pasting_unmatched_colours_offers_to_widen_the_document(
    window, sample_png, qapp, monkeypatch
):
    """**The half of "Krita → daubED" the precedence fix made reachable.**
    Until the native block stopped shadowing the system clipboard this branch
    could not run at all, so it arrives with that fix rather than after it."""
    window.load_path(sample_png)
    assert window.document.palette is not None

    qapp.clipboard().setImage(_external_screenshot())
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes)
    )

    assert window.paste() is True
    assert window.document.palette is None, "the document should have widened"
    # Reversible: the palette is remembered, not discarded.
    assert window.document.former_palette is not None

    window.canvas.commit_tool()
    pasted = window.document.layers[0].pixels[0, 0]
    assert tuple(int(v) for v in pasted[:3]) == (17, 99, 123), (
        "the paste must keep its exact colours, not be quantised to the palette"
    )


def test_declining_the_conversion_leaves_the_document_alone(
    window, sample_png, qapp, monkeypatch
):
    """Refusing is a real answer, not a dead end: the palette survives and the
    reason is said out loud rather than the paste failing silently."""
    window.load_path(sample_png)
    original = window.document.layers[0].pixels.copy()

    qapp.clipboard().setImage(_external_screenshot())
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No)
    )

    assert window.paste() is False
    assert window.document.palette is not None
    assert np.array_equal(window.document.layers[0].pixels, original)
    assert "Cannot paste" in window.status_message


def test_a_truecolour_document_never_asks_because_it_cannot_refuse(
    window, sample_png, qapp, monkeypatch
):
    """The prompt is gated on there being a palette at all. Converting *into*
    truecolour is the direction that never has to guess, so a truecolour
    target has no refusal to recover from and must not be asked."""
    window.load_path(sample_png)
    window.convert_to_truecolour()
    assert window.document.palette is None

    qapp.clipboard().setImage(_external_screenshot())

    def refuse_to_be_called(*args, **kwargs):
        raise AssertionError("a truecolour paste must not prompt")

    monkeypatch.setattr(QMessageBox, "question", staticmethod(refuse_to_be_called))

    assert window.paste() is True


def test_edit_paste_is_enabled_by_a_system_clipboard_image_alone(
    window, sample_png, qapp
):
    window.load_path(sample_png)
    assert window._actions["edit-paste"].isEnabled() is False

    image = QImage(2, 2, QImage.Format_RGB32)
    image.fill(QColor(0, 0, 0))
    qapp.clipboard().setImage(image)
    window._update_clipboard_actions()

    assert window._actions["edit-paste"].isEnabled() is True


def test_copy_selection_needs_a_selection_and_paste_selection_needs_something_held(
    window, sample_png
):
    """The same shape as Copy/Paste's own gating test, for the geometry-only
    pair: a selection makes Copy Selection live, and what it puts on the
    clipboard is what makes Paste Selection live in turn."""
    window.load_path(sample_png)
    assert window._actions["edit-copy-selection"].isEnabled() is False
    assert window._actions["edit-paste-selection"].isEnabled() is False

    window.select_all()
    assert window._actions["edit-copy-selection"].isEnabled() is True
    assert window._actions["edit-paste-selection"].isEnabled() is False

    assert window.copy_selection() is True
    assert window._actions["edit-paste-selection"].isEnabled() is True


def test_copy_selection_puts_polygon_json_on_the_clipboard_no_pixels(
    window, sample_png, qapp
):
    """Distinct from `copy()`: nothing here is a `QImage`, only the shape as
    text, so a document of a completely different size can still read it."""
    window.load_path(sample_png)
    commands.set_selection(window.document, Selection.from_rect(Rect(1, 2, 3, 4)))

    assert window.copy_selection() is True

    mime = qapp.clipboard().mimeData()
    assert not mime.hasImage()
    data = json.loads(qapp.clipboard().text())
    assert data["polygonList"], "an actual selection produces at least one loop"


def test_paste_selection_replaces_by_default(window, sample_png):
    """With no modifier held, Paste Selection behaves like Replace: the
    default `SelectionToolBase._combine_mode` a fresh session starts on."""
    window.load_path(sample_png)
    commands.set_selection(window.document, Selection.from_rect(Rect(0, 0, 8, 6)))
    window.copy_selection()
    commands.set_selection(window.document, Selection.from_rect(Rect(0, 0, 2, 2)))

    assert window.paste_selection() is True

    assert window.document.selection == Selection.from_rect(Rect(0, 0, 8, 6))


def test_paste_selection_with_ctrl_held_adds_to_the_existing_selection(
    window, sample_png, qapp, monkeypatch
):
    """The combine-modes half of the contract: reading the same live
    modifier a selection tool's drag reads (`SelectionToolBase._override_from`
    through `canvas_widget.tool_modifiers`), not a second mechanism invented
    for this one command."""
    window.load_path(sample_png)
    commands.set_selection(window.document, Selection.from_rect(Rect(0, 0, 2, 2)))
    data = mask_to_polygon_json(np.ones((2, 2), dtype=bool), Rect(4, 4, 2, 2))
    qapp.clipboard().setText(json.dumps(data))
    monkeypatch.setattr(
        main_window.QApplication,
        "keyboardModifiers",
        staticmethod(lambda: Qt.ControlModifier),
    )

    assert window.paste_selection() is True

    expected = combined(
        Selection.from_rect(Rect(0, 0, 2, 2)),
        Selection.from_rect(Rect(4, 4, 2, 2)),
        SelectionMode.UNION,
    )
    assert window.document.selection == expected
    # And a plain rectangle union of two disjoint rectangles is not itself a
    # rectangle, so this is also a check that Ctrl was genuinely read rather
    # than the call quietly falling back to Replace.
    assert window.document.selection != Selection.from_rect(Rect(4, 4, 2, 2))


def test_paste_selection_reads_malformed_json_as_a_refusal_not_a_crash(
    window, sample_png, qapp
):
    qapp.clipboard().setText("not valid json at all")
    window.load_path(sample_png)

    assert window.paste_selection() is False


def test_selection_json_nested_too_deep_to_parse_is_nothing_to_paste(
    window, sample_png, qapp
):
    """json.loads raises RecursionError here, which is not a ValueError."""
    from daubed.ui.main_window import system_clipboard_has_selection_json

    qapp.clipboard().setText("[" * 20_000 + "]" * 20_000)
    window.load_path(sample_png)

    assert system_clipboard_has_selection_json() is False
    assert window.paste_selection() is False


def test_copy_paste_selection_round_trips_a_shape_with_a_hole_through_the_window(
    window, sample_png, qapp
):
    """The tracer/rasteriser pair is already exhaustively proven at the
    `core/selection_json.py` level (`test_a_shape_with_a_hole_round_trips_
    exactly`); what that level cannot show is whether the actual
    `copy_selection`/`paste_selection` commands carry a hole through the real
    clipboard text unharmed, rather than e.g. `filled_window` or `from_mask`
    silently flattening it somewhere in between."""
    window.load_path(sample_png)
    mask = np.ones((4, 4), dtype=bool)
    mask[1:3, 1:3] = False  # a hole in the middle
    original = Selection.from_mask(Rect(0, 0, 4, 4), mask)
    commands.set_selection(window.document, original)

    assert window.copy_selection() is True
    commands.set_selection(window.document, None, description="Deselect")

    assert window.paste_selection() is True
    assert window.document.selection == original


def test_paste_selection_onto_a_smaller_document_clips_to_it(window, sample_png, qapp):
    """The clipping itself is proven at the `polygon_json_to_mask` level
    (`test_a_polygon_is_clipped_to_the_document`); this is the same claim
    reached through the real window commands and a real second document,
    where a document-size mismatch bug would actually surface."""
    window.load_path(sample_png)  # 8x6
    commands.set_selection(window.document, Selection.from_rect(Rect(0, 0, 8, 6)))
    assert window.copy_selection() is True

    smaller = Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((3, 4, 4), dtype=np.uint8), name="L0")],
    )
    window._adopt_document(smaller, None)

    assert window.paste_selection() is True
    assert window.document.selection == Selection.from_rect(Rect(0, 0, 4, 3))


@pytest.mark.parametrize(
    "held, mode",
    [
        (Qt.AltModifier, SelectionMode.SUBTRACT),
        (Qt.ControlModifier | Qt.AltModifier, SelectionMode.INTERSECT),
    ],
)
def test_paste_selection_honours_alt_and_ctrl_alt_combine_modes(
    window, sample_png, qapp, monkeypatch, held, mode
):
    """The Ctrl (UNION) case is already covered
    (`test_paste_selection_with_ctrl_held_adds_to_the_existing_selection`);
    Alt and Ctrl+Alt read the same live-modifier path but were never actually
    exercised, and `_override_from` branches on all three independently."""
    window.load_path(sample_png)
    commands.set_selection(window.document, Selection.from_rect(Rect(0, 0, 4, 4)))
    # Overlapping but not nested either way: REPLACE, SUBTRACT, UNION and
    # INTERSECT all give four different results for this pair, so a mode
    # silently falling back to the wrong one cannot coincide with the right
    # answer by accident (a rect fully inside the other cannot tell REPLACE
    # from INTERSECT, which a first version of this test learned the hard way).
    data = mask_to_polygon_json(np.ones((4, 4), dtype=bool), Rect(2, 2, 4, 4))
    qapp.clipboard().setText(json.dumps(data))
    monkeypatch.setattr(
        main_window.QApplication,
        "keyboardModifiers",
        staticmethod(lambda: held),
    )

    assert window.paste_selection() is True

    expected = combined(
        Selection.from_rect(Rect(0, 0, 4, 4)),
        Selection.from_rect(Rect(2, 2, 4, 4)),
        mode,
    )
    assert window.document.selection == expected
    # And confirm the modifier was genuinely read rather than falling back to
    # Replace: REPLACE would give the pasted rect itself, which differs from
    # both SUBTRACT's and INTERSECT's results for this overlapping pair.
    assert window.document.selection != Selection.from_rect(Rect(2, 2, 4, 4))
    assert window.document.selection != Selection.from_rect(Rect(0, 0, 4, 4))


def test_image_to_block_round_trips_through_block_to_image(sample_png):
    """The two conversion directions agree: what `block_to_image` writes out,
    `image_to_block` reads back as the same pixels."""
    from daubed.core.clipboard import PixelBlock

    original = np.zeros((5, 3, 4), dtype=np.uint8)
    original[..., 0] = 10
    original[..., 1] = 200
    original[..., 2] = 30
    original[..., 3] = 255
    block = PixelBlock(pixels=original, kind=PixelKind.RGBA8, origin=Point(0, 0))

    image = block_to_image(block)
    restored = image_to_block(image, Point(0, 0))

    assert restored is not None
    assert np.array_equal(restored.pixels, original)


def test_image_to_block_of_a_null_image_is_none():
    assert image_to_block(QImage(), Point(0, 0)) is None


def _two_layer_rgba_document() -> Document:
    return Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="L0"),
            Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="L1"),
        ],
    )


def test_save_losses_message_flattens_for_a_multilayer_still_format(tmp_path):
    message = _save_losses_message(_two_layer_rgba_document(), tmp_path / "sprite.png")
    assert message is not None
    assert "cannot hold a layer stack" in message
    assert "animation frames" not in message


def test_save_losses_message_reinterprets_for_a_multilayer_animated_format(tmp_path):
    """The defect this branch exists to fix: saving a multi-layer document to
    an animated format used to say the format "cannot hold a layer stack",
    which is false for one that turns the layers into frames instead of
    discarding them. Gating `flattening` on `not is_native` alone, without
    also excluding an animated target, is exactly what reintroduces it."""
    message = _save_losses_message(_two_layer_rgba_document(), tmp_path / "sprite.apng")
    assert message is not None
    assert "animation frames" in message
    assert "cannot hold a layer stack" not in message


def test_save_losses_message_reinterprets_for_a_multilayer_gif(tmp_path):
    """`.apng` and `.gif` are both animated, and the animated-format test above only
    exercised `.apng`. `is_animated` is generic over the extension set, so
    this is the check confirming `.gif` genuinely reached that seam rather
    than assuming a second animated format works because the first one did.
    """
    message = _save_losses_message(_two_layer_rgba_document(), tmp_path / "clip.gif")
    assert message is not None
    assert "animation frames" in message
    assert "cannot hold a layer stack" not in message


def test_save_losses_message_for_webp_follows_the_animate_choice(tmp_path):
    """`.webp` holds either, so the extension cannot pick the category: a
    stack with no animation data flattens by default, one with a delay
    animates by default, and an explicit `animate` overrides either, with
    the codec's own losses asked the same question."""
    from daubed.core.layer import FrameInfo
    from daubed.io import apng_doc

    path = tmp_path / "sprite.webp"
    document = _two_layer_rgba_document()
    document.layers[1].opacity = 0.5

    still = _save_losses_message(document, path)
    assert "cannot hold a layer stack" in still
    assert apng_doc.OPACITY_BLEND_LOST not in still

    animated = _save_losses_message(document, path, animate=True)
    assert "animation frames" in animated
    assert "cannot hold a layer stack" not in animated
    assert apng_doc.OPACITY_BLEND_LOST in animated

    document.layers[0].frame = FrameInfo(40)
    assert "animation frames" in _save_losses_message(document, path)
    assert "cannot hold a layer stack" in _save_losses_message(document, path, animate=False)


def test_save_losses_message_names_the_timing_a_one_layer_animation_drops_as_a_still(
    tmp_path,
):
    """One layer with a delay has no flatten warning to carry the lost timing,
    so the codec's sentence is the whole message, for PNG and a WebP still
    alike. An animated WebP save of it has nothing to say."""
    from daubed.core.layer import FrameInfo
    from daubed.io import png_doc

    document = _two_layer_rgba_document()
    del document.layers[1]
    document.layers[0].frame = FrameInfo(40)

    for message in (
        _save_losses_message(document, tmp_path / "one.png"),
        _save_losses_message(document, tmp_path / "one.webp", animate=False),
    ):
        assert message is not None
        assert png_doc.ANIMATION_DATA_LOST in message
        assert "cannot hold a layer stack" not in message
    assert _save_losses_message(document, tmp_path / "one.webp", animate=True) is None


@pytest.mark.parametrize("name", ["clip.gif", "clip.apng"])
def test_save_losses_message_counts_frames_without_the_hidden_layer(tmp_path, name):
    """A hidden layer is a skipped frame, so a sentence that says so must not
    count it among the frames the file gets."""
    document = _two_layer_rgba_document()
    document.layers.insert(
        1,
        Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="Hidden", visible=False),
    )
    message = _save_losses_message(document, tmp_path / name)
    assert message is not None
    assert "This document has 3 layers" in message
    assert "2 frames in all" in message
    assert "3 frames" not in message and "3 animation frames" not in message


def test_save_losses_message_names_a_single_remaining_frame_in_the_singular(tmp_path):
    document = _two_layer_rgba_document()
    document.layers[1].visible = False
    message = _save_losses_message(document, tmp_path / "clip.gif")
    assert message is not None
    assert "1 frame in all" in message


def test_save_losses_message_words_a_one_frame_apng_as_baked(tmp_path):
    """One visible layer in an APNG takes the still-PNG flatten, which bakes
    a layer at 50 % into alpha 128, so `apng_doc.losses` names nothing and a
    header calling it animation frames, or saying opacity has no meaning,
    would contradict it.

    Revert: drop the `bakes_blending` gate in `_save_losses_message`. The
    frames header and its clause come back beside a losses list that no
    longer names opacity.
    """
    from daubed.io import apng_doc

    document = _two_layer_rgba_document()
    document.layers[0].opacity = 0.5
    document.layers[1].visible = False
    message = _save_losses_message(document, tmp_path / "clip.apng")
    assert message is not None
    assert ANIMATION_SINGLE_FRAME_WARNING.format(layers=2) in message
    assert "animation frames" not in message and "in all" not in message
    assert ANIMATION_BLENDING_CLAUSE not in message
    assert apng_doc.OPACITY_BLEND_LOST not in message
    assert apng_doc.OPACITY_BLEND_LOST not in apng_doc.losses(document)


def test_save_losses_message_keeps_the_blending_clause_for_a_multiframe_apng(tmp_path):
    """Guard: two visible layers are two frames, which cannot carry opacity."""
    from daubed.io import apng_doc

    document = _two_layer_rgba_document()
    document.layers[0].opacity = 0.5
    message = _save_losses_message(document, tmp_path / "clip.apng")
    assert ANIMATION_BLENDING_CLAUSE in message
    assert apng_doc.OPACITY_BLEND_LOST in message


def test_save_losses_message_keeps_the_blending_clause_for_one_gif_or_webp_frame(
    tmp_path,
):
    """A GIF or animated WebP frame is the raw layer even when it is the only
    one, so opacity really is dropped there: a WebP save of a layer at 50 %
    writes alpha 255, and both codecs' losses say so."""
    from daubed.io import gif_doc, webp_doc

    document = _two_layer_rgba_document()
    document.layers[0].opacity = 0.5
    document.layers[1].visible = False
    for message in (
        _save_losses_message(document, tmp_path / "clip.gif"),
        _save_losses_message(document, tmp_path / "clip.webp", animate=True),
    ):
        assert "1 frame in all" in message
        assert ANIMATION_BLENDING_CLAUSE in message
    assert gif_doc.OPACITY_BLEND_LOST in gif_doc.losses(document)
    assert webp_doc.OPACITY_BLEND_LOST in webp_doc.losses(document, animated=True)


def test_save_losses_message_does_not_claim_openraster_flattens(tmp_path):
    """The third format that is not a still picture, and the reason this
    branch asks `keeps_layers` rather than `is_native`: an OpenRaster save
    keeps every layer, so warning that the format "cannot hold a layer stack"
    would be false in the same way the animated case was. Nothing else is lost
    from a plain truecolour document either, so there is nothing to say at
    all."""
    message = _save_losses_message(_two_layer_rgba_document(), tmp_path / "sprite.ora")
    assert message is None


def test_save_losses_message_is_none_when_nothing_would_be_lost(tmp_path):
    document = Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="L0")],
    )
    assert _save_losses_message(document, tmp_path / "sprite.png") is None
    assert _save_losses_message(document, tmp_path / "sprite.apng") is None


def test_save_losses_message_is_none_for_an_unknown_extension(tmp_path):
    """The save itself is about to fail on this and report it properly;
    refusing here instead would report it as a cancelled save."""
    document = Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="L0")],
    )
    assert _save_losses_message(document, tmp_path / "sprite.txt") is None


def _one_layer_rgba_document() -> Document:
    return Document(
        size=Size(2, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="L0")],
    )


@pytest.mark.parametrize(
    "name,sentence",
    [
        ("sprite.lmp", picture_doc.TRUECOLOUR_REFUSED),
        ("clip.gif", gif_doc.TRUECOLOUR_REFUSED),
    ],
)
def test_save_refusal_message_names_a_truecolour_refusal(tmp_path, name, sentence):
    message = _save_refusal_message(_one_layer_rgba_document(), tmp_path / name)
    assert message is not None
    assert message.startswith(f"{name} was not saved.")
    assert sentence[1:] in message


def test_save_refusal_message_names_an_oversized_icon(tmp_path):
    document = _indexed_document()
    document.layers[0].pixels = np.zeros((1, 257), dtype=np.uint8)
    document.size = Size(257, 1)
    message = _save_refusal_message(document, tmp_path / "big.ico")
    assert message is not None
    assert "most 256x256" in message


def test_save_refusal_message_is_none_for_a_png_and_an_unknown_extension(tmp_path):
    document = _one_layer_rgba_document()
    assert _save_refusal_message(document, tmp_path / "sprite.png") is None
    assert _save_refusal_message(document, tmp_path / "sprite.txt") is None


def _no_modal(*args, **kwargs):
    raise AssertionError("a refused save must show only the refusal box")


def test_a_refused_save_shows_one_ok_box_and_writes_nothing(
    window, tmp_path, monkeypatch, save_refusal_prompt
):
    """Truecolour to `.lmp`: the codec says up front it cannot write this, so
    neither "Save anyway?" nor "Could not save file" may appear. Two layers,
    so there is a flatten warning a skipped pre-check would ask about."""
    window.new_file(Size(4, 4))
    window.add_layer()
    assert window.document.kind is PixelKind.RGBA8
    assert len(window.document.layers) == 2
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_no_modal))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(_no_modal))
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    assert window._write_to(out_dir / "sprite.lmp") is False

    assert len(save_refusal_prompt.asked) == 1
    title, text = save_refusal_prompt.asked[0]
    assert title == SAVE_REFUSED_TITLE.format(format="Doom picture")
    assert title == "Cannot save as Doom picture"
    assert picture_doc.TRUECOLOUR_REFUSED[1:] in text
    assert list(out_dir.iterdir()) == []


def test_a_save_refused_only_at_write_time_shows_the_same_box(
    window, sample_png, tmp_path, monkeypatch, save_refusal_prompt
):
    """Content that has outgrown its palette can only be caught once the
    pixels are flattened, so it passes the pre-check; the codec's
    `SaveRefusal` still reaches the refusal box, not the failed-write one."""
    assert window.load_path(sample_png) is True
    commands.convert_to_rgba(window.document, restore_on_save=True)
    window.document.layers[0].pixels[0, 0] = (1, 2, 3, 255)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(_no_modal))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(_no_modal))
    out = tmp_path / "sprite.lmp"

    assert _save_refusal_message(window.document, out) is None
    assert window._write_to(out) is False

    assert len(save_refusal_prompt.asked) == 1
    title, text = save_refusal_prompt.asked[0]
    assert title == "Cannot save as Doom picture"
    assert picture_doc.PALETTE_OUTGROWN_REFUSED[1:] in text
    assert not out.exists()


def test_animation_and_flatten_warning_constants_are_distinct_and_used():
    assert "animation frames" in ANIMATION_WARNING
    assert "single frame" in ANIMATION_SINGLE_FRAME_WARNING
    assert "cannot hold a layer stack" in FLATTEN_WARNING


def test_a_rect_drag_on_the_canvas_selects_and_shows_it(window, sample_png):
    """End to end through the real dispatch: the tool commits, the window
    notices via stroke_finished, and the overlay follows."""
    window.load_path(sample_png)
    window.select_tool("select")
    tool, context = window.canvas.tool, window.canvas.tool_context()

    tool.on_press(context, 1, 1)
    tool.on_move(context, 4, 3)
    assert window.canvas.selection_preview is not None
    assert window.document.selection is None  # a band is not a selection yet

    tool.on_release(context, 4, 3)
    window.canvas.stroke_finished.emit()

    assert window.canvas.selection_preview is None
    assert window.document.selection == Selection.from_rect(Rect(1, 1, 4, 3))
    assert window.canvas.selection == window.document.selection


def test_undo_right_after_a_paste_only_cancels_the_paste(window, sample_png):
    """**A real bug, reproduced before it was fixed.** `undo()` used to
    unconditionally cancel a live tool *and then* pop the real undo stack in
    the same keypress, so Ctrl+Z right after a Paste both cancelled the
    floating piece (correct) and silently undid whatever real edit came
    before it (not asked for, and not visible as having happened). Pinned on
    `redo_description` rather than a bare item count: an earlier version of
    this test asserted only the count, and passed for the wrong reason:
    `select_all()` and the extra undo happened to move the count by the same
    amount, hiding that the wrong item had been popped."""
    window.load_path(sample_png)
    window.select_all()  # a real, committed history item: "Select All"
    window.copy()
    window.paste()
    assert window.canvas.tool_is_live is True

    window.undo()

    assert window.canvas.tool_is_live is False, (
        "one undo should have cancelled the floating paste"
    )
    assert window.document.history.redo_description != "Select All", (
        "one undo after a paste must not also reach back into real history"
    )


def test_undo_after_moving_a_paste_reverts_the_move_before_the_paste(
    window, sample_png
):
    """**The behaviour that motivated `undo_step`.** Drag or nudge a piece
    after it lands and Ctrl-Z used to do the same thing a fresh, never-moved
    paste's Ctrl-Z did: discard it outright in one press, losing where it was
    dropped as well as the paste itself. Now the first press only reverts
    the position (the piece stays live, exactly as if it had just been
    pasted and never touched), and only a second press discards it, matching
    a fresh paste's own single-press cancel."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    assert window.canvas.tool_is_live is True
    assert window.canvas.nudge_tool(3, 2) is True

    window.undo()

    assert window.canvas.tool_is_live is True, (
        "the first Ctrl-Z reverts the move, it does not discard the paste"
    )

    window.undo()

    assert window.canvas.tool_is_live is False, (
        "the second Ctrl-Z discards the paste, matching a fresh paste's own "
        "single-press cancel"
    )


def test_three_undos_after_a_moved_paste_reach_the_real_prior_edit(
    window, sample_png
):
    """The full sequence: revert the move, discard the paste, then (and
    only then) reach back into real document history."""
    window.load_path(sample_png)
    window.select_all()  # a real, committed history item: "Select All"
    window.copy()
    window.paste()
    window.canvas.nudge_tool(1, 1)

    window.undo()  # reverts the nudge
    assert window.canvas.tool_is_live is True

    window.undo()  # discards the paste
    assert window.canvas.tool_is_live is False
    assert window.document.history.undo_description == "Select All"

    window.undo()  # only now reaches real history

    assert window.document.selection is None
    assert window.document.history.can_undo is False


def test_undo_with_nothing_live_behaves_as_before(window, sample_png):
    """The fix must not cost the ordinary case anything: with no live tool,
    Undo still reaches straight into real history."""
    window.load_path(sample_png)
    window.select_all()
    assert window.document.history.undo_description == "Select All"

    window.undo()

    assert window.document.selection is None
    assert window.document.history.can_undo is False


def test_undo_after_committing_a_move_bounds_edit_reaches_it_in_one_press(
    window, sample_png
):
    """**A real bug, reproduced before it was fixed.** `MoveBoundsTool` is
    deliberately live at its just-committed identity too (see its module
    docstring), which used to make `cancel_stroke(for_step_back=True)` fire
    on every such Ctrl+Z - it guarded on `tool_is_live` alone, not on there
    being anything to cancel - discarding the inert frame instead of falling
    through to `document.history.undo()`. The press was not lost outright
    (a second Ctrl+Z did reach the real edit), but it read as "Ctrl+Z did
    nothing" for one press per Move Bounds commit, same shape as the
    Move/Paste bug `test_undo_right_after_a_paste_only_cancels_the_paste`
    documents above, just one press later.

    Driven through a real Ctrl+Z via `QTest` rather than calling `window.undo()`
    directly: the eyes-on ask was specifically "a real Ctrl+Z in the running
    app", and a direct call skips Qt's own shortcut dispatch (window
    activation, focus, the action's enabled state) on the way to the same
    method."""
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.load_path(sample_png)
    window.select_all()  # a real, committed history item: "Select All"
    window.select_tool("bounds")
    assert window.canvas.nudge_tool(2, 0) is True
    window.canvas.commit_tool()
    assert window.document.history.undo_description == "Move Selection Bounds"

    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_Z, Qt.ControlModifier)

    assert window.document.history.undo_description == "Select All", (
        "one undo right after a committed, at-rest Move Bounds edit must "
        "reach it, not spend the press cancelling the frame's own inert "
        "live state"
    )


# ----------------------------------------------------------------------
# Enter: commit and deselect
# ----------------------------------------------------------------------


class _LiveUntilFinishTool(Tool):
    """A minimal stand-in for the Gradient and Line/Curve tools, which are
    what the live-until-Finish seam is actually for: goes live on press and
    writes one pixel on commit. Exercises `Tool.options_changed`,
    `Tool.deselects_on_commit` and `ToolContext.show_handles` without either
    real tool's own behaviour in the way.
    """

    name = "live-test"
    title = "Live Test"

    def __init__(self, *, deselects_on_commit=None) -> None:
        super().__init__()
        if deselects_on_commit is not None:
            self.deselects_on_commit = deselects_on_commit
        self._live = False
        self._start = None
        self.options_changed_calls = 0

    def options_schema(self):
        return (IntOption("value", "Value", 0, 255, 0),)

    @property
    def is_live(self) -> bool:
        return self._live

    def on_press(self, ctx, x, y, modifiers=0) -> None:
        self._live = True
        self._start = (x, y)

    def on_cancel(self, ctx) -> None:
        self._live = False
        self._start = None

    def options_changed(self, ctx) -> None:
        """Recomputes only while live. **Deliberately reads `self._start`**,
        set only in `on_press` and cleared on commit/cancel, so a call with
        nothing live raises if the guard below is ever dropped: that failure
        is what proves the "safe to call unconditionally" contract, rather
        than a no-op body that could not fail either way.
        """
        if not self._live:
            return
        _ = self._start[0] + self._start[1]
        self.options_changed_calls += 1

    def commit(self, ctx) -> None:
        if not self._live:
            return
        self._live = False
        self._start = None
        document = ctx.document
        layer = ctx.layer
        region = np.zeros(layer.pixels.shape[:2], dtype=bool)
        region[0, 0] = True
        original = layer.pixels[region].copy()
        layer.pixels[region] = ctx.paint_value
        layer.touch()
        rect = bounding_rect_of_mask(region)
        ctx.invalidate(rect, layer)
        index = document.layer_index_by_uid(layer.uid)
        if index is None:
            return
        sub = region[rect.slices()]
        packed = None if sub.all() else pack_mask(sub)
        commands.record_pixel_diff(
            document, rect, packed, original, index, description="Live Test"
        )


def _make_live(window, *, deselects_on_commit=None):
    """Install `_LiveUntilFinishTool` directly on the real canvas and press
    it live. Bypasses `TOOL_CLASSES`/`select_tool` on purpose: this tool
    exists only for this test module, not as a shipped, registered one.
    """
    tool = _LiveUntilFinishTool(deselects_on_commit=deselects_on_commit)
    window.canvas.set_tool(tool)
    window.options_strip.set_tool(tool)
    context = window.canvas.tool_context()
    tool.on_press(context, 0, 0)
    return tool


def test_edit_commit_does_not_deselect_a_tool_that_opts_out(window, sample_png):
    """A tool that draws inside a selection rather than carrying it must not
    cost a second undo step, through Enter, for a selection the gesture
    never touched.

    Revert: route `edit-commit` back to `self.deselect` directly. A second
    "Deselect" item appears and this goes red.
    """
    window.load_path(sample_png)
    window.select_all()
    before = len(window.document.history.undo_items())

    tool = _make_live(window, deselects_on_commit=False)
    assert window.canvas.tool_is_live is True

    window._actions["edit-commit"].trigger()

    assert len(window.document.history.undo_items()) == before + 1
    assert window.document.history.undo_description == "Live Test"
    assert window.document.selection is not None
    assert window.canvas.tool_is_live is False
    assert tool.is_live is False


def test_ctrl_d_still_deselects_a_tool_that_opts_out_of_enter(window, sample_png):
    """The short-circuit belongs to Enter's own handler, not to `deselect()`
    itself: Ctrl+D must keep deselecting a tool that opted Enter out of it.

    Revert: move the `deselects_on_commit` check inside `deselect()`. Ctrl+D
    stops clearing the selection for this tool and this goes red.
    """
    window.load_path(sample_png)
    window.select_all()

    _make_live(window, deselects_on_commit=False)
    assert window.canvas.tool_is_live is True

    window._actions["edit-deselect"].trigger()

    assert window.canvas.tool_is_live is False
    assert window.document.selection is None
    assert window.document.history.undo_description == "Deselect"


def test_edit_commit_still_deselects_a_tool_that_carries_a_selection(
    window, sample_png
):
    """`deselects_on_commit` defaults True, so a tool that never overrides it
    is unaffected by that option: Enter still costs two undo steps and still
    clears the selection, exactly as before. `MoveTool`, reached here through
    a real Paste, is that case.

    Revert: flip `Tool.deselects_on_commit`'s own class default to False.
    `MoveTool` inherits the flipped default, Enter stops deselecting it, and
    this goes red while the opted-out test above stays green.
    """
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    before = len(window.document.history.undo_items())
    assert window.canvas.tool_is_live is True
    assert isinstance(window.canvas.tool, MoveTool)

    window._actions["edit-commit"].trigger()

    assert len(window.document.history.undo_items()) == before + 2
    assert window.document.selection is None
    assert window.document.history.undo_description == "Deselect"


def test_finish_button_tracks_live_state_including_after_escape(window, sample_png):
    """The Finish button is always present; only its enabled state answers
    "is there something to land". Refreshed from the same place
    `edit-commit`'s own enabled state is (`_update_selection_actions`), not
    from a `stroke_finished`-only listener.

    Driven through real gestures (a synthesized press/release, a real
    Escape and a real Ctrl+Z), not direct tool calls, because the button's
    correctness depends on which refresh path actually fires on each one.
    """
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.load_path(sample_png)
    window.canvas.zoom_actual()
    window.canvas.center_on_image()
    window.canvas.setFocus(Qt.OtherFocusReason)
    QApplication.processEvents()

    def finish_enabled() -> bool:
        # Never cached: `set_tool` rebuilds the strip, which recreates the
        # button object, so a reference taken before that call is stale.
        button = window.options_strip.finish_button
        assert button is not None
        return button.isEnabled()

    assert finish_enabled() is False

    position = window.canvas.mapFromScene(QPointF(0.0, 0.0))

    def press_release(tool) -> None:
        window.canvas.set_tool(tool)
        window.options_strip.set_tool(tool)
        press = QMouseEvent(
            QEvent.MouseButtonPress, QPointF(position),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        )
        window.canvas.mousePressEvent(press)
        release = QMouseEvent(
            QEvent.MouseButtonRelease, QPointF(position),
            Qt.LeftButton, Qt.NoButton, Qt.NoModifier,
        )
        window.canvas.mouseReleaseEvent(release)

    tool_a = _LiveUntilFinishTool()
    press_release(tool_a)
    assert tool_a.is_live is True
    assert finish_enabled() is True

    window.canvas.commit_tool()
    assert finish_enabled() is False

    tool_b = _LiveUntilFinishTool()
    press_release(tool_b)
    assert finish_enabled() is True
    QTest.keyClick(window.canvas, Qt.Key_Escape)
    assert tool_b.is_live is False
    assert finish_enabled() is False, "Escape must leave nothing to Finish"

    # **The leg that actually discriminates.** Escape above unconditionally
    # emits `stroke_finished` (`canvas_widget.py`'s own Escape branch), so a
    # button wired off that signal alone already passes the leg above for
    # the wrong reason. Ctrl+Z discarding a live tool with no `undo_step`
    # override does not: `MainWindow.undo()` calls `_after_history_change()`
    # on that path, never `_after_stroke()`, so only a refresh tied to
    # `_update_selection_actions` (which `_after_history_change` still
    # reaches, through `_update_document_actions`) catches it.
    tool_c = _LiveUntilFinishTool()
    press_release(tool_c)
    assert finish_enabled() is True
    QTest.keyClick(window.canvas, Qt.Key_Z, Qt.ControlModifier)
    assert tool_c.is_live is False
    assert finish_enabled() is False, (
        "a Ctrl+Z that discards a live tool must also disable Finish"
    )


def _shown_with_canvas_focus(window, sample_png):
    window.load_path(sample_png)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)
    QApplication.processEvents()


_OUTSIDE_THE_CANVAS = {
    "finish button": lambda window: window.options_strip.finish_button,
    "width spin box": lambda window: window.options_strip.fields["width"],
    "style combo": lambda window: window.options_strip.fields["style"],
    "layers list": lambda window: window.layers_panel.list,
}


@pytest.mark.parametrize("target", list(_OUTSIDE_THE_CANVAS), ids=list(_OUTSIDE_THE_CANVAS))
def test_escape_on_a_control_outside_the_canvas_cancels_a_live_tool(
    window, qapp, sample_png, target
):
    """Every docked control declines Escape and it bubbles, unaccepted, to the
    window; until that hook existed it was dropped there, and the only way
    back was a click on the canvas, which lands a pending shape.

    Delivered with `QTest.keyClick`, never a direct `keyPressEvent` call:
    the propagation is what is under test.

    Revert: delete `MainWindow.keyPressEvent`. All four stay live.
    """
    _shown_with_canvas_focus(window, sample_png)
    _pending_shape(window, qapp, style="outline")
    before = len(window.document.history.undo_items())
    widget = _OUTSIDE_THE_CANVAS[target](window)
    widget.setFocus(Qt.TabFocusReason)
    qapp.processEvents()
    assert window.canvas.tool_is_live is True

    QTest.keyClick(widget, Qt.Key_Escape)

    assert window.canvas.tool_is_live is False
    assert len(window.document.history.undo_items()) == before
    assert window.options_strip.finish_button.isEnabled() is False


def test_escape_outside_the_canvas_with_nothing_live_keeps_the_selection(
    window, qapp, sample_png
):
    """Outside the canvas Escape only cancels: a key a spin box declined must
    not deselect, a recorded edit, or leaving the Size field inside a
    selection would lose it.

    Mutation: make the window hook deselect when `cancel_on_escape()`
    returns False. The selection goes and a Deselect item is recorded.
    """
    _shown_with_canvas_focus(window, sample_png)
    window.select_all()
    window.select_tool("brush")
    before = len(window.document.history.undo_items())
    size = window.options_strip.fields["size"]
    size.setFocus(Qt.TabFocusReason)
    qapp.processEvents()

    QTest.keyClick(size, Qt.Key_Escape)

    assert window.document.selection is not None
    assert len(window.document.history.undo_items()) == before


def test_escape_closing_a_strip_popup_leaves_the_tool_live(window, qapp, sample_png):
    """An open combo's list is its own window and takes the key itself, so
    the Escape closes the list and never reaches the window hook.

    A guard, green before and after the fix. Shown able to fail by moving
    the hook into a `QApplication` event filter (the rejected shape), which
    sees the key before the popup does and cancels the shape.
    """
    _shown_with_canvas_focus(window, sample_png)
    _pending_shape(window, qapp, style="outline")
    style = window.options_strip.fields["style"]
    style.showPopup()
    qapp.processEvents()
    assert style.view().isVisible()

    QTest.keyClick(style.view(), Qt.Key_Escape)
    qapp.processEvents()

    assert style.view().isVisible() is False
    assert window.canvas.tool_is_live is True


def test_options_changed_default_is_safe_with_nothing_live():
    """The base no-op must tolerate a call with nothing live: no caller of
    `options_changed` is expected to guard first."""
    document = Document(
        size=Size(4, 4),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((4, 4, 4), np.uint8))],
    )
    from daubed.tools.base import ToolContext

    MoveTool().options_changed(ToolContext(document=document))  # must not raise


def test_a_live_capable_tools_own_override_also_tolerates_not_being_live():
    """The other half of the contract: a real override, not just the base
    no-op, must honour it too. `_LiveUntilFinishTool.options_changed` reads
    state that only exists after a press, so this is a genuine positive
    control, not one that could not fail."""
    from daubed.tools.base import ToolContext

    document = Document(
        size=Size(4, 4),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((4, 4, 4), np.uint8))],
    )
    tool = _LiveUntilFinishTool()

    tool.options_changed(ToolContext(document=document))  # must not raise

    assert tool.options_changed_calls == 0


def test_a_colour_change_reaches_a_live_tools_options_changed(window, sample_png):
    """An option-strip write and a colour change are the same event for a
    live tool. Driven through the real public write path
    (`colours_panel.set_primary`), not the private slot setter and not a
    direct call to the window's own wiring method.

    Revert: don't connect `colours_panel.primary_changed`. This goes red.
    """
    window.load_path(sample_png)
    tool = _make_live(window)
    assert window.canvas.tool_is_live is True

    window.colours_panel.set_primary((10, 20, 30, 255))

    assert tool.options_changed_calls == 1

    window.canvas.commit_tool()
    assert window.canvas.tool_is_live is False
    window.colours_panel.set_primary((40, 50, 60, 255))  # must not raise


def test_a_secondary_colour_change_reaches_a_live_tool_once_and_a_swap_once(
    window, sample_png
):
    """The truecolour secondary reaches every live tool, not only Shapes, and
    a swap that moves both colours recomputes once rather than twice.

    Revert: don't connect `colours_panel.secondary_changed` (the first count
    stays 0), or have `swap` emit `secondary_changed` too (the second is 3).
    """
    window.load_path(sample_png)
    window.convert_to_truecolour()
    tool = _make_live(window)

    window.colours_panel.set_secondary((10, 20, 30, 255))
    assert tool.options_changed_calls == 1

    window._actions["palette-swap"].trigger()
    assert tool.options_changed_calls == 2


def test_an_option_strip_write_reaches_a_live_tools_options_changed(
    window, sample_png
):
    """The options-strip half of "present them uniformly": an edit through
    the real field widget reaches the same seam a colour change does."""
    window.load_path(sample_png)
    tool = _make_live(window)

    window.options_strip.fields["value"].setValue(42)

    assert tool.options_changed_calls == 1
    assert tool.option("value") == 42


def test_the_real_context_factory_wires_show_handles_to_the_canvas(
    window, sample_png
):
    """`ToolContext.show_handles` round-trips through the real `context()`
    closure `_install_tool` builds, not just through a hand-assembled
    context: a hand-built one would prove the callback's shape without
    proving `main_window.py` actually installs it.

    Revert: drop the `show_handles=self.canvas.set_handles` keyword from
    `context()`. The default no-op field is used instead, the canvas is
    never touched, and this goes red.
    """
    window.load_path(sample_png)
    context = window.canvas.tool_context()

    context.show_handles(
        Handles(points=((2, 2), (6, 6)), leashes=(((2, 2), (6, 6)),))
    )
    assert window.canvas.handles is not None
    assert window.canvas.handles.points == ((2, 2), (6, 6))

    context.show_handles(None)
    assert window.canvas.handles is None


def test_edit_commit_commits_a_floating_piece_and_deselects(window, sample_png):
    """**A real, rebindable command now** (`edit-commit`), not the raw canvas
    key handling Enter used to be, reused via `self.deselect` rather than a
    second implementation, so it costs two undo steps and labels the second
    one "Deselect" the same way Ctrl+D already does.

    Invoked through `.trigger()` rather than a real keystroke: `.trigger()`
    is what a menu click does too, so this is testing the command itself, not
    keyboard delivery. `Qt.WindowShortcut` firing from a real Return keypress
    is a separate, platform-dependent question with its own test, in
    `test_settings_dialog.py`'s "Bare letters against real focus" section,
    which shows and activates a window the way `WindowShortcut` requires."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    assert window.canvas.tool_is_live is True
    assert window._actions["edit-commit"].isEnabled() is True

    window._actions["edit-commit"].trigger()

    assert window.canvas.tool_is_live is False
    assert window.document.selection is None
    assert window.document.history.undo_description == "Deselect"


def test_edit_commit_is_disabled_with_no_live_tool_and_no_selection(
    window, sample_png
):
    """No live piece and no selection: `edit-commit` is disabled, the same
    way Deselect already is with nothing to clear. A disabled `QAction`'s
    shortcut does not fire in Qt. `.trigger()` bypasses that check by
    design (menus can invoke a disabled-looking row's slot in tests), so the
    enabled state itself, not a triggered no-op, is what this pins."""
    window.load_path(sample_png)
    assert window._actions["edit-commit"].isEnabled() is False


def test_edit_commit_is_enabled_by_a_plain_selection_with_nothing_live(
    window, sample_png
):
    """A fresh Paste with nothing selected first leaves `document.selection`
    at `None` for as long as it floats, so gating `edit-commit` on the
    selection alone would leave it disabled at exactly the moment it exists
    for. This is the other half: an ordinary selection, nothing floating,
    must still enable it: Enter and Ctrl+D should not disagree about when
    there is something to clear."""
    window.load_path(sample_png)
    window.select_all()
    assert window.canvas.tool_is_live is False

    assert window._actions["edit-commit"].isEnabled() is True


def test_deselect_is_enabled_by_a_live_tool_with_no_selection(window, sample_png):
    """**The regression Enter's own wider gate did not close.** A fresh Paste
    with nothing selected first leaves `document.selection` at `None` for as
    long as it floats, and so does a Move or Move Bounds that picked up the
    whole image with nothing selected. Gating Deselect on the selection alone
    left it disabled at exactly the moment `deselect()` (which already
    commits a live tool before clearing) has something to land and clear.
    Qt does not deliver a shortcut to a disabled `QAction`, so Ctrl+D
    silently did nothing here even though the handler was fully capable of
    it: Enter and Ctrl+D must not disagree about when there is something
    to clear."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.deselect()
    assert window.document.selection is None

    window.paste()

    assert window.canvas.tool_is_live is True
    assert window.document.selection is None
    assert window._actions["edit-deselect"].isEnabled() is True


def test_crop_to_selection_is_enabled_by_a_fresh_paste_and_crops_to_it(
    window, sample_png
):
    """Same gap as Deselect's above, on the Image menu: a Paste into an image
    with nothing selected floats with `document.selection` still `None`, so a
    gate on the selection alone left Crop greyed until the user drew one.
    The piece lands as the selection when committed, which the handler does
    first, so the crop has the piece's footprint to cut to."""
    window.load_path(sample_png)
    window.document.selection = Selection.from_rect(Rect(0, 0, 3, 2))
    window.copy()
    window.deselect()

    window.paste()

    assert window.canvas.tool_is_live is True
    assert window.document.selection is None
    action = window._actions["image-crop"]
    assert action.isEnabled() is True

    action.trigger()

    assert window.document.size == Size(3, 2)
    assert window.document.history.undo_description == "Crop to Selection"


# ----------------------------------------------------------------------
# A pending shape, through the real window
# ----------------------------------------------------------------------


def _pending_shape(window, qapp, *, style, button=Qt.LeftButton):
    """Drag a width-1 rectangle from (1, 1) to (6, 4) and leave it pending.

    With a width-1 ring, block cell (0, 0) is outline and (1, 1) is fill.
    """
    window.select_tool("shapes")
    tool = window.canvas.tool
    tool.set_option("shape", "rectangle")
    tool.set_option("style", style)
    tool.set_option("width", 1)
    _drag_on_canvas(window, qapp, button, (1, 1), (6, 4))
    assert window.canvas.tool_is_live is True
    block = window.canvas.floating_block
    assert block is not None
    return block


def _roles(block):
    """The outline value and the fill value a pending block shows."""
    outline, fill = block.pixels[0, 0], block.pixels[1, 1]
    if block.pixels.ndim == 2:
        return int(outline), int(fill)
    return tuple(int(v) for v in outline), tuple(int(v) for v in fill)


def test_enter_lands_a_pending_shape_and_keeps_the_selection(
    window, qapp, sample_png
):
    """Drawing a shape inside a selection is not being finished with the
    region, so Enter lands the shape and leaves the selection alone.

    Revert: set `ShapesTool.deselects_on_commit = True`. A "Deselect" item
    follows the shape and the selection is gone.
    """
    window.load_path(sample_png)
    window.select_all()
    strip = window.palette_panel.strip
    strip.set_selected(1)
    strip.set_secondary(2)
    _pending_shape(window, qapp, style="filled")
    before = len(window.document.history.undo_items())

    window.commit_or_deselect()

    assert window.canvas.tool_is_live is False
    assert window.canvas.floating_block is None
    assert window.document.selection is not None
    assert len(window.document.history.undo_items()) == before + 1
    assert window.document.history.undo_description != "Deselect"


def _ants_march(window, qapp) -> bool:
    """Whether two ant steps change the canvas frame. Nothing else on screen
    animates while a bandless preview floats, so a change is the ants."""
    from tests.test_canvas_widget import render_to_image

    qapp.processEvents()
    before = render_to_image(window.canvas)
    window.canvas._step_ants()
    window.canvas._step_ants()
    qapp.processEvents()
    return render_to_image(window.canvas) != before


@pytest.mark.parametrize("tool_name", ["shapes", "line", "gradient"])
def test_the_committed_ants_keep_marching_through_a_bandless_preview_drag(
    window, qapp, sample_png, tool_name
):
    """At the press, each move and the release, with the preview floating and
    no band of its own. Revert: hide the committed ants whenever a piece
    floats, whether or not a band is up."""
    window.load_path(sample_png)
    window.select_all()
    window.select_tool(tool_name)
    canvas = window.canvas
    canvas.set_zoom_index(ZOOM_STEPS.index(16.0))
    canvas.center_on_image()
    canvas.set_shade_colour(None)

    def at(x, y):
        return QPointF(canvas.mapFromScene(QPointF(x + 0.5, y + 0.5)))

    canvas.mousePressEvent(
        QMouseEvent(QEvent.MouseButtonPress, at(2, 2), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    )
    assert _ants_march(window, qapp), "at the press"
    for point in ((3, 3), (5, 4)):
        canvas.mouseMoveEvent(
            QMouseEvent(QEvent.MouseMove, at(*point), Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        )
        # Gradient writes its pixels into the layer rather than floating them.
        assert (canvas.floating_block is not None) == (tool_name != "gradient")
        assert _ants_march(window, qapp), f"after the move to {point}"
    canvas.mouseReleaseEvent(
        QMouseEvent(QEvent.MouseButtonRelease, at(5, 4), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
    )
    assert canvas.tool_is_live is True
    assert _ants_march(window, qapp), "at the release"


def test_a_lifted_move_piece_still_hides_the_stale_committed_ants(
    window, qapp, sample_png
):
    """A Move piece carries a band that follows it, so the committed ants at
    the old place would disagree with it. Revert: drop both the floating-piece
    and the transform-frame clauses from `_shows_committed_selection` (a Move
    raises both, so either one alone still hides the ants)."""
    window.load_path(sample_png)
    commands.set_selection(window.document, Selection.from_rect(Rect(1, 1, 4, 3)))
    window.select_tool("move")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (2.5, 2.5), (4.5, 3.5))
    assert window.canvas.floating_block is not None
    assert window.canvas.selection_preview is not None
    assert window.canvas._item._shows_committed_selection is False


def test_finish_is_enabled_the_moment_a_real_release_leaves_a_shape_pending(
    window, qapp, sample_png
):
    """Shapes goes live at release rather than at press, so whatever refreshes
    Finish and `edit-commit` has to fire on the release itself. Nothing is
    selected, so a selection cannot be what enables `edit-commit` here.

    Revert: drop the `stroke_finished` emit from the canvas's release path.
    Both stay disabled with a shape on screen.
    """
    window.load_path(sample_png)
    window.select_tool("shapes")
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()

    def at(point):
        return QPointF(canvas.mapFromScene(QPointF(*point)))

    def finish_enabled() -> bool:
        # Fetched fresh each time: `set_tool` recreates the button.
        button = window.options_strip.finish_button
        assert button is not None
        return button.isEnabled()

    canvas.mousePressEvent(
        QMouseEvent(
            QEvent.MouseButtonPress, at((1, 1)), Qt.LeftButton, Qt.LeftButton,
            Qt.NoModifier,
        )
    )
    canvas.mouseMoveEvent(
        QMouseEvent(
            QEvent.MouseMove, at((6, 4)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
        )
    )
    # Mid-drag is an ordinary stroke, not a pending shape.
    assert canvas.tool_is_live is False
    assert finish_enabled() is False
    assert window._actions["edit-commit"].isEnabled() is False

    canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.MouseButtonRelease, at((6, 4)), Qt.LeftButton, Qt.NoButton,
            Qt.NoModifier,
        )
    )

    assert canvas.tool_is_live is True
    assert canvas.floating_block is not None
    assert finish_enabled() is True
    assert window._actions["edit-commit"].isEnabled() is True


def test_a_second_drag_lands_the_pending_shape_and_leaves_its_own_pending(
    window, qapp, sample_png
):
    """A press while a shape is pending is finished work, not a discard.

    Revert: drop the `commit` from `ShapesTool.on_press`'s live branch. The
    first shape is never recorded.
    """
    window.load_path(sample_png)
    window.palette_panel.strip.set_selected(1)
    _pending_shape(window, qapp, style="filled")
    assert not window.document.history.can_undo

    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 0), (2, 2))

    assert len(window.document.history.undo_items()) == 1
    assert window.canvas.tool_is_live is True
    assert (window.document.layers[0].pixels[1:5, 1:7] == 1).all()


def test_a_primary_colour_change_re_derives_a_pending_shape(window, qapp, sample_png):
    """Colour changes reach a pending shape, as option edits do, and replace
    the shown block rather than rewriting it (the canvas caches by identity).

    Revert: latch the colour values at release and build every later
    preview from them. The block keeps the old primary.
    """
    window.load_path(sample_png)
    window.convert_to_truecolour()
    panel = window.colours_panel
    panel.set_primary((10, 20, 30, 255))
    panel.set_secondary((200, 100, 50, 255))
    first = _pending_shape(window, qapp, style="filled")
    assert _roles(first) == ((10, 20, 30, 255), (10, 20, 30, 255))
    items = window.document.history.undo_items()

    panel.set_primary((40, 50, 60, 255))

    shown = window.canvas.floating_block
    assert shown is not first
    assert _roles(shown) == ((40, 50, 60, 255), (40, 50, 60, 255))
    assert window.document.history.undo_items() == items


def test_a_secondary_colour_change_re_derives_a_pending_shape(
    window, qapp, sample_png
):
    """The truecolour secondary, which a right-drag paints with, is a colour
    change like the primary. Set through the public setter, the one the
    eyedropper's secondary pick also goes through.

    Revert: don't connect `colours_panel.secondary_changed`. The block keeps
    the old secondary.
    """
    window.load_path(sample_png)
    window.convert_to_truecolour()
    panel = window.colours_panel
    panel.set_primary((10, 20, 30, 255))
    panel.set_secondary((200, 100, 50, 255))
    first = _pending_shape(window, qapp, style="filled", button=Qt.RightButton)
    assert _roles(first) == ((200, 100, 50, 255), (200, 100, 50, 255))
    items = window.document.history.undo_items()

    panel.set_secondary((70, 80, 90, 255))

    shown = window.canvas.floating_block
    assert shown is not first
    assert _roles(shown) == ((70, 80, 90, 255), (70, 80, 90, 255))
    assert window.document.history.undo_items() == items

    window.commit_or_deselect()
    assert window.canvas.tool_is_live is False
    panel.set_secondary((1, 2, 3, 255))  # nothing pending: must not raise


def test_a_truecolour_secondary_change_recolours_a_live_gradient_and_a_right_drag_line(
    window, qapp, sample_png
):
    """The same seam reaches the other live tools: a gradient's end colour is
    the secondary, and so is a right-drag line's only colour.

    Revert: don't connect `colours_panel.secondary_changed`. Both keep the
    old secondary.
    """
    window.load_path(sample_png)
    window.convert_to_truecolour()
    panel = window.colours_panel
    panel.set_primary((10, 20, 30, 255))
    panel.set_secondary((200, 100, 50, 255))
    layer = window.document.layers[0]
    items = window.document.history.undo_items()

    window.select_tool("gradient")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 0), (7, 0))
    assert window.canvas.tool_is_live is True
    assert (layer.pixels[:, 7] == (200, 100, 50, 255)).all()
    panel.set_secondary((70, 80, 90, 255))
    assert (layer.pixels[:, 7] == (70, 80, 90, 255)).all()
    assert (layer.pixels[:, 0] == (10, 20, 30, 255)).all()
    window.canvas.cancel_stroke()
    assert window.document.history.undo_items() == items

    window.select_tool("line")
    _drag_on_canvas(window, qapp, Qt.RightButton, (0, 2), (7, 2))
    first = window.canvas.floating_block
    assert (first.pixels[first.mask] == (70, 80, 90, 255)).all()
    panel.set_secondary((5, 6, 7, 255))
    shown = window.canvas.floating_block
    assert shown is not first
    assert (shown.pixels[shown.mask] == (5, 6, 7, 255)).all()
    assert window.document.history.undo_items() == items


def test_swap_trades_outline_and_fill_on_a_pending_indexed_shape(
    window, qapp, sample_png
):
    """`X` is the colour change a user reaches for mid-shape. On an indexed
    document it moves two palette entries one after the other, and only the
    second move leaves the pair in its final state.

    Revert: don't connect the palette strip's `secondary` signal. The only
    recompute runs between the two moves, with both roles on one entry.
    """
    window.load_path(sample_png)
    strip = window.palette_panel.strip
    strip.set_selected(1)
    strip.set_secondary(2)
    first = _pending_shape(window, qapp, style="filled_outline")
    assert _roles(first) == (1, 2)

    window._actions["palette-swap"].trigger()

    assert _roles(window.canvas.floating_block) == (2, 1)
    assert not window.document.history.can_undo


def test_swap_trades_outline_and_fill_on_a_pending_truecolour_shape(
    window, qapp, sample_png
):
    """The truecolour half of `X`, which swaps the Colours panel's pair.

    Revert: remove the signal emit in `ColoursPanel.swap`. The block keeps
    the old roles.
    """
    window.load_path(sample_png)
    window.convert_to_truecolour()
    panel = window.colours_panel
    panel.set_primary((10, 20, 30, 255))
    panel.set_secondary((200, 100, 50, 255))
    first = _pending_shape(window, qapp, style="filled_outline")
    assert _roles(first) == ((10, 20, 30, 255), (200, 100, 50, 255))
    items = window.document.history.undo_items()

    window._actions["palette-swap"].trigger()

    assert _roles(window.canvas.floating_block) == (
        (200, 100, 50, 255), (10, 20, 30, 255),
    )
    assert window.document.history.undo_items() == items


def test_a_tools_tab_default_edit_re_derives_a_pending_shape(
    window, qapp, sample_png
):
    """The Settings dialog's Tools tab applies a default to the live tool
    through `set_tool_option_default`, which is an option edit like the
    strip's and has to reach a pending shape the same way.

    Revert: drop the `_tool_options_changed` call from
    `set_tool_option_default`. The option changes but the block keeps the
    width-1 ring, so the fill cell still shows the secondary.
    """
    window.load_path(sample_png)
    strip = window.palette_panel.strip
    strip.set_selected(1)
    strip.set_secondary(2)
    first = _pending_shape(window, qapp, style="filled_outline")
    assert _roles(first) == (1, 2)
    items = window.document.history.undo_items()

    window.set_tool_option_default("shapes", "width", 2)

    shown = window.canvas.floating_block
    assert _roles(shown) == (1, 1), "the fill cell is ring at width 2"
    assert shown is not first
    assert window.canvas.tool_is_live is True
    assert window.document.history.undo_items() == items


def test_another_tools_default_edit_leaves_a_pending_shape_alone(
    window, qapp, sample_png
):
    """A default edit for a tool that exists but is not the one on the canvas
    writes that tool's option only, and neither re-derives nor rewrites the
    pending shape. Line is built first so the edit has an instance to reach.

    Revert: call `_tool_options_changed` whether or not the edited tool is the
    canvas's. The shape's block is rebuilt for an edit it does not own.
    """
    window.load_path(sample_png)
    window.palette_panel.strip.set_selected(1)
    window.select_tool("line")
    line = window.canvas.tool
    first = _pending_shape(window, qapp, style="filled")
    shapes = window.canvas.tool

    window.set_tool_option_default("line", "width", 3)

    assert line.option("width") == 3
    assert shapes.option("width") == 1
    assert window.canvas.floating_block is first

    from daubed.tools.select import COMBINE_OPTION, RectSelectTool

    # Declared by every selection tool, yet shared by all four, so none owns it.
    assert RectSelectTool().find_option(COMBINE_OPTION) is not None
    with pytest.raises(KeyError):
        window.set_tool_option_default("select", COMBINE_OPTION, "subtract")
    assert window.canvas.floating_block is first


def _recolour_entry_one(window, monkeypatch, which):
    """Recolour palette entry 1 to (9, 9, 9, 255) through either command."""
    from daubed.ui.palette_dialogs import RecolourEntriesDialog

    window.palette_panel.strip.set_selected(1)
    if which == "entry":
        monkeypatch.setattr(
            window, "_ask_for_colour", lambda current, title: (9, 9, 9, 255)
        )
        window.recolour_palette_entry()
        return
    monkeypatch.setattr(
        RecolourEntriesDialog, "exec_", lambda self: QDialog.Accepted
    )
    monkeypatch.setattr(
        RecolourEntriesDialog, "changes", lambda self: {1: (9, 9, 9, 255)}
    )
    window.recolour_palette_entries()


@pytest.mark.parametrize("which", ["entry", "entries"])
def test_a_palette_recolour_re_derives_a_pending_indexed_shape(
    window, qapp, sample_png, monkeypatch, which
):
    """An indexed block is drawn through the palette it carries, so a recolour
    that keeps every index still has to rebuild it, or the pending shape shows
    the old colour until something else happens to.

    Refreshed, not committed: the recolour is the only item recorded, and the
    shape stays pending over it.

    Revert: drop the `_tool_options_changed` call from
    `recolour_palette_entry` (or from `recolour_palette_entries`). The block
    still carries the old palette, so its fill reads red.
    """
    window.load_path(sample_png)
    window.palette_panel.strip.set_selected(1)
    first = _pending_shape(window, qapp, style="filled")
    assert tuple(first.palette.entries[first.pixels[1, 1]]) == (255, 0, 0, 255)
    before = len(window.document.history.undo_items())

    _recolour_entry_one(window, monkeypatch, which)

    shown = window.canvas.floating_block
    assert tuple(shown.palette.entries[shown.pixels[1, 1]]) == (9, 9, 9, 255)
    assert _roles(shown) == (1, 1), "indices are untouched"
    assert shown.palette is window.document.palette
    assert shown is not first
    assert window.canvas.tool_is_live is True
    items = window.document.history.undo_items()
    assert len(items) == before + 1
    assert items[-1].field == "palette"


def test_a_double_click_on_a_swatch_recolours_that_entry(window, sample_png, monkeypatch):
    """The help's first recolouring gesture, through the real window: the
    double-clicked swatch is asked about, recoloured, and undone in one step.

    Revert: drop the window's `activated` connection to Recolour Entry.
    """
    from PyQt5.QtCore import QPointF
    from PyQt5.QtGui import QMouseEvent

    window.load_path(sample_png)
    asked = []

    def ask(current, title):
        asked.append((current, title))
        return (9, 9, 9, 255)

    monkeypatch.setattr(window, "_ask_for_colour", ask)
    strip = window.palette_panel.strip
    strip.set_selected(0)
    before = len(window.document.history.undo_items())
    # Found through the strip's own hit test, so a sorted view cannot move it.
    size = strip.swatch_size()
    [where] = [
        QPointF(x, y)
        for y in range(size // 2, strip.rows() * size, size)
        for x in range(size // 2, 16 * size, size)
        if strip.index_at(x, y) == 2
    ]
    kind, left = QMouseEvent.MouseButtonDblClick, Qt.LeftButton
    strip.mouseDoubleClickEvent(QMouseEvent(kind, where, left, left, Qt.NoModifier))

    assert asked == [((0, 255, 0, 255), "Palette entry 2")]
    assert tuple(window.document.palette.entries[2]) == (9, 9, 9, 255)
    assert len(window.document.history.undo_items()) == before + 1
    window.document.history.undo(window.document)
    assert tuple(window.document.palette.entries[2]) == (0, 255, 0, 255)


def test_an_attach_mode_palette_load_re_derives_a_pending_indexed_shape(
    window, qapp, sample_png, tmp_path
):
    """Load Palette in attach mode keeps every index and changes what each
    one means, the same shape as a recolour, so a pending shape has to be
    rebuilt through the new palette rather than keep showing the old one.

    Revert: drop the `_tool_options_changed` call from `_apply_palette`. The
    block still carries the old palette, so its fill reads red.
    """
    pal_path = tmp_path / "attach.pal"
    pal_path.write_text("JASC-PAL\n0100\n3\n0 0 0\n9 9 9\n0 255 0\n")
    window.load_path(sample_png)
    window.palette_panel.strip.set_selected(1)
    first = _pending_shape(window, qapp, style="filled")
    assert tuple(first.palette.entries[first.pixels[1, 1]]) == (255, 0, 0, 255)
    before = len(window.document.history.undo_items())

    assert window.load_palette_path(pal_path, mode="attach") is True

    shown = window.canvas.floating_block
    assert tuple(shown.palette.entries[shown.pixels[1, 1]]) == (9, 9, 9, 255)
    assert _roles(shown) == (1, 1), "indices are untouched"
    assert shown.palette is window.document.palette
    assert window.canvas.tool_is_live is True
    assert len(window.document.history.undo_items()) == before + 1


@pytest.mark.parametrize("which", ["entry", "entries"])
def test_a_palette_recolour_redraws_a_lifted_move_piece_in_the_new_colour(
    window, qapp, sample_png, monkeypatch, which
):
    """A Move piece keeps one `pixels` array for its whole life and was drawn
    through the palette it was lifted under, so a recolour that keeps every
    index left it showing the old colour until it landed (landing writes
    indices, so the landed colour was right). Two things had to change: the
    tool rebases the piece onto the new palette, and the canvas's converted
    buffer stops being served from a cache that never looked at the palette.

    Revert either: drop `MoveTool.options_changed` and the piece's palette
    stays the old one; drop the palette from the floating cache's key and the
    piece is right but the buffer the canvas paints still reads red.
    """
    window.load_path(sample_png)
    original = window.document.layers[0].pixels.copy()
    window.select_all()
    window.select_tool("move")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (4.5, 3.5), (5.5, 3.5))
    lifted = window.canvas.floating_block
    assert lifted is not None and lifted.origin == Point(1, 0)
    row, col = (int(v) for v in np.argwhere(lifted.pixels == 1)[0])
    whole = Rect(0, 0, lifted.pixels.shape[1], lifted.pixels.shape[0])
    window.canvas._item._floating_image(whole, 1)  # the cache holds the old red
    before = len(window.document.history.undo_items())

    _recolour_entry_one(window, monkeypatch, which)

    shown = window.canvas.floating_block
    palette = window.document.palette
    assert shown.palette is palette
    assert tuple(palette.entries[shown.pixels[row, col]]) == (9, 9, 9, 255)
    _image, covered, _step = window.canvas._item._floating_image(whole, 1)
    buffer = window.canvas._item._floating_buffer.array
    assert buffer[row - covered.y, col - covered.x] == palette.lut_premul[1]
    assert np.array_equal(shown.pixels, lifted.pixels), "indices are untouched"
    assert shown.origin == lifted.origin
    assert window.canvas.tool_is_live is True
    items = window.document.history.undo_items()
    assert len(items) == before + 1
    assert items[-1].field == "palette"

    window.commit_or_deselect()

    landed = window.document.layers[0].pixels
    assert np.array_equal(landed[:, 1:], original[:, :-1])


def test_undo_after_landing_a_recoloured_move_piece_takes_the_move_then_the_recolour(
    window, qapp, sample_png, monkeypatch
):
    """The piece stays live through the recolour, so the Move lands after it
    and Ctrl+Z takes it back before the recolour (Enter's Deselect first).
    Revert: land the live tool before `recolour_palette_entry`'s `set_palette`."""
    window.load_path(sample_png)
    original_pixels = window.document.layers[0].pixels.copy()
    original_palette = window.document.palette
    window.select_all()
    window.select_tool("move")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (4.5, 3.5), (5.5, 3.5))
    assert window.canvas.tool_is_live is True
    _recolour_entry_one(window, monkeypatch, "entry")
    recoloured = window.document.palette
    window.commit_or_deselect()
    moved = window.document.layers[0].pixels.copy()
    assert np.array_equal(moved[:, 1:], original_pixels[:, :-1])
    descriptions = [item.description for item in window.document.history.undo_items()]
    assert descriptions[-3:] == ["Recolour Palette", "Move", "Deselect"]

    window.undo()
    window.undo()
    np.testing.assert_array_equal(window.document.layers[0].pixels, original_pixels)
    assert window.document.palette is recoloured

    window.undo()
    assert window.document.palette is original_palette
    np.testing.assert_array_equal(window.document.layers[0].pixels, original_pixels)


def test_an_attach_too_short_for_a_lifted_move_piece_refuses_and_keeps_it_floating(
    window, qapp, tmp_path
):
    """The lift erases the piece from the layer, so a check reading layers
    alone saw only indices <= 10 and let a 16-entry palette attach under a
    piece holding index 200: it drew transparent, and Enter landed an index
    past the palette's end. The piece counts now, and stays live.

    Transparent at 5, not 0, so the erased hole cannot pass for index 0.

    Revert: drop `floating_max_index=` from `_apply_palette`'s
    `consequences_for` call. The attach goes through and returns True.
    """
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(256, dtype=np.uint8)
    entries[:, 3] = 255
    entries[5] = (0, 0, 0, 0)
    pixels = np.full((6, 8), 3, dtype=np.uint8)
    pixels[1, 1] = 200
    pixels[5, 7] = 10
    path = tmp_path / "high.png"
    png_doc.save(
        Document(
            size=Size(8, 6),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="L0")],
            palette=Palette(entries=entries, trns_length=256),
        ),
        path,
    )
    pal_path = tmp_path / "short.pal"
    pal_path.write_text(
        "JASC-PAL\n0100\n16\n" + "".join(f"{i} {i} {i}\n" for i in range(16))
    )
    window.load_path(path)
    commands.set_selection(window.document, Selection.from_rect(Rect(0, 0, 3, 3)))
    window.select_tool("move")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (1.5, 1.5), (2.5, 1.5))
    lifted = window.canvas.floating_block
    assert lifted is not None and int(lifted.pixels.max()) == 200
    assert window.document.max_index_in_use() == 10, "the lift erased index 200"
    palette = window.document.palette
    steps = len(window.document.history.undo_items())

    assert window.load_palette_path(pal_path, mode="attach") is False

    assert "index 200" in window.status_message
    assert "the image or the piece being moved uses" in window.status_message
    assert window.document.palette is palette
    assert len(window.document.history.undo_items()) == steps
    assert window.canvas.tool_is_live is True
    assert window.canvas.floating_block is lifted


def test_the_load_palette_menu_greys_ok_for_a_lifted_piece_and_cancel_keeps_it(
    window, qapp, tmp_path, monkeypatch
):
    """The menu path builds the dialog itself, so it has to hand over the
    piece's highest index. Revert: drop `floating_max_index=` from
    `load_palette`'s `LoadPaletteDialog(...)` call. OK stays enabled."""
    from PyQt5.QtWidgets import QDialogButtonBox

    from daubed.ui.palette_dialogs import LoadPaletteDialog

    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(256, dtype=np.uint8)
    entries[:, 3] = 255
    entries[5] = (0, 0, 0, 0)
    pixels = np.full((6, 8), 3, dtype=np.uint8)
    pixels[1, 1] = 200
    path = tmp_path / "high.png"
    png_doc.save(
        Document(
            size=Size(8, 6),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="L0")],
            palette=Palette(entries=entries, trns_length=256),
        ),
        path,
    )
    pal_path = tmp_path / "short.pal"
    pal_path.write_text(
        "JASC-PAL\n0100\n16\n" + "".join(f"{i} {i} {i}\n" for i in range(16))
    )
    window.load_path(path)
    commands.set_selection(window.document, Selection.from_rect(Rect(0, 0, 3, 3)))
    window.select_tool("move")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (1.5, 1.5), (2.5, 1.5))
    lifted = window.canvas.floating_block
    assert lifted is not None and int(lifted.pixels.max()) == 200
    palette = window.document.palette

    monkeypatch.setattr(
        main_window.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(pal_path), ""),
    )
    shown = []

    def cancel(dialog):
        shown.append(
            (
                dialog._buttons.button(QDialogButtonBox.Ok).isEnabled(),
                dialog._consequence.text(),
            )
        )
        return QDialog.Rejected

    monkeypatch.setattr(LoadPaletteDialog, "exec_", cancel)
    window.load_palette()

    assert len(shown) == 1
    ok_enabled, consequence = shown[0]
    assert ok_enabled is False
    assert "index 200" in consequence
    assert "the image or the piece being moved uses" in consequence
    assert window.document.palette is palette
    assert window.canvas.tool_is_live is True
    assert window.canvas.floating_block is lifted

    window.commit_or_deselect()
    assert window.canvas.tool_is_live is False
    assert window.document.layers[0].pixels[1, 2] == 200


def test_an_attach_with_no_floating_piece_ignores_the_idle_move_tool(
    window, qapp, tmp_path, sample_png
):
    """Guard: with Move selected but nothing lifted, the too-short check is
    the layers' alone, so a palette covering them attaches as before."""
    pal_path = tmp_path / "three.pal"
    pal_path.write_text("JASC-PAL\n0100\n3\n0 0 0\n9 9 9\n0 255 0\n")
    window.load_path(sample_png)
    window.select_tool("move")
    assert window.canvas.tool_is_live is False

    assert window.load_palette_path(pal_path, mode="attach") is True


def test_undo_after_a_recolour_under_a_pending_shape_takes_the_shape_first(
    window, qapp, sample_png, monkeypatch
):
    """Ctrl+Z resolves a live tool before real history, so the recolour is
    never undone under a shape still showing its colours. The Redo that
    brings the shape back builds it through whichever palette is current.

    Revert: land the live tool in `recolour_palette_entry` instead of
    refreshing it. The shape is recorded under the recolour, so the first
    Ctrl+Z undoes the recolour with the shape already in the layer.
    """
    window.load_path(sample_png)
    window.palette_panel.strip.set_selected(1)
    original = window.document.palette
    _pending_shape(window, qapp, style="filled")
    _recolour_entry_one(window, monkeypatch, "entry")
    recoloured = window.document.palette

    window.undo()
    assert window.canvas.tool_is_live is False
    assert window.document.palette is recoloured

    window.undo()
    assert window.document.palette is original

    window.redo()
    assert window.document.palette is recoloured
    window.redo()
    shown = window.canvas.floating_block
    assert window.canvas.tool_is_live is True
    assert shown.palette is recoloured


@pytest.mark.parametrize("tool_name", ["shapes", "gradient"])
def test_hiding_the_layer_under_a_released_live_tool_lands_nothing_on_enter(
    window, qapp, sample_png, tool_name
):
    """Layers > Toggle Visibility while a rectangle is pending or a gradient is
    released: Enter lands nothing, and one Ctrl+Z undoes only the visibility.
    A gradient's live ramp is already in the layer, so it has to come back out.

    The status bar says why nothing landed.

    Revert: drop the `check_commit_to` check from the tool's `commit`. The
    shape or ramp lands in the hidden layer under the visibility item.
    """
    window.load_path(sample_png)
    window.palette_panel.strip.set_selected(1)
    window.palette_panel.strip.set_secondary(2)
    document = window.document
    before = document.layers[0].pixels.copy()
    window.select_tool(tool_name)
    if tool_name == "shapes":
        window.canvas.tool.set_option("style", "filled")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 1), (6, 4))
    assert window.canvas.tool_is_live is True
    if tool_name == "gradient":
        assert not np.array_equal(document.layers[0].pixels, before), "ramp is live"

    window._actions["layer-visibility"].trigger()
    assert document.layers[0].visible is False
    window.commit_or_deselect()

    assert window.canvas.tool_is_live is False
    assert window.status_message == f"Not applied: {document.layers[0].name} is hidden."
    assert np.array_equal(document.layers[0].pixels, before)
    (item,) = document.history.undo_items()
    assert document.history.undo_description == "Layer Visibility"
    window.undo()
    assert document.layers[0].visible is True
    assert np.array_equal(document.layers[0].pixels, before)
    assert not document.history.can_undo


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_shape_change_on_a_released_gradient_leaves_a_refused_layer_alone(
    window, qapp, sample_png, how
):
    """Changing Shape on the strip recomputes a live gradient, which is a write
    into its layer, so it must not run once that layer is locked or hidden.
    Hidden goes through Layers > Toggle Visibility, locked through Layers >
    Toggle Layer Lock.

    Revert: drop the latched-layer guard from the gradient's recompute. The
    radial ramp is written into the refused layer.
    """
    from daubed.core.gradient import SHAPE_RADIAL

    window.load_path(sample_png)
    window.palette_panel.strip.set_selected(1)
    window.palette_panel.strip.set_secondary(2)
    document = window.document
    window.select_tool("gradient")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 1), (6, 4))
    live = document.layers[0].pixels.copy()

    if how == "locked":
        window._actions["layer-lock"].trigger()
        assert document.layers[0].locked is True
    else:
        window._actions["layer-visibility"].trigger()
    field = window.options_strip.fields["shape"]
    field.setCurrentIndex(field.findData(SHAPE_RADIAL))
    assert window.canvas.tool.option("shape") == SHAPE_RADIAL

    assert np.array_equal(document.layers[0].pixels, live)
    assert window.status_message == f"{document.layers[0].name} is {how}."


# ----------------------------------------------------------------------
# Layers > Toggle Layer Lock
# ----------------------------------------------------------------------


def test_toggle_layer_lock_is_one_named_undo_step_each_way(window, sample_png):
    window.load_path(sample_png)
    document = window.document
    layer = document.active_layer
    assert layer.locked is False

    window._actions["layer-lock"].trigger()
    assert layer.locked is True
    assert len(document.history.undo_items()) == 1
    assert document.history.undo_description == "Lock Layer"

    window.undo()
    assert layer.locked is False
    assert not document.history.can_undo

    window._actions["layer-lock"].trigger()
    window._actions["layer-lock"].trigger()
    assert layer.locked is False
    assert document.history.undo_description == "Unlock Layer"
    assert len(document.history.undo_items()) == 2


def test_locking_the_layer_greys_cut_and_erase_selection_at_once(window, sample_png):
    """The model write alone is not enough: the menu has to re-ask whether the
    active layer is writable, or Cut stays live over a layer it would refuse.

    Revert: drop `_after_layer_change()` from `toggle_layer_lock`.
    """
    window.load_path(sample_png)
    window._actions["edit-select-all"].trigger()
    cut = window._actions["edit-cut"]
    erase = window._actions["edit-erase-selection"]
    assert cut.isEnabled() and erase.isEnabled()

    window._actions["layer-lock"].trigger()
    assert not cut.isEnabled()
    assert not erase.isEnabled()

    window.undo()
    assert cut.isEnabled() and erase.isEnabled()


def test_toggle_layer_lock_is_disabled_with_nothing_open(window, sample_png):
    """Revert: drop `"layer-lock"` from `_update_document_actions`' list."""
    action = window._actions["layer-lock"]
    assert not action.isEnabled()
    window.load_path(sample_png)
    assert action.isEnabled()
    window.close_document(0)
    assert not action.isEnabled()


def test_the_menu_lock_shows_on_the_rows_padlock_and_undo_clears_it(window, sample_png):
    from daubed.ui.layers_panel import _LOCKED_ROLE

    window.load_path(sample_png)
    panel = window.layers_panel
    row = panel._row_for(window.document.active_index)

    window._actions["layer-lock"].trigger()
    assert panel.list.item(row).data(_LOCKED_ROLE) is True
    window.undo()
    assert panel.list.item(row).data(_LOCKED_ROLE) is False


def test_the_rows_padlock_greys_cut_through_the_panels_change_signal(window, qapp, sample_png):
    """The panel's own route, end to end: a click on the active row's padlock
    has to reach the window's action gating, not just the model."""
    from daubed.ui.layers_panel import lock_slot

    window.resize(*DEFAULT_WINDOW_SIZE)
    window.show()
    window.load_path(sample_png)
    qapp.processEvents()
    window._actions["edit-select-all"].trigger()
    cut = window._actions["edit-cut"]
    assert cut.isEnabled()

    listing = window.layers_panel.list
    item = listing.item(window.layers_panel._row_for(window.document.active_index))
    rect = listing.visualItemRect(item)
    slot = lock_slot(rect, listing.style(), listing)
    QTest.mouseClick(listing.viewport(), Qt.LeftButton, Qt.NoModifier, slot.center())

    assert window.document.active_layer.locked is True
    assert not cut.isEnabled()
    assert window.document.history.undo_description == "Lock Layer"


def _two_layers_top_locked() -> Document:
    """Two truecolour layers, the top one locked and the bottom one active."""
    layers = []
    for index in range(2):
        pixels = np.full((4, 4, 4), 40 * (index + 1), dtype=np.uint8)
        pixels[:, :, 3] = 255
        layers.append(Layer(pixels=pixels, name=f"L{index}"))
    layers[1].locked = True
    return Document(size=Size(4, 4), kind=PixelKind.RGBA8, layers=layers, active_index=0)


def test_picking_a_locked_row_greys_the_operations_and_an_unlocked_one_restores_them(window):
    """Picking a row edits nothing, so only `active_layer_changed` can carry
    it. Revert: drop that signal's connection to `_after_active_layer_change`."""
    window._adopt_document(_two_layers_top_locked(), None)
    panel = window.layers_panel
    invert = window._operation_actions["invert"]
    assert invert.isEnabled()

    panel.list.setCurrentRow(panel._row_for(1))
    assert window.document.active_index == 1
    assert not invert.isEnabled()
    assert invert.statusTip() == "L1 is locked."

    panel.list.setCurrentRow(panel._row_for(0))
    assert window.document.active_index == 0
    assert invert.isEnabled()


def test_picking_a_locked_row_greys_cut_and_an_unlocked_one_restores_it(window):
    window._adopt_document(_two_layers_top_locked(), None)
    window._actions["edit-select-all"].trigger()
    panel = window.layers_panel
    cut = window._actions["edit-cut"]
    assert cut.isEnabled()

    panel.list.setCurrentRow(panel._row_for(1))
    assert not cut.isEnabled()
    panel.list.setCurrentRow(panel._row_for(0))
    assert cut.isEnabled()


def test_a_frame_op_whose_values_move_onto_a_locked_frame_refuses_with_the_reason(window):
    """The menu asked with the stored values, which miss the lock; the run
    asks again with the dialog's and has to say why it did nothing."""
    layers = []
    for index in range(4):
        pixels = np.full((4, 4, 4), 30 * (index + 1), dtype=np.uint8)
        pixels[:, :, 3] = 255
        layers.append(Layer(pixels=pixels, name=f"F{index}"))
    layers[2].locked = True
    window._adopt_document(
        Document(size=Size(4, 4), kind=PixelKind.RGBA8, layers=layers), None
    )
    assert window._operation_actions["frame_jitter"].isEnabled()
    before = [layer.pixels.copy() for layer in window.document.layers]

    changed = window._apply_operation("frame_jitter", {"dx": 0, "dy": 1, "every": 3})

    assert changed is False
    for layer, original in zip(window.document.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    assert not window.document.history.can_undo
    assert window.status_message == "F2 is locked."
    # The refused values are not kept, so the still-enabled item still runs.
    assert window._operation("frame_jitter").option("every") == 2
    assert window._operation_actions["frame_jitter"].isEnabled()
    assert window._operation("frame_jitter").can_run(window.document).enabled


def test_a_frame_op_stays_offered_when_its_stored_values_reach_a_lock(window):
    """Its dialog is where a value missing the lock gets picked, so greying
    it would leave the user nowhere to pick one. Revert: gate the menu on
    `can_run` rather than `can_open`."""
    layers = []
    for index in range(4):
        pixels = np.full((4, 4, 4), 30 * (index + 1), dtype=np.uint8)
        pixels[:, :, 3] = 255
        layers.append(Layer(pixels=pixels, name=f"F{index}"))
    layers[2].locked = True
    window._operation("frame_jitter").set_option("every", 3)
    window._adopt_document(
        Document(size=Size(4, 4), kind=PixelKind.RGBA8, layers=layers), None
    )
    action = window._operation_actions["frame_jitter"]
    assert action.isEnabled()
    assert action.statusTip() == window._operation("frame_jitter").status_tip


def test_hue_shift_per_frame_greys_when_a_frame_it_writes_is_locked(window):
    """No value of its options misses a frame, so a lock on any frame after
    the first greys it, although the active layer is unlocked. Revert: ask
    `availability` instead of `can_open` in `_update_operation_actions`."""
    layers = []
    for index in range(4):
        pixels = np.full((4, 4, 4), 30 * (index + 1), dtype=np.uint8)
        pixels[:, :, 3] = 255
        layers.append(Layer(pixels=pixels, name=f"F{index}"))
    layers[2].locked = True
    window._adopt_document(
        Document(size=Size(4, 4), kind=PixelKind.RGBA8, layers=layers), None
    )
    assert window.document.active_layer.locked is False
    action = window._operation_actions["frame_hue_shift"]
    assert not action.isEnabled()
    assert action.statusTip() == "F2 is locked."


# ----------------------------------------------------------------------
# Opening an indexed file as truecolour
# ----------------------------------------------------------------------


def _turn_on(window):
    window.set_open_indexed_as_truecolour(True)
    return window


def test_an_indexed_file_opens_indexed_by_default(persistent_window, sample_png):
    """The regression guard on the default. Preserving the file's own mode is
    this program's premise, so truecolour is opted into, never arrived at."""
    assert persistent_window.open_indexed_as_truecolour is False
    persistent_window.load_path(sample_png)
    assert persistent_window.document.kind is PixelKind.INDEX8
    assert persistent_window.document.restore_indexed_on_save is False


def test_an_indexed_file_opens_truecolour_when_the_preference_is_on(
    persistent_window, sample_png
):
    _turn_on(persistent_window).load_path(sample_png)
    document = persistent_window.document

    assert document.kind is PixelKind.RGBA8
    assert document.palette is None
    assert document.former_palette is not None
    assert document.restore_indexed_on_save is True


def test_opening_as_truecolour_leaves_the_document_clean(
    persistent_window, sample_png
):
    """The file on disk is untouched, so a document that has only been opened
    must not present itself as modified."""
    _turn_on(persistent_window).load_path(sample_png)
    assert persistent_window.document.history.is_clean is True
    assert not persistent_window.windowTitle().startswith("*")


def test_opening_as_truecolour_leaves_nothing_to_undo(
    persistent_window, sample_png
):
    """The conversion is part of opening the file, not an edit: left on the
    stack, one Ctrl+Z silently turned the document indexed, which greys the
    Brush's Edge and Blend with nothing saying why."""
    _turn_on(persistent_window).load_path(sample_png)
    document = persistent_window.document
    assert document.history.undo_items() == ()

    persistent_window.undo()
    assert document.kind is PixelKind.RGBA8
    assert document.restore_indexed_on_save is True


def test_the_conversion_is_announced_in_the_status_bar(
    persistent_window, sample_png
):
    _turn_on(persistent_window).load_path(sample_png)
    assert "truecolour" in persistent_window.status_message


def test_a_truecolour_file_is_untouched_by_the_preference(
    persistent_window, tmp_path
):
    """Only colour type 3 is in scope. Greyscale already arrives as RGBA on
    import, and there is nothing to convert in a file that is already RGBA."""
    path = tmp_path / "rgba.png"
    document = Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((3, 4, 4), dtype=np.uint8))],
    )
    png_doc.save(document, path)

    _turn_on(persistent_window).load_path(path)
    assert persistent_window.document.kind is PixelKind.RGBA8
    assert persistent_window.document.restore_indexed_on_save is False
    assert persistent_window.document.history.undo_items() == ()


def test_an_explicit_convert_to_truecolour_does_not_arm_the_writeback(
    persistent_window, sample_png
):
    """Someone who chose the Image menu command asked for a truecolour document
    and must be able to save one, which is why the trigger is a flag rather
    than a condition derived from the palette."""
    persistent_window.load_path(sample_png)
    persistent_window.convert_to_truecolour()

    assert persistent_window.document.kind is PixelKind.RGBA8
    assert persistent_window.document.restore_indexed_on_save is False


def test_saving_an_auto_converted_file_writes_the_indexed_file_back(
    persistent_window, sample_png, tmp_path
):
    """End to end: the preference changes how the image is edited, not what the
    file on disk turns into."""
    before = png_codec.decode(sample_png.read_bytes())
    _turn_on(persistent_window).load_path(sample_png)

    out = tmp_path / "written.png"
    assert persistent_window._write_to(out) is True

    after = png_codec.decode(out.read_bytes())
    assert after.color_type == 3
    assert after.palette == before.palette
    assert np.array_equal(after.pixels, before.pixels)


def test_saving_after_painting_off_palette_reports_the_format_change(
    persistent_window, sample_png, tmp_path
):
    """The warning was invisible before this: `_report_warnings` put it on the
    status bar and the "Saved" message replaced it on the very next line."""
    _turn_on(persistent_window).load_path(sample_png)
    document = persistent_window.document
    document.layers[0].pixels[0, 0] = (7, 9, 11, 255)
    document.layers[0].touch()

    out = tmp_path / "promoted.png"
    assert persistent_window._write_to(out) is True

    assert png_codec.decode(out.read_bytes()).color_type in (2, 6)
    message = persistent_window.status_message
    assert "Saved" in message
    assert "colour type changed" in message


def test_a_save_does_not_repeat_a_warning_from_before_it(
    persistent_window, sample_png, tmp_path
):
    """A load-time warning ("this TIFF has 3 pages") was folded into every
    later "Saved" message, where it reads as something the save did and is
    false of the file just written."""
    persistent_window.load_path(sample_png)
    persistent_window.document.warnings.append("a warning from loading the file")
    out = tmp_path / "again.png"

    for _ in range(2):
        assert persistent_window._write_to(out) is True
        assert persistent_window.status_message == "Saved again.png"


def test_a_repeat_save_restates_a_format_change_that_still_holds(
    persistent_window, sample_png, tmp_path
):
    """The colour-type warning is re-stated rather than appended anew, so the
    list does not grow on the second save; a check by count would go quiet."""
    _turn_on(persistent_window).load_path(sample_png)
    document = persistent_window.document
    document.layers[0].pixels[0, 0] = (7, 9, 11, 255)
    document.layers[0].touch()
    out = tmp_path / "promoted.png"

    for _ in range(2):
        assert persistent_window._write_to(out) is True
        assert "colour type changed" in persistent_window.status_message


def test_saving_a_truecolour_png_with_trns_says_the_transparency_is_dropped(
    persistent_window, tmp_path, monkeypatch
):
    """The tRNS warning is said on load and again on save. It used to reach the
    "Saved" message only by being the last warning in the list."""
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.question", lambda *a, **k: QMessageBox.Save
    )
    pixels = np.random.default_rng(21).integers(0, 256, (3, 3, 3), dtype=np.uint8)
    source = tmp_path / "keyed.png"
    source.write_bytes(png_fixtures.build_png(3, 3, 8, 2, pixels, trns=bytes(6)))
    persistent_window.load_path(source)
    message = png_doc.TRNS_DROPPED_WARNING.format(color_type=2)
    persistent_window.document.warnings.append("a warning from loading the file")

    assert persistent_window._write_to(tmp_path / "out.png") is True
    assert persistent_window.status_message == f"Saved out.png - {message}"


def test_a_multiframe_apng_painted_off_palette_reports_the_format_change_too(
    persistent_window, tmp_path, monkeypatch
):
    """The multi-frame branch used to drop the same chunks and say nothing."""
    from tests import apng_fixtures

    # An animated source always reports recomputed disposal, so this prompts.
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.question", lambda *a, **k: QMessageBox.Save
    )
    rng = np.random.default_rng(90)
    source = tmp_path / "anim.apng"
    source.write_bytes(
        apng_fixtures.build_apng(
            4, 4, 8, 3,
            [{"pixels": rng.integers(0, 16, size=(4, 4), dtype=np.uint8)} for _ in range(2)],
            palette=bytes(rng.integers(0, 256, size=48, dtype=np.uint8)),
            extra_chunks=(("after_plte", "bKGD", bytes([3])),),
        )
    )
    _turn_on(persistent_window).load_path(source)
    document = persistent_window.document
    assert len(document.layers) == 2
    document.layers[0].pixels[0, 0] = (7, 9, 11, 255)
    document.layers[0].touch()

    assert persistent_window._write_to(tmp_path / "x.apng") is True

    message = persistent_window.status_message
    assert "Saved" in message
    assert "colour type changed" in message


def test_an_ordinary_save_still_says_only_that_it_saved(
    persistent_window, sample_png, tmp_path
):
    """The negative control: folding warnings into the Saved message must not
    make every save look like it had something to report."""
    persistent_window.load_path(sample_png)
    out = tmp_path / "plain.png"
    assert persistent_window._write_to(out) is True
    assert persistent_window.status_message == f"Saved {out.name}"


# ----------------------------------------------------------------------
# The per-document override: Image > Save Back as Indexed
# ----------------------------------------------------------------------


def _converted_by_hand(window, path):
    """An indexed file opened with the preference off and then put through
    the explicit Image menu command: `RGBA8` with a `former_palette`, and the
    flag deliberately clear."""
    window.load_path(path)
    window.convert_to_truecolour()
    assert window.document.restore_indexed_on_save is False
    return window.document


def test_clearing_the_flag_makes_an_auto_converted_file_save_as_truecolour(
    persistent_window, sample_png, tmp_path
):
    _turn_on(persistent_window).load_path(sample_png)
    assert persistent_window.document.restore_indexed_on_save is True

    persistent_window.set_save_back_as_indexed(False)

    assert persistent_window.document.restore_indexed_on_save is False
    out = tmp_path / "as-truecolour.png"
    assert persistent_window._write_to(out) is True
    assert png_codec.decode(out.read_bytes()).color_type != 3


def test_arming_the_flag_makes_a_hand_converted_file_save_as_indexed(
    persistent_window, sample_png, tmp_path
):
    """The other direction, and the reason the item is two-way rather than
    clear-only: a document the user converted deliberately can be armed."""
    before = png_codec.decode(sample_png.read_bytes())
    _converted_by_hand(persistent_window, sample_png)

    persistent_window.set_save_back_as_indexed(True)

    out = tmp_path / "back-to-indexed.png"
    assert persistent_window._write_to(out) is True
    after = png_codec.decode(out.read_bytes())
    assert after.color_type == 3
    assert after.bit_depth == before.bit_depth


def test_the_setter_is_a_no_op_where_the_writeback_could_not_happen(
    persistent_window, sample_png, tmp_path
):
    """Its own guard, not the action's enabled state: three shapes where
    there is no palette to go back to."""
    persistent_window.set_save_back_as_indexed(True)  # no document at all
    assert persistent_window.document is None

    persistent_window.load_path(sample_png)  # indexed, preference off
    indexed = persistent_window.document
    assert indexed.kind is PixelKind.INDEX8
    persistent_window.set_save_back_as_indexed(True)
    assert indexed.restore_indexed_on_save is False

    blank = tmp_path / "blank.png"  # truecolour, never indexed
    png_doc.save(
        Document(
            size=Size(4, 3),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=np.zeros((3, 4, 4), dtype=np.uint8))],
        ),
        blank,
    )
    persistent_window.load_path(blank)
    never_indexed = persistent_window.document
    assert never_indexed.former_palette is None
    persistent_window.set_save_back_as_indexed(True)
    assert never_indexed.restore_indexed_on_save is False


def test_both_writeback_status_messages_say_what_the_next_save_will_do(
    persistent_window, sample_png
):
    """Read through `status_message`, never `currentMessage()`: the window
    elides before `showMessage`, so that one reports the window's width."""
    _turn_on(persistent_window).load_path(sample_png)

    persistent_window.set_save_back_as_indexed(False)
    assert persistent_window.status_message == (
        "Save Back as Indexed is off: " + main_window.WRITEBACK_DISARMED_NOTE
    )

    persistent_window.set_save_back_as_indexed(True)
    assert persistent_window.status_message == (
        "Save Back as Indexed is on: " + main_window.WRITEBACK_ARMED_NOTE
    )


def test_the_open_note_and_the_armed_note_are_one_sentence(
    persistent_window, sample_png
):
    """One flag, one description of it. The open-time note is composed from
    the same constant the menu item promises, so the two cannot drift."""
    _turn_on(persistent_window).load_path(sample_png)
    assert persistent_window.status_message == (
        "Opened as truecolour; " + main_window.WRITEBACK_ARMED_NOTE
    )


def test_the_menu_item_unticks_and_reticks_a_4bit_sprite_opened_as_truecolour(
    persistent_window, tmp_path
):
    """Through the real open path and the menu item itself: ticked on open,
    unticked writes truecolour, re-ticked writes the file's own 4-bit indexed
    form back with `PLTE` and `tRNS` byte-identical. Transparent at 5, not 0."""
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[:, 1] = np.arange(16) * 16
    entries[:, 3] = 255
    entries[5, 3] = 0
    pixels = (np.arange(48, dtype=np.uint8).reshape(6, 8) % 16).astype(np.uint8)
    sprite = tmp_path / "sprite4.png"
    png_doc.save(
        Document(
            size=Size(8, 6),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="Background")],
            palette=Palette(entries=entries, trns_length=6),
            save_bit_depth=4,
        ),
        sprite,
    )
    original = png_codec.decode(sprite.read_bytes())
    assert original.bit_depth == 4
    item = persistent_window._actions["palette-save-as-indexed"]

    _turn_on(persistent_window).load_path(sprite)
    assert (item.isEnabled(), item.isChecked()) == (True, True)

    item.trigger()
    assert item.isChecked() is False
    assert persistent_window.status_message.endswith(
        main_window.WRITEBACK_DISARMED_NOTE
    )
    as_truecolour = tmp_path / "off.png"
    assert persistent_window._write_to(as_truecolour) is True
    assert png_codec.decode(as_truecolour.read_bytes()).color_type in (2, 6)

    item.trigger()
    assert item.isChecked() is True
    as_indexed = tmp_path / "on.png"
    assert persistent_window._write_to(as_indexed) is True
    back = png_codec.decode(as_indexed.read_bytes())
    assert (back.color_type, back.bit_depth) == (3, 4)
    assert back.palette == original.palette
    assert back.trns == original.trns
    assert np.array_equal(back.pixels, original.pixels)


def test_an_indexed_second_document_greys_the_item_and_switching_back_reticks_it(
    persistent_window, sample_png, tmp_path
):
    _turn_on(persistent_window).load_path(sample_png)
    armed_index = persistent_window._docset.active_index
    item = persistent_window._actions["palette-save-as-indexed"]
    persistent_window.set_open_indexed_as_truecolour(False)
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    persistent_window.load_path(second)
    assert persistent_window.document.kind is PixelKind.INDEX8

    assert (item.isEnabled(), item.isChecked()) == (False, False)

    persistent_window.activate_document(armed_index)
    assert (item.isEnabled(), item.isChecked()) == (True, True)


def test_a_ticked_item_is_still_ticked_after_a_daub_save_and_reopen(
    persistent_window, sample_png, tmp_path
):
    """Armed by the user on a hand-converted document, so the flag reaching
    the reopened file can only have come through the native format."""
    _converted_by_hand(persistent_window, sample_png)
    item = persistent_window._actions["palette-save-as-indexed"]
    item.trigger()
    assert item.isChecked() is True
    native = tmp_path / "armed.daub"
    assert persistent_window._write_to(native) is True

    assert persistent_window.load_path(native)

    assert persistent_window._path == native
    assert (item.isEnabled(), item.isChecked()) == (True, True)


# ----------------------------------------------------------------------
# The layered native format, and the flatten warning
# ----------------------------------------------------------------------


def _answer_flatten(monkeypatch, answer):
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: answer)
    )


def test_saving_a_layer_stack_to_png_asks_before_flattening_it(
    window, sample_png, tmp_path, monkeypatch
):
    """**The silent loss this format exists to close**, and it was in daubED's
    own save path: nothing said a multi-layer document was about to become one
    layer. The message names the layer count, so the prompt says what is at
    stake rather than asking in the abstract.
    """
    window.load_path(sample_png)
    give_extra_layers(window, count=2)
    seen = {}

    def spy(_parent, _title, text, *args, **kwargs):
        seen["text"] = text
        return QMessageBox.Save

    monkeypatch.setattr(QMessageBox, "question", staticmethod(spy))

    out = tmp_path / "flattened.png"
    assert window._write_to(out) is True
    assert "3 layers" in seen["text"]
    assert len(png_doc.load(out).layers) == 1


def test_cancelling_the_flatten_warning_writes_nothing_at_all(
    window, sample_png, tmp_path, monkeypatch
):
    """Cancel must leave the filesystem untouched, not write and then report a
    failure: the file it would overwrite is the one at risk."""
    window.load_path(sample_png)
    give_extra_layers(window, count=1)
    _answer_flatten(monkeypatch, QMessageBox.Cancel)

    out = tmp_path / "not-written.png"
    assert window._write_to(out) is False
    assert not out.exists()


def test_a_cancelled_save_leaves_the_document_dirty_and_unmoved(
    window, sample_png, tmp_path, monkeypatch
):
    """A document that believes it is saved closes without a prompt, so the
    post-save bookkeeping must not run on a path that never reached disk:
    neither the clean pointer nor the name the window thinks it is editing."""
    window.load_path(sample_png)
    give_extra_layers(window, count=1)
    commands.set_layer_field(window.document, 0, "name", "edited")
    _answer_flatten(monkeypatch, QMessageBox.Cancel)

    assert window._write_to(tmp_path / "cancelled.png") is False
    assert not window.document.history.is_clean
    assert window._path == sample_png
    assert window.document.source.path == str(sample_png)


def test_a_single_layer_png_save_is_not_interrupted_by_a_prompt(
    window, sample_png, tmp_path, monkeypatch
):
    """The negative control. Every save this program has ever done is a
    single-layer one, and making them all ask would be its own defect."""
    window.load_path(sample_png)

    def refuse(*args, **kwargs):
        raise AssertionError("a single-layer PNG save must not ask anything")

    monkeypatch.setattr(QMessageBox, "question", staticmethod(refuse))
    assert window._write_to(tmp_path / "plain.png") is True


def test_saving_a_layer_stack_natively_is_not_interrupted_either(
    window, sample_png, tmp_path, monkeypatch
):
    """Nothing is being flattened, so there is nothing to warn about."""
    window.load_path(sample_png)
    give_extra_layers(window, count=2)

    def refuse(*args, **kwargs):
        raise AssertionError("a native save flattens nothing and must not ask")

    monkeypatch.setattr(QMessageBox, "question", staticmethod(refuse))
    assert window._write_to(tmp_path / "stack.daub") is True


def test_an_opaque_single_layer_bmp_save_is_not_interrupted_either(
    window, tmp_path, monkeypatch
):
    """**The negative control the per-document loss set makes possible.** A
    capability-flags table would answer "can BMP hold alpha" and warn on every
    BMP save; the question the dialog needs answered is what *this* save loses,
    and here it is nothing."""
    window.new_file()

    def refuse(*args, **kwargs):
        raise AssertionError("an opaque single-layer BMP save loses nothing")

    monkeypatch.setattr(QMessageBox, "question", staticmethod(refuse))
    assert window._write_to(tmp_path / "plain.bmp") is True


def test_saving_an_indexed_sprite_to_bmp_names_what_the_format_drops(
    window, sample_png, tmp_path, monkeypatch
):
    """The positive control on the other side: a palette with a transparent
    index and a set of sprite offsets have no BMP slot, and a save that took
    them away in silence is the loss this seam exists to state."""
    window.load_path(sample_png)
    commands.set_offsets(window.document, Point(4, -9))
    seen = {}

    def spy(_parent, _title, text, *args, **kwargs):
        seen["text"] = text
        return QMessageBox.Save

    monkeypatch.setattr(QMessageBox, "question", staticmethod(spy))

    assert window._write_to(tmp_path / "sprite.bmp") is True
    assert bmp_doc.FORMAT_NAME in seen["text"]
    assert bmp_doc.OFFSETS_LOST in seen["text"]
    assert bmp_doc.PALETTE_ALPHA_LOST in seen["text"]


def test_the_flatten_paragraph_names_the_format_being_saved_to(
    window, sample_png, tmp_path, monkeypatch
):
    """It said "PNG cannot hold a layer stack" whatever was being saved,
    because the name was hardcoded in the sentence while the native format
    beside it was parameterised."""
    window.load_path(sample_png)
    give_extra_layers(window, count=2)
    seen = {}

    def spy(_parent, _title, text, *args, **kwargs):
        seen["text"] = text
        return QMessageBox.Save

    monkeypatch.setattr(QMessageBox, "question", staticmethod(spy))

    assert window._write_to(tmp_path / "stack.bmp") is True
    assert f"a {bmp_doc.FORMAT_NAME} cannot hold a layer stack" in seen["text"]
    assert "PNG" not in seen["text"].split("will not carry across")[0]


def test_the_save_header_and_flatten_paragraph_take_an_before_a_vowel(tmp_path):
    """They said "will be saved as a Animated PNG" and "a AVIF image cannot
    hold a layer stack", with the article written into the sentence.

    Revert: put "a {format}" back in `SAVE_LOSSES_HEADER` and `FLATTEN_WARNING`.
    """
    assert main_window.with_article("Animated PNG") == "an Animated PNG"
    assert main_window.with_article("OpenRaster image") == "an OpenRaster image"
    assert main_window.with_article("BMP image") == "a BMP image"

    message = _save_losses_message(_two_layer_rgba_document(), tmp_path / "stack.avif")
    assert message is not None
    assert "will be saved as an AVIF image." in message
    assert "and an AVIF image cannot hold a layer stack" in message
    one_frame = _two_layer_rgba_document()
    one_frame.layers[0].opacity = 0.5
    message = _save_losses_message(one_frame, tmp_path / "clip.apng")
    assert message is not None and "will be saved as an Animated PNG." in message

    # An initialism whose first letter is a consonant said with a vowel sound
    # takes "an"; reverting that branch makes the SVG codec's name "a SVG".
    assert main_window.with_article("SVG drawing") == "an SVG drawing"
    assert main_window.with_article(svg_doc.FORMAT_NAME).startswith("an ")
    assert main_window.with_article("MPEG movie") == "an MPEG movie"
    assert main_window.with_article("Doom picture") == "a Doom picture"

    # Still unhandled: an initialism whose first letter is a vowel said with a
    # consonant sound ("a UDMF"), which the vowel-letter rule calls "an".
    for module in set(formats.CODECS.values()):
        first = module.FORMAT_NAME.split()[0]
        assert not re.fullmatch(r"U[A-Z0-9]+", first), module.FORMAT_NAME


def test_cancelling_a_bmp_loss_warning_writes_nothing_at_all(
    window, sample_png, tmp_path, monkeypatch
):
    window.load_path(sample_png)
    _answer_flatten(monkeypatch, QMessageBox.Cancel)

    out = tmp_path / "not-written.bmp"
    assert window._write_to(out) is False
    assert not out.exists()


# ----------------------------------------------------------------------
# JPEG: the one format whose save-losses prompt is a dedicated dialog, not
# the plain QMessageBox every other format above uses
# ----------------------------------------------------------------------


def _answer_jpeg_quality(monkeypatch, quality):
    def _exec(self):
        self.quality_field.setValue(quality)
        return QDialog.Accepted

    monkeypatch.setattr(JpegSaveDialog, "exec_", _exec)


def test_saving_to_jpeg_always_asks_even_for_a_single_opaque_layer(
    window, tmp_path, monkeypatch
):
    """JPEG's own `losses()` is unconditionally non-empty, unlike BMP's: the
    opaque single-layer negative control BMP gets
    (`test_an_opaque_single_layer_bmp_save_is_not_interrupted_either`) has no
    JPEG counterpart, since there is no document JPEG saves unchanged."""
    window.new_file()
    _answer_jpeg_quality(monkeypatch, jpeg_doc.DEFAULT_QUALITY)

    assert window._write_to(tmp_path / "plain.jpg") is True


def test_cancelling_the_jpeg_dialog_writes_nothing_at_all(
    window, tmp_path, monkeypatch
):
    window.new_file()
    monkeypatch.setattr(JpegSaveDialog, "exec_", lambda self: QDialog.Rejected)

    out = tmp_path / "not-written.jpg"
    assert window._write_to(out) is False
    assert not out.exists()


def test_the_jpeg_dialogs_quality_reaches_the_saved_file(
    window, sample_png, tmp_path, monkeypatch
):
    """The seam `_confirm_save_losses`/`_write_to` exist to close: a slider
    value picked in a dialog is worthless if it never reaches `save_any`."""
    window.load_path(sample_png)
    low = tmp_path / "low.jpg"
    high = tmp_path / "high.jpg"

    _answer_jpeg_quality(monkeypatch, 1)
    assert window._write_to(low) is True

    _answer_jpeg_quality(monkeypatch, 100)
    assert window._write_to(high) is True

    assert high.stat().st_size > low.stat().st_size


def test_a_jpeg_save_keeps_its_own_dialog_title(window, tmp_path, monkeypatch):
    """The dialog is shared with AVIF now, so the title is what tells them
    apart; a JPEG save must not start calling itself anything else."""
    window.new_file()
    seen = {}

    def _exec(self):
        seen["title"] = self.windowTitle()
        return QDialog.Rejected

    monkeypatch.setattr(JpegSaveDialog, "exec_", _exec)

    assert window._write_to(tmp_path / "plain.jpg") is False
    assert seen["title"] == "Save as JPEG"


def _open_one_frame_gif(window, tmp_path):
    """A one-frame GIF with a 40 ms delay and a loop count, opened the way a
    user does."""
    from daubed.core.layer import FrameInfo

    entries = np.array([[10, 10, 10, 255], [0, 0, 0, 0], [200, 20, 20, 255]], dtype=np.uint8)
    built = Document(
        size=Size(3, 2),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.full((2, 3), 2, np.uint8), name="Frame 1", frame=FrameInfo(40))
        ],
        palette=Palette(entries=entries, trns_length=3),
        loop_count=3,
    )
    source = tmp_path / "one.gif"
    gif_doc.save(built, source)
    assert window.load_path(source, report_errors=False) is True
    assert len(window.document.layers) == 1
    return source


def test_a_one_frame_gif_saved_as_jpeg_names_its_timing_beside_the_jpeg_losses(
    window, tmp_path, monkeypatch
):
    """The dialog's one message carries the timing sentence alongside the
    lossy and alpha ones. Revert: drop the `still_timing_loss` call from
    `jpeg_doc.losses`."""
    seen = {}

    def _exec(self):
        seen["text"] = [label.text() for label in self.findChildren(QLabel)]
        return QDialog.Rejected

    monkeypatch.setattr(JpegSaveDialog, "exec_", _exec)
    _open_one_frame_gif(window, tmp_path)

    assert window._write_to(tmp_path / "one.jpg") is False
    message = [text for text in seen["text"] if jpeg_doc.LOSSY_LOST in text]
    assert len(message) == 1
    assert jpeg_doc.ALPHA_LOST in message[0]
    assert message[0].count(png_doc.ANIMATION_DATA_LOST) == 1


# ----------------------------------------------------------------------
# AVIF: JPEG's dialog under its own title, since AVIF is just as
# unconditionally lossy through Pillow and asks only for a quality
# ----------------------------------------------------------------------


def test_saving_to_avif_always_asks_even_for_a_single_opaque_layer(
    window, tmp_path, monkeypatch
):
    """Unlike WebP, which skips the dialog here: no AVIF save is lossless,
    so there is no document it writes unchanged."""
    window.new_file()
    seen = {}

    def _exec(self):
        seen["title"] = self.windowTitle()
        seen["text"] = [label.text() for label in self.findChildren(QLabel)]
        seen["quality"] = self.quality()
        return QDialog.Accepted

    monkeypatch.setattr(JpegSaveDialog, "exec_", _exec)

    out = tmp_path / "plain.avif"
    assert window._write_to(out) is True
    assert out.exists()
    assert seen["title"] == "Save as AVIF"
    assert seen["quality"] == avif_doc.DEFAULT_QUALITY == 100
    assert any(avif_doc.LOSSY_LOST in text for text in seen["text"])


def test_cancelling_the_avif_dialog_writes_nothing_at_all(
    window, tmp_path, monkeypatch
):
    window.new_file()
    monkeypatch.setattr(JpegSaveDialog, "exec_", lambda self: QDialog.Rejected)

    out = tmp_path / "not-written.avif"
    assert window._write_to(out) is False
    assert not out.exists()


def test_the_avif_dialogs_quality_reaches_the_saved_file(
    window, sample_png, tmp_path, monkeypatch
):
    window.load_path(sample_png)
    low = tmp_path / "low.avif"
    high = tmp_path / "high.avif"

    _answer_jpeg_quality(monkeypatch, 1)
    assert window._write_to(low) is True

    _answer_jpeg_quality(monkeypatch, 100)
    assert window._write_to(high) is True

    assert low.read_bytes() != high.read_bytes()


# ----------------------------------------------------------------------
# WebP: like JPEG a dedicated dialog, but only opened when there is
# something to confirm, since `webp_doc.losses()` is document-dependent
# like BMP's rather than unconditional like JPEG's
# ----------------------------------------------------------------------


def _answer_webp(monkeypatch, lossy=False, quality=None):
    def _exec(self):
        if lossy:
            self.lossy_check.setChecked(True)
        if quality is not None:
            self.quality_field.setValue(quality)
        return QDialog.Accepted

    monkeypatch.setattr(WebpSaveDialog, "exec_", _exec)


def test_an_opaque_single_layer_webp_save_is_not_interrupted_either(
    window, tmp_path, monkeypatch
):
    """The same negative control BMP gets: a truecolour single-layer document
    saves lossless WebP bit-exact, so `webp_doc.losses()` is empty and there
    is nothing to confirm."""
    window.new_file()

    def refuse(*args, **kwargs):
        raise AssertionError("an opaque single-layer WebP save loses nothing")

    monkeypatch.setattr(QMessageBox, "question", staticmethod(refuse))
    assert window._write_to(tmp_path / "plain.webp") is True


def test_saving_an_indexed_document_to_webp_asks_via_the_dedicated_dialog(
    window, sample_png, tmp_path, monkeypatch
):
    window.load_path(sample_png)
    _answer_webp(monkeypatch)

    assert window._write_to(tmp_path / "sprite.webp") is True


def test_the_webp_dialog_shows_its_quality_slider_only_while_lossy_is_ticked(
    window, sample_png, tmp_path, monkeypatch
):
    """State, not look: `isHidden`, since a never-shown dialog's children all
    report `isVisible()` False whichever way the checkbox is set."""
    from daubed.io import webp_doc

    seen = {}

    def _exec(self):
        seen["text"] = [label.text() for label in self.findChildren(QLabel)]
        seen["hidden"] = [(self.quality_label.isHidden(), self.quality_field.isHidden())]
        seen["quality"] = self.quality_field.value()
        self.lossy_check.setChecked(True)
        seen["hidden"].append((self.quality_label.isHidden(), self.quality_field.isHidden()))
        self.lossy_check.setChecked(False)
        seen["hidden"].append((self.quality_label.isHidden(), self.quality_field.isHidden()))
        return QDialog.Rejected

    monkeypatch.setattr(WebpSaveDialog, "exec_", _exec)
    window.load_path(sample_png)

    assert window._write_to(tmp_path / "sprite.webp") is False

    assert seen["hidden"] == [(True, True), (False, False), (True, True)]
    assert seen["quality"] == webp_doc.DEFAULT_QUALITY == 95
    assert any(webp_doc.INDEX_LOST in text for text in seen["text"])


def test_cancelling_the_webp_dialog_writes_nothing_at_all(
    window, sample_png, tmp_path, monkeypatch
):
    window.load_path(sample_png)
    monkeypatch.setattr(WebpSaveDialog, "exec_", lambda self: QDialog.Rejected)

    out = tmp_path / "not-written.webp"
    assert window._write_to(out) is False
    assert not out.exists()


def test_the_webp_dialogs_lossless_choice_reaches_the_saved_file(
    window, sample_png, tmp_path, monkeypatch
):
    """The seam `_confirm_save_losses`/`_write_to` exist to close: whether the
    checkbox was ticked is worthless if it never reaches `save_any`.
    Discriminating rather than a bare "it loaded": reverting `_write_to` to
    always pass `{"lossless": True}` regardless of the dialog's checkbox
    leaves this failing, since both files would then come back pixel-equal."""
    from daubed.io import webp_doc

    window.load_path(sample_png)
    lossless_path = tmp_path / "lossless.webp"
    lossy_path = tmp_path / "lossy.webp"

    _answer_webp(monkeypatch, lossy=False)
    assert window._write_to(lossless_path) is True

    _answer_webp(monkeypatch, lossy=True, quality=1)
    assert window._write_to(lossy_path) is True

    reloaded_lossless = webp_doc.load(lossless_path)
    reloaded_lossy = webp_doc.load(lossy_path)
    assert not np.array_equal(
        reloaded_lossless.layers[0].pixels, reloaded_lossy.layers[0].pixels
    )


def _open_webp_animation(window, tmp_path):
    """A three-frame animated WebP from Pillow's own writer, opened the way a
    user does."""
    from tests import webp_fixtures as wf

    source = tmp_path / "clip.webp"
    source.write_bytes(
        wf.pillow_animation(wf.three_changing_frames(), [10, 20, 30], loop=0)
    )
    assert window.load_path(source, report_errors=False) is True
    return source


def test_the_webp_dialogs_animation_checkbox_starts_on_the_documents_default(
    window, tmp_path, monkeypatch
):
    """Ticked for a document carrying animation data, unticked for a plain
    stack, and toggling it rewrites the message between the two wordings."""
    seen = []

    def _exec(self):
        seen.append(
            {
                "offered": not self.animate_check.isHidden(),
                "ticked": self.animate_check.isChecked(),
                "text": self.message_label.text(),
            }
        )
        self.animate_check.toggle()
        seen[-1]["toggled_text"] = self.message_label.text()
        return QDialog.Rejected

    monkeypatch.setattr(WebpSaveDialog, "exec_", _exec)

    _open_webp_animation(window, tmp_path)
    assert window._write_to(tmp_path / "out.webp") is False
    animated = seen[-1]
    assert animated["offered"] and animated["ticked"]
    assert "animation frames" in animated["text"]
    assert "cannot hold a layer stack" in animated["toggled_text"]

    window.new_file()
    window.document.add_layer(
        Layer(pixels=np.zeros((window.document.size.h, window.document.size.w, 4), np.uint8)),
        index=1,
    )
    assert window._write_to(tmp_path / "stack.webp") is False
    plain = seen[-1]
    assert plain["offered"] and not plain["ticked"]
    assert "cannot hold a layer stack" in plain["text"]
    assert "animation frames" in plain["toggled_text"]


def test_the_webp_dialog_does_not_offer_animation_for_a_single_plain_layer(
    window, sample_png, tmp_path, monkeypatch
):
    seen = {}

    def _exec(self):
        seen["offered"] = not self.animate_check.isHidden()
        return QDialog.Rejected

    monkeypatch.setattr(WebpSaveDialog, "exec_", _exec)
    window.load_path(sample_png)

    assert window._write_to(tmp_path / "sprite.webp") is False
    assert seen == {"offered": False}


def test_a_one_frame_gif_saved_as_webp_asks_and_names_its_timing_only_as_a_still(
    window, tmp_path, monkeypatch
):
    """One layer with a delay still carries animation data, so the box is
    offered and starts ticked; unticking it adds the timing sentence and
    ticking it back takes it away."""
    seen = {}

    def _exec(self):
        seen["offered"] = not self.animate_check.isHidden()
        seen["ticked"] = self.animate_check.isChecked()
        seen["ticked_text"] = self.message_label.text()
        self.animate_check.setChecked(False)
        seen["unticked_text"] = self.message_label.text()
        self.animate_check.setChecked(True)
        seen["reticked_text"] = self.message_label.text()
        return QDialog.Rejected

    monkeypatch.setattr(WebpSaveDialog, "exec_", _exec)
    _open_one_frame_gif(window, tmp_path)

    assert window._write_to(tmp_path / "one.webp") is False
    assert seen["offered"] and seen["ticked"]
    assert png_doc.ANIMATION_DATA_LOST not in seen["ticked_text"]
    assert seen["unticked_text"].count(png_doc.ANIMATION_DATA_LOST) == 1
    assert png_doc.ANIMATION_DATA_LOST not in seen["reticked_text"]


@pytest.mark.parametrize("tick", [True, False])
def test_the_webp_dialogs_animation_choice_reaches_the_saved_file(
    window, tmp_path, monkeypatch, tick
):
    """Unticked on an animated document writes one flattened still, ticked
    writes every frame: the choice is worthless unless it reaches `save_any`.
    Hard-coding `animated=True` in the window's WebP branch fails this."""
    from daubed.io import webp_doc

    def _exec(self):
        self.animate_check.setChecked(tick)
        return QDialog.Accepted

    monkeypatch.setattr(WebpSaveDialog, "exec_", _exec)
    _open_webp_animation(window, tmp_path)
    out = tmp_path / "out.webp"

    assert window._write_to(out) is True

    assert len(webp_doc.load(out).layers) == (3 if tick else 1)


def test_a_plain_two_layer_stack_saved_as_webp_at_the_default_reopens_as_its_flatten(
    window, tmp_path, monkeypatch
):
    """No animation data, box left as it opened: one lossless still of the
    composite. Hard-coding `animated=True` in the window's WebP branch writes
    two frames instead."""
    from daubed.core.flatten import flatten_rgba
    from daubed.io import webp_doc

    seen = {}

    def _exec(self):
        seen["ticked"] = self.animate_check.isChecked()
        return QDialog.Accepted

    monkeypatch.setattr(WebpSaveDialog, "exec_", _exec)
    window.new_file()
    document = window.document
    h, w = document.size.h, document.size.w
    document.layers[0].pixels[:] = (200, 30, 30, 255)
    top = np.zeros((h, w, 4), np.uint8)
    top[: h // 2] = (20, 40, 220, 255)
    top[h // 2 :, : w // 2] = (20, 220, 40, 128)
    document.add_layer(Layer(pixels=top), index=1)
    expected = flatten_rgba(document.layers, document.size)
    out = tmp_path / "stack.webp"

    assert window._write_to(out) is True

    assert seen == {"ticked": False}
    reopened = webp_doc.load(out)
    assert len(reopened.layers) == 1
    np.testing.assert_array_equal(reopened.layers[0].pixels, expected)


def test_an_animation_forced_on_a_webp_with_every_layer_hidden_is_refused_not_failed(
    window, tmp_path, monkeypatch
):
    """The default for a plain stack is a still, so the refusal check before
    the dialog passes; ticking the box makes it an animation with no frame,
    which the save refuses in the OK-only box rather than the failure box."""
    refused = []

    def _exec(self):
        self.animate_check.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(WebpSaveDialog, "exec_", _exec)
    monkeypatch.setattr(
        prompts, "show_save_refusal", lambda parent, title, text: refused.append(text)
    )
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda *a, **k: pytest.fail("reported as a failed save")),
    )
    window.new_file()
    document = window.document
    document.add_layer(
        Layer(pixels=np.zeros((document.size.h, document.size.w, 4), np.uint8)),
        index=1,
    )
    for layer in document.layers:
        layer.visible = False
    out = tmp_path / "empty.webp"

    assert window._write_to(out) is False
    assert refused and "hidden" in refused[0]
    assert not out.exists()


def test_a_layer_stack_survives_a_save_and_reopen_through_the_window(
    window, tmp_path
):
    """End to end, which is the sequence the format was asked for: build a
    stack, save it natively, open it again, and the stack is still there.

    Truecolour rather than the indexed sample, because opacity and blend modes
    are exactly what an indexed document is not allowed to carry: indexed
    documents do not blend, and `validate()` refuses one that claims to.
    """
    window.new_file()
    document = window.document
    for n in range(2):
        document.add_layer(
            Layer(
                pixels=np.zeros((document.size.h, document.size.w, 4), np.uint8),
                name=f"Upper {n}",
            ),
            index=n + 1,
        )
    document.layers[2].set_opacity(0.5)
    document.layers[2].set_blend_mode(BlendMode.MULTIPLY)
    document.layers[2].set_name("Glow")
    document.active_index = 1

    out = tmp_path / "sprite.daub"
    assert window._write_to(out) is True
    window.close_file()
    assert window.load_path(out) is True

    assert len(window.document.layers) == 3
    assert window.document.layers[2].opacity == 0.5
    assert window.document.layers[2].blend_mode is BlendMode.MULTIPLY
    assert window.document.layers[2].name == "Glow"
    assert window.document.active_index == 1


def test_reopening_a_native_file_starts_clean_and_titled_after_it(
    window, sample_png, tmp_path
):
    doc_path = tmp_path / "titled.daub"
    window.load_path(sample_png)
    assert window._write_to(doc_path) is True
    window.close_file()
    window.load_path(doc_path)

    assert window.document.history.is_clean
    assert not window.windowTitle().startswith("*")
    assert doc_path.name in window.windowTitle()


def test_opening_an_unreadable_native_file_reports_rather_than_crashing(
    window, tmp_path, monkeypatch
):
    """A malformed file is the same thing to a user whichever layer it failed
    in, and letting it propagate would take down the window over one bad
    file."""
    broken = tmp_path / "broken.daub"
    broken.write_bytes(b"PK\x03\x04 and then nothing that parses")
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.critical", lambda *a, **k: None
    )

    assert window.load_path(broken) is False
    assert window.document is None


def test_the_open_dialog_offers_both_formats():
    """Composed from the codec table rather than written out, so a filter can
    never name a format the program cannot actually open."""
    assert "*.daub" in main_window.OPEN_FILTER
    assert "*.png" in main_window.OPEN_FILTER
    assert "*.daub" in main_window.SAVE_FILTER


def test_the_truecolour_open_preference_leaves_a_native_document_alone(
    persistent_window, sample_png, tmp_path
):
    """**The asymmetry the second preference exists for.** An imported image
    has no recorded editing mode, so choosing one for it is the only option; a
    `.daub` was saved in a mode its author chose, and converting it means the
    next save stores colours where the file stored palette indices. Opt-in.
    """
    persistent_window.load_path(sample_png)
    native = tmp_path / "indexed.daub"
    assert persistent_window._write_to(native) is True
    assert persistent_window.document.kind is PixelKind.INDEX8

    _turn_on(persistent_window).load_path(native)

    assert persistent_window.document.kind is PixelKind.INDEX8
    assert persistent_window.document.restore_indexed_on_save is False


def test_the_same_preference_still_converts_an_imported_png(
    persistent_window, sample_png
):
    """The negative control: exempting native documents must not quietly
    disable the preference for the files it was built for."""
    _turn_on(persistent_window).load_path(sample_png)

    assert persistent_window.document.kind is PixelKind.RGBA8
    assert persistent_window.document.restore_indexed_on_save is True


def test_opting_in_converts_a_native_document_too(
    persistent_window, sample_png, tmp_path
):
    """The other half of the setting: a user who wants one working mode
    everywhere can have it, and gets the truecolour view of the `.daub` too."""
    persistent_window.load_path(sample_png)
    native = tmp_path / "indexed.daub"
    assert persistent_window._write_to(native) is True

    _turn_on(persistent_window)
    persistent_window.set_open_indexed_native_as_truecolour(True)
    persistent_window.load_path(native)

    assert persistent_window.document.kind is PixelKind.RGBA8
    assert persistent_window.document.restore_indexed_on_save is True


def test_the_native_opt_in_does_nothing_while_its_parent_is_off(
    persistent_window, sample_png, tmp_path
):
    """The child preference is read only inside the parent's branch, so it
    cannot convert anything on its own, which is what the dialog's disabled
    state is claiming, checked here rather than only drawn."""
    persistent_window.load_path(sample_png)
    native = tmp_path / "indexed.daub"
    assert persistent_window._write_to(native) is True

    persistent_window.set_open_indexed_as_truecolour(False)
    persistent_window.set_open_indexed_native_as_truecolour(True)
    persistent_window.load_path(native)

    assert persistent_window.document.kind is PixelKind.INDEX8


# ----------------------------------------------------------------------
# The unsaved-changes guard
# ----------------------------------------------------------------------


def _dirty(window):
    """Record an edit so the history stack stops being clean."""
    commands.set_selection(window.document, Selection.from_rect(Rect(1, 1, 2, 2)))
    assert not window.document.history.is_clean


def _float_a_piece(window):
    """Leave the Move tool holding a piece, on an otherwise-clean document.

    The interesting state for the guard: `is_clean` is True and there is still
    content outstanding, because a floating piece has no history item behind
    it.
    """
    commands.set_selection(window.document, Selection.from_rect(Rect(2, 2, 3, 3)))
    window._after_selection_change()
    window.select_tool("move")
    canvas = window.canvas
    context = canvas.tool_context()
    tool = canvas.tool
    canvas._stroking = True
    tool.on_press(context, 3, 3)
    tool.on_move(context, 5, 4)
    canvas._stroking = False
    tool.on_release(context, 5, 4)
    window.document.history.mark_clean()
    assert window.document.history.is_clean
    assert canvas.tool_is_live


@pytest.fixture
def open_dialog(monkeypatch):
    """Records whether the Open dialog was reached, and answers with a path."""

    class Recorder:
        def __init__(self):
            self.calls = 0
            self.answer = ("", "")

        def __call__(self, *args, **kwargs):
            self.calls += 1
            return self.answer

    recorder = Recorder()
    monkeypatch.setattr(main_window.QFileDialog, "getOpenFileName", recorder)
    return recorder


def _accept_new_image(monkeypatch, *, size=Size(8, 6), palette=None, white=False):
    """Answer the New Image dialog without showing it, the same idiom
    `test_editing_window.py`'s `_accept_palette` uses for Load Palette. The
    dialog is still constructed, only never executed: an unanswered modal
    under the offscreen platform aborts the pytest process rather than
    failing a test.
    """
    monkeypatch.setattr(NewImageDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(NewImageDialog, "result_size", lambda self: size)
    monkeypatch.setattr(NewImageDialog, "chosen_palette", lambda self: palette)
    monkeypatch.setattr(NewImageDialog, "white_background", lambda self: white)


def test_new_file_command_creates_an_indexed_document(window, monkeypatch):
    palette = Palette(
        entries=np.array(
            [[10, 20, 30, 255], [40, 50, 60, 255], [0, 0, 0, 0], [70, 80, 90, 255]],
            dtype=np.uint8,
        ),
        trns_length=3,
    )
    _accept_new_image(monkeypatch, size=Size(5, 4), palette=palette)

    window._new_file_command()

    document = window.document
    assert document.kind is PixelKind.INDEX8
    assert document.palette is palette
    assert document.size == Size(5, 4)
    assert (document.layers[0].pixels == 2).all()
    assert window.status_message == "New 5x4 indexed image."


def test_new_file_command_cancelled_opens_nothing(window, monkeypatch):
    monkeypatch.setattr(NewImageDialog, "exec_", lambda self: QDialog.Rejected)
    window._new_file_command()
    assert len(window._docset) == 0


def _record_new_image_dialogs(monkeypatch) -> list:
    """Each New dialog's seed as `(size, white, indexed)`, cancelled unshown."""
    constructed = []
    real_init = NewImageDialog.__init__

    def recording(self, size, white, document_set=None, parent=None, *, indexed=False):
        constructed.append((size, white, indexed))
        real_init(self, size, white, document_set, parent, indexed=indexed)

    monkeypatch.setattr(NewImageDialog, "__init__", recording)
    monkeypatch.setattr(NewImageDialog, "exec_", lambda self: QDialog.Rejected)
    return constructed


def test_new_skips_its_dialog_when_the_last_answer_was_truecolour(
    persistent_window, settings, monkeypatch
):
    def refuse(*args, **kwargs):
        raise AssertionError("the New dialog was built with the skip preference on")

    settings.new_image_skip_dialog = True
    settings.last_new_image = settings_module.NewImageAnswer((12, 10), False, False)
    monkeypatch.setattr("daubed.ui.new_image_dialog.NewImageDialog", refuse)

    persistent_window._new_file_command()

    document = persistent_window.document
    assert document.kind is PixelKind.RGBA8
    assert document.size == Size(12, 10)
    assert (document.layers[0].pixels[..., 3] == 0).all(), "not filled with white"


def test_an_indexed_last_answer_opens_the_new_dialog_pre_filled(
    persistent_window, settings, monkeypatch
):
    """A palette is never remembered, so an indexed answer cannot be replayed."""
    settings.new_image_skip_dialog = True
    settings.last_new_image = settings_module.NewImageAnswer((12, 10), False, True)
    constructed = _record_new_image_dialogs(monkeypatch)

    persistent_window._new_file_command()

    assert constructed == [(Size(12, 10), False, True)]
    assert len(persistent_window._docset) == 0


def test_with_no_last_answer_the_skip_preference_opens_the_dialog_on_the_seed(
    persistent_window, settings, monkeypatch
):
    settings.new_image_skip_dialog = True
    settings.new_image_size = (40, 30)
    constructed = _record_new_image_dialogs(monkeypatch)

    persistent_window._new_file_command()

    assert constructed == [(Size(40, 30), True, False)]


def test_with_the_skip_preference_off_new_opens_on_the_seed_not_the_last_answer(
    persistent_window, settings, monkeypatch
):
    settings.new_image_size = (40, 30)
    settings.last_new_image = settings_module.NewImageAnswer((12, 10), False, False)
    constructed = _record_new_image_dialogs(monkeypatch)

    persistent_window._new_file_command()

    assert constructed == [(Size(40, 30), True, False)]


@pytest.mark.parametrize("indexed", [False, True])
def test_open_on_last_opens_the_new_dialog_on_the_last_answer(
    persistent_window, settings, monkeypatch, indexed
):
    settings.new_image_open_on_last = True
    settings.new_image_size = (40, 30)
    settings.last_new_image = settings_module.NewImageAnswer((12, 10), False, indexed)
    constructed = _record_new_image_dialogs(monkeypatch)

    persistent_window._new_file_command()

    assert constructed == [(Size(12, 10), False, indexed)]


def test_skip_wins_over_open_on_last_for_a_truecolour_answer(
    persistent_window, settings, monkeypatch
):
    settings.new_image_skip_dialog = True
    settings.new_image_open_on_last = True
    settings.last_new_image = settings_module.NewImageAnswer((12, 10), False, False)
    constructed = _record_new_image_dialogs(monkeypatch)

    persistent_window._new_file_command()

    assert constructed == []
    assert persistent_window.document.size == Size(12, 10)


def test_open_on_last_with_no_last_answer_opens_on_the_seed(
    persistent_window, settings, monkeypatch
):
    settings.new_image_open_on_last = True
    settings.new_image_size = (40, 30)
    constructed = _record_new_image_dialogs(monkeypatch)

    persistent_window._new_file_command()

    assert constructed == [(Size(40, 30), True, False)]


@pytest.mark.parametrize("indexed", [False, True])
def test_an_accepted_new_dialog_records_its_answer_but_not_the_preferences_seed(
    persistent_window, settings, monkeypatch, indexed
):
    """The Preferences size and fill are the seed the dialog opens on; an
    answer given in the dialog is per-image and must never overwrite them."""
    palette = Palette(
        entries=np.array([[0, 0, 0, 0], [255, 255, 255, 255]], dtype=np.uint8),
        trns_length=1,
    )
    _accept_new_image(
        monkeypatch, size=Size(12, 10), palette=palette if indexed else None
    )

    persistent_window._new_file_command()

    backend = settings.backend
    for key in (
        settings_module.KEY_NEW_IMAGE_WIDTH,
        settings_module.KEY_NEW_IMAGE_HEIGHT,
        settings_module.KEY_NEW_IMAGE_WHITE_BACKGROUND,
    ):
        assert not backend.contains(key), f"{key} was written"
    assert settings.last_new_image == settings_module.NewImageAnswer(
        (12, 10), False, indexed
    )


def test_new_never_asks_with_a_clean_document_open(
    window, sample_png, prompt, monkeypatch
):
    _accept_new_image(monkeypatch)
    window.load_path(sample_png)
    window._new_file_command()
    assert prompt.calls == 0
    assert window.document is not None


def test_new_on_a_dirty_document_does_not_ask_and_keeps_it_open(
    window, sample_png, prompt, monkeypatch
):
    """Inverts what this test checked before New became additive (it used to be named
    `test_new_on_a_dirty_document_asks_once`): New used to discard the open
    document and had to ask first if it was dirty. It is additive now, so
    there is nothing to discard and nothing to ask about - the semantics
    moved, this guard did not break.
    """
    _accept_new_image(monkeypatch)
    window.load_path(sample_png)
    _dirty(window)
    first = window.document
    window._new_file_command()
    assert prompt.calls == 0
    assert len(window._docset) == 2
    assert window._docset[0].document is first, "the dirty original stayed open"


def test_new_commits_a_live_tool_on_the_document_it_leaves_behind(
    window, sample_png, monkeypatch
):
    """Not one of the two named controls for additive opening, but a gap it
    opens and must not ship exposed: `_may_discard` used to guarantee a live
    tool was committed, or discarded with the user's consent, before
    `_adopt_document` replaced the window's document. The additive callers no
    longer call `_may_discard` at all, so `_adopt_document` has to guarantee
    this itself now - `commit_tool()` runs before `canvas.set_document` swaps
    the canvas to the incoming document, landing whatever the outgoing tool
    was holding as a real undo item rather than losing it to `cancel_stroke`.
    """
    _accept_new_image(monkeypatch)
    window.load_path(sample_png)
    _float_a_piece(window)
    first = window.document
    steps = len(first.history.undo_items())

    window._new_file_command()

    assert len(first.history.undo_items()) == steps + 1, (
        "the floating piece landed as an undo item instead of vanishing"
    )
    assert len(window._docset) == 2


def test_ctrl_n_opens_new_on_the_preferences_seed_and_accepting_it_unchanged_builds_that(
    window, monkeypatch
):
    """Only `exec_` is patched, so the dialog's real widgets answer: the seed
    reaches them through the real `Ctrl+N` shortcut, and accepting unchanged
    builds a white truecolour image at that size."""
    width, height = window.new_image_size
    assert window.new_image_white_background is True
    monkeypatch.setattr(NewImageDialog, "exec_", lambda self: QDialog.Accepted)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)
    assert window._actions["file-new"].text() == "&New..."

    QTest.keyClick(window.canvas, Qt.Key_N, Qt.ControlModifier)

    document = window.document
    assert document is not None
    assert document.kind is PixelKind.RGBA8
    assert document.size == Size(width, height)
    assert (document.layers[0].pixels == 255).all()
    assert window.status_message == f"New {width}x{height} image."


def test_an_accepted_indexed_new_shows_its_palette_and_paints_indices(
    window, monkeypatch
):
    palette = Palette(
        entries=np.array(
            [[10, 20, 30, 255], [40, 50, 60, 255], [0, 0, 0, 0], [70, 80, 90, 255]],
            dtype=np.uint8,
        ),
        trns_length=3,
    )
    _accept_new_image(monkeypatch, size=Size(5, 4), palette=palette)
    window._new_file_command()
    assert window.palette_panel.strip._palette is palette

    window.palette_panel.strip.set_selected(3)
    window.select_tool("pencil")
    canvas = window.canvas
    context = canvas.tool_context()
    canvas._stroking = True
    canvas.tool.on_press(context, 1, 1)
    canvas._stroking = False
    canvas.tool.on_release(context, 1, 1)

    pixels = window.document.layers[0].pixels
    assert pixels.dtype == np.uint8 and pixels.ndim == 2
    assert pixels[1, 1] == 3
    assert pixels[0, 0] == 2


def test_a_new_image_on_a_fully_opaque_palette_greys_add_layer(window, monkeypatch):
    opaque = Palette(
        entries=np.array([[10, 20, 30, 255], [40, 50, 60, 255]], dtype=np.uint8),
        trns_length=None,
    )
    _accept_new_image(monkeypatch, palette=opaque)

    window._new_file_command()

    assert window.document.kind is PixelKind.INDEX8
    assert window._actions["layer-add"].isEnabled() is False


def test_a_white_new_image_on_a_palette_with_no_white_says_so_on_the_status_bar(
    window, monkeypatch
):
    """The dialog's warning comes from the same `blank_fill_index` call, and
    the window repeats it after the "New" message rather than being
    overwritten by it."""
    no_white = Palette(
        entries=np.array(
            [[10, 20, 30, 255], [40, 50, 60, 255], [0, 0, 0, 0]], dtype=np.uint8
        ),
        trns_length=3,
    )
    _accept_new_image(monkeypatch, palette=no_white, white=True)

    window._new_file_command()

    assert (window.document.layers[0].pixels == 2).all()
    assert window.status_message == (
        "This palette has no white entry, so the background is the "
        "transparent index 2 instead."
    )


def test_a_cancelled_new_changes_nothing_already_open(window, sample_png, monkeypatch):
    """Only `exec_` is patched, so the dialog's real accessors would answer
    if anything went on to read them."""
    monkeypatch.setattr(NewImageDialog, "exec_", lambda self: QDialog.Rejected)
    window.load_path(sample_png)
    entry = window._docset.active
    steps = len(entry.document.history.undo_items())

    window._new_file_command()

    assert len(window._docset) == 1
    assert window._docset.active is entry
    assert len(entry.document.history.undo_items()) == steps
    assert window.windowTitle() == "sample.png - daubED"


def test_new_in_one_click_replays_the_last_accepted_answer_and_survives_a_restart(
    qapp, tmp_path, monkeypatch
):
    """Accept a truecolour New at an odd size with no fill, tick the
    preference, and New builds that with no dialog, in this window and in
    the next one over the same ini. A same-process QSettings cannot catch a
    string-to-bool read; the ini string-form tests in `tests/test_settings.py`
    cover that, and this pins the window wiring only."""
    from PyQt5.QtCore import QSettings

    from tests.qt_teardown import dispose

    ini = str(tmp_path / "daubED.ini")
    first = MainWindow(settings=WindowSettings(QSettings(ini, QSettings.IniFormat)))
    try:
        _accept_new_image(monkeypatch, size=Size(13, 7), white=False)
        first._new_file_command()
        first.set_new_image_skip_dialog(True)

        def refuse(*args, **kwargs):
            raise AssertionError("the New dialog was built with the skip preference on")

        monkeypatch.setattr("daubed.ui.new_image_dialog.NewImageDialog", refuse)
        first._new_file_command()
        assert len(first._docset) == 2
        assert first.document.size == Size(13, 7)
        assert not first.document.layers[0].pixels.any()
        first._settings.backend.sync()
    finally:
        first.close()
        dispose(qapp, first)

    second = MainWindow(settings=WindowSettings(QSettings(ini, QSettings.IniFormat)))
    try:
        second._new_file_command()
        assert second.document.size == Size(13, 7)
        assert not second.document.layers[0].pixels.any()
    finally:
        second.close()
        dispose(qapp, second)


def test_an_untitled_document_is_named_untitled_in_the_prompt(window, prompt):
    """`_refresh_title`'s own fallback, so the prompt and the title bar cannot
    name the same document two different things."""
    window.new_file()
    _dirty(window)
    window._close_file_command()
    assert prompt.names == ["Untitled"]


def test_cancel_leaves_the_document_untouched(window, sample_png, prompt):
    """Cancel means put me back: neither the document nor its path may move.

    Close is the only slot left here. This used to be parametrized over
    `_new_file_command`, `_close_file_command` and `_open_recent_command`
    together, but New and Open Recent became additive: neither
    discards anything any more, so neither prompts, and Cancel is not
    reachable through either. Their assertions move to
    `test_new_on_a_dirty_document_does_not_ask_and_keeps_it_open` and
    `test_open_recent_never_asks_with_a_dirty_document_open` below, inverted
    to `prompt.calls == 0` - the semantics moved, not this guard.
    """
    window.load_path(sample_png)
    _dirty(window)
    document, path = window.document, window._path
    prompt.answer = main_window.prompts.Decision.CANCEL

    window._close_file_command()

    assert prompt.calls == 1
    assert window.document is document
    assert window._path == path


def test_discard_proceeds_with_the_action(window, sample_png, prompt):
    window.load_path(sample_png)
    _dirty(window)
    prompt.answer = main_window.prompts.Decision.DISCARD
    window._close_file_command()
    assert window.document is None


def test_open_always_reaches_the_dialog_even_when_dirty(
    window, sample_png, prompt, open_dialog
):
    """Replaces `test_open_asks_before_it_raises_the_file_dialog` and
    `test_open_reaches_the_file_dialog_once_the_guard_is_satisfied`: Open
    used to guard the dialog behind `_may_discard` and only reach it once
    that guard was satisfied. Open is additive now, so there is nothing left
    to guard and the dialog is reached unconditionally - the semantics
    moved, not this guard.
    """
    window.load_path(sample_png)
    _dirty(window)
    window._open_file_command()
    assert prompt.calls == 0
    assert open_dialog.calls == 1


def test_open_recent_never_asks_with_a_dirty_document_open(
    window, sample_png, tmp_path, prompt
):
    """Open Recent's half of the semantics move covered above for New:
    additive now, so a dirty original stays open and nothing prompts."""
    window.load_path(sample_png)
    _dirty(window)
    first = window.document
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())

    window._open_recent_command(second)

    assert prompt.calls == 0
    assert len(window._docset) == 2
    assert window._docset[0].document is first, "the dirty original stayed open"


def test_load_path_twice_on_the_same_file_opens_two_independent_copies(
    window, sample_png
):
    """Inverts `test_load_path_twice_on_the_same_file_activates_rather_than_
    duplicates` from before this decision, 2026-08-30: additive opening originally
    reactivated an already-open path instead of loading a second copy, to
    avoid two `Document`s backed by one file. The user's call was to accept
    that risk deliberately, in exchange for being able to open several
    independent copies of the same file - the semantics moved, this guard
    did not break.
    """
    window.load_path(sample_png)
    first_entry = window._docset.active

    window.load_path(sample_png)

    assert len(window._docset) == 2
    second_entry = window._docset.active
    assert second_entry is not first_entry
    assert second_entry.document is not first_entry.document
    assert second_entry.path == first_entry.path == sample_png


def test_with_the_reopen_preference_on_a_second_load_path_reactivates(
    persistent_window, sample_png
):
    """The gate: with `reopen_activates_existing` on, a repeat `load_path`
    reuses the open entry instead of loading a second copy, and still
    reports success because the file is open."""
    persistent_window.set_reopen_activates_existing(True)
    persistent_window.load_path(sample_png)
    first_entry = persistent_window._docset.active

    assert persistent_window.load_path(sample_png) is True

    assert len(persistent_window._docset) == 1
    assert persistent_window._docset.active is first_entry


def test_the_reopen_preference_matches_a_relative_path_to_an_absolute_one(
    persistent_window, sample_png, monkeypatch
):
    """A command-line path is often relative while a file dialog's is
    absolute. Both name one file, so the gate must treat them as the same."""
    persistent_window.set_reopen_activates_existing(True)
    persistent_window.load_path(sample_png.resolve())
    monkeypatch.chdir(sample_png.parent)

    persistent_window.load_path(Path(sample_png.name))

    assert len(persistent_window._docset) == 1


def test_the_reopen_preference_activates_the_earliest_copy_and_bumps_recent(
    persistent_window, sample_png, tmp_path
):
    """Copies opened before the preference was turned on stay open; the
    next reopen switches to the first of them, and counts as an open for
    the Recent Files order."""
    persistent_window.load_path(sample_png)
    first_entry = persistent_window._docset.active
    persistent_window.load_path(sample_png)
    other = tmp_path / "other.png"
    png_doc.save(_indexed_document(), other)
    persistent_window.load_path(other)
    persistent_window.set_reopen_activates_existing(True)

    persistent_window.load_path(sample_png)

    assert len(persistent_window._docset) == 3
    assert persistent_window._docset.active is first_entry
    assert Path(persistent_window._settings.recent_files()[0]).resolve() == (
        sample_png.resolve()
    )


def test_the_reopen_preference_holds_for_a_drop_and_for_open_recent(
    persistent_window, sample_png, tmp_path, drop_destination_prompt
):
    """Both routes funnel through `load_path`, so with the preference on
    neither adds a second copy of a file that is already open."""
    persistent_window.set_reopen_activates_existing(True)
    persistent_window.load_path(sample_png)
    first_entry = persistent_window._docset.active
    other = tmp_path / "other.png"
    png_doc.save(_indexed_document(), other)
    persistent_window.load_path(other)
    drop_destination_prompt.answer = prompts.Destination.OPEN

    persistent_window._handle_dropped_files([sample_png])
    assert len(persistent_window._docset) == 2
    assert persistent_window._docset.active is first_entry

    persistent_window.activate_document(1)
    persistent_window._open_recent_command(sample_png)
    assert len(persistent_window._docset) == 2
    assert persistent_window._docset.active is first_entry


def test_open_recent_still_binds_its_own_path(window, sample_png, tmp_path, settings):
    """The recent entries are built in a loop, so the `target=path` default
    argument is what stops late binding making every entry open the last one.
    Rebuilt here through the real menu rather than asserted on the lambda."""
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    win = MainWindow(settings=settings)
    try:
        win.load_path(sample_png)
        win.load_path(second)
        win._rebuild_recent_menu()
        actions = [
            a for a in win._recent_menu.actions()
            if a.isEnabled() and not a.isSeparator() and a is not win._clear_recent_action
        ]
        assert [a.text() for a in actions] == ["second.png", "sample.png"]
        actions[1].trigger()
        assert win._path == sample_png
    finally:
        win.close()
        win.deleteLater()


def test_save_writes_the_document_then_proceeds(window, sample_png, prompt):
    window.load_path(sample_png)
    _dirty(window)
    prompt.answer = main_window.prompts.Decision.SAVE
    window._close_file_command()
    assert window.document is None
    assert png_doc.load(sample_png) is not None


def test_a_failed_save_aborts_the_action_and_keeps_the_document(
    window, sample_png, prompt, monkeypatch
):
    """A write that never reached disk must not be treated as permission to
    throw the document away."""
    window.load_path(sample_png)
    _dirty(window)
    monkeypatch.setattr(
        png_doc, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("nope"))
    )
    monkeypatch.setattr("PyQt5.QtWidgets.QMessageBox.critical", lambda *a, **k: None)
    prompt.answer = main_window.prompts.Decision.SAVE

    window._close_file_command()

    assert window.document is not None
    assert not window.document.history.is_clean


def test_save_on_an_untitled_document_falls_through_to_save_as(
    window, tmp_path, prompt, monkeypatch
):
    window.new_file()
    _dirty(window)
    target = tmp_path / "untitled.png"
    monkeypatch.setattr(
        main_window,
        "ask_save_image_path",
        lambda *a, **k: (str(target), "PNG image (*.png)"),
    )
    prompt.answer = main_window.prompts.Decision.SAVE

    window._close_file_command()

    assert target.exists()
    assert window.document is None


def test_a_cancelled_save_as_aborts_the_action(window, tmp_path, prompt, monkeypatch):
    window.new_file()
    _dirty(window)
    monkeypatch.setattr(
        main_window, "ask_save_image_path", lambda *a, **k: ("", "")
    )
    prompt.answer = main_window.prompts.Decision.SAVE

    window._close_file_command()

    assert window.document is not None


def test_a_live_tool_prompts_even_though_the_history_is_clean(
    window, sample_png, prompt
):
    """A floating piece has no history item, so a guard reading `is_clean`
    alone would call this document saved and drop the piece silently."""
    window.load_path(sample_png)
    _float_a_piece(window)
    window._close_file_command()
    assert prompt.calls == 1


def test_cancel_leaves_a_floating_piece_still_floating(window, sample_png, prompt):
    """Nothing may be mutated on the way to refusing: Cancel is not a commit."""
    window.load_path(sample_png)
    _float_a_piece(window)
    prompt.answer = main_window.prompts.Decision.CANCEL

    window._close_file_command()

    assert window.canvas.tool_is_live
    assert window.document is not None


def test_save_lands_a_floating_piece_before_writing(window, sample_png, prompt):
    """Commit first, or the piece the user is holding is not in the pixels
    that reach the file."""
    window.load_path(sample_png)
    _float_a_piece(window)
    prompt.answer = main_window.prompts.Decision.SAVE

    window._close_file_command()

    assert png_doc.load(sample_png).layers[0].pixels[2:5, 2:5].any()
    assert window.document is None


# ----------------------------------------------------------------------
# Save All
# ----------------------------------------------------------------------


def _dirty_pixels(window):
    """A real pixel edit on the active document, recorded through the
    history stack, the way a tool leaves one: unlike `_dirty` (a selection
    change only, which a save does not write anywhere), this one's bytes
    differ on disk once the document is saved. `% 3` keeps the new index
    inside `_indexed_document`'s own three-entry palette, so this is also
    safe to use on the indexed sample fixtures without provoking an
    unrelated colour-type promotion.
    """
    document = window.document
    index = document.active_index
    layer = document.active_layer
    before = layer.clone_content()
    layer.pixels[0, 0] = (layer.pixels[0, 0].astype(int) + 1) % 3
    layer.touch()
    commands.record_snapshot(document, before, index, description="Test Edit")
    assert not document.history.is_clean


def test_save_all_saves_every_dirty_entry_and_skips_the_clean_one(
    window, sample_png, tmp_path
):
    second = tmp_path / "second.png"
    third = tmp_path / "third.png"
    second.write_bytes(sample_png.read_bytes())
    third.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.load_path(second)
    window.load_path(third)
    window.activate_document(0)
    _dirty_pixels(window)
    window.activate_document(1)
    _dirty_pixels(window)
    window.activate_document(2)
    clean_bytes_before = third.read_bytes()

    window.save_all()

    assert png_doc.load(sample_png).layers[0].pixels[0, 0] == 1
    assert png_doc.load(second).layers[0].pixels[0, 0] == 1
    assert third.read_bytes() == clean_bytes_before
    for entry in window._docset:
        assert entry.document.history.is_clean


def test_save_all_lands_a_floating_piece_before_writing(window, sample_png, tmp_path):
    """**The positive control**, modelled on
    `test_save_lands_a_floating_piece_before_writing`. Without the up-front
    commit, the entry holding the live piece is already active by the time
    its own turn in the loop comes round, and `activate_document`'s no-op
    guard skips its internal commit for an entry that is already active: the
    loop would write this document's pixels without the floating piece, mark
    it clean, and report it saved.
    """
    window.load_path(sample_png)
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(second)
    _dirty_pixels(window)
    window.activate_document(0)
    _float_a_piece(window)
    assert window.canvas.tool_is_live

    window.save_all()

    assert png_doc.load(sample_png).layers[0].pixels[2:5, 2:5].any()


def test_save_all_restores_the_originally_active_document(
    window, sample_png, tmp_path
):
    second = tmp_path / "second.png"
    third = tmp_path / "third.png"
    second.write_bytes(sample_png.read_bytes())
    third.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.load_path(second)
    window.load_path(third)
    window.activate_document(0)
    _dirty_pixels(window)
    window.activate_document(1)
    _dirty_pixels(window)
    window.activate_document(2)

    window.save_all()

    assert window._docset.active_index == 2


def test_save_all_restores_the_active_document_even_when_every_save_is_refused(
    window, monkeypatch
):
    """The other half of the same control: the restore has to run on every
    path, including the one where nothing landed."""
    window.new_file()
    _dirty_pixels(window)
    window.new_file()
    _dirty_pixels(window)
    window.activate_document(0)
    monkeypatch.setattr(
        main_window, "ask_save_image_path", lambda *a, **k: ("", "")
    )

    window.save_all()

    assert window._docset.active_index == 0
    assert window.status_message == "Saved 0 of 2 images"


def test_save_all_refusal_does_not_stop_the_rest(
    window, sample_png, tmp_path, monkeypatch
):
    """Prefers the `ask_save_image_path` refusal route over a cancelled loss
    prompt: both patches are global for the test, so with `ask_save_image_path`
    exactly one of the three entries (the untitled one) is untitled and only
    that one refuses, where a cancelled loss prompt would refuse every entry
    that reaches one and could not distinguish "stopped" from "all refused".
    """
    third = tmp_path / "third.png"
    third.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    _dirty_pixels(window)
    window.new_file()
    _dirty_pixels(window)
    window.load_path(third)
    _dirty_pixels(window)
    window.activate_document(0)
    monkeypatch.setattr(
        main_window, "ask_save_image_path", lambda *a, **k: ("", "")
    )

    window.save_all()

    assert png_doc.load(sample_png).layers[0].pixels[0, 0] == 1
    assert png_doc.load(third).layers[0].pixels[0, 0] == 1
    assert len(window._docset) == 3
    assert window.status_message == "Saved 2 of 3 images"


def test_save_all_activates_the_entry_actually_being_saved(
    window, sample_png, tmp_path, monkeypatch
):
    """The claim 'each Save As dialog names the document the window is
    showing', automated with a clean document sitting between
    two untitled dirty ones. A loop that indexed into `_docset` by position
    in the filtered `dirty` list, rather than by each entry's own
    `index_of`, would land on the clean document in the middle instead of
    the third entry when its turn comes."""
    window.new_file()
    _dirty_pixels(window)
    first = window.document

    window.load_path(sample_png)  # clean and titled: sits between the two below

    window.new_file()
    _dirty_pixels(window)
    third = window.document

    seen = []

    def fake_save_as(*args, **kwargs):
        seen.append(window.document)
        return str(tmp_path / f"untitled_{len(seen)}.png"), "PNG (*.png)"

    monkeypatch.setattr(main_window, "ask_save_image_path", fake_save_as)

    window.save_all()

    assert seen == [first, third]


def test_save_all_with_nothing_dirty_reports_it_and_writes_nothing(
    window, sample_png, tmp_path, monkeypatch, save_all_prompt
):
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.load_path(second)
    calls = []
    monkeypatch.setattr(
        main_window.formats, "save_any", lambda *a, **k: calls.append(1)
    )

    window.save_all()

    assert window.status_message == "Nothing to save"
    assert calls == []
    assert save_all_prompt.calls == 0


def test_save_all_asks_once_listing_exactly_the_dirty_documents(
    window, sample_png, tmp_path, monkeypatch, save_all_prompt
):
    """Strip order, the clean document left out, the untitled one marked as
    needing a location, and two copies of one file told apart the way the
    strip tells them apart."""
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    _dirty_pixels(window)
    window.load_path(second)  # clean: must not be listed
    window.new_file()
    _dirty_pixels(window)
    window.load_path(sample_png)
    _dirty_pixels(window)
    monkeypatch.setattr(
        main_window, "ask_save_image_path", lambda *a, **k: ("", "")
    )

    window.save_all()

    assert save_all_prompt.item_lists == [
        [("sample.png (1)", False), ("Untitled", True), ("sample.png (2)", False)]
    ]


def test_save_all_marks_a_document_from_an_unwritable_format_as_asking_where(
    window, sample_png, monkeypatch, save_all_prompt
):
    """A path is not enough: `save_file` sends a document whose format cannot
    be written to Save As too, so the prompt has to say so for it as well."""
    window.load_path(sample_png)
    _dirty_pixels(window)
    monkeypatch.setattr(main_window.formats, "is_writable", lambda path: False)
    # Patched even though Cancel never reaches it: a regression that skipped
    # the prompt would otherwise open a real dialog and hang the run.
    monkeypatch.setattr(
        main_window, "ask_save_image_path", lambda *a, **k: ("", "")
    )
    save_all_prompt.answer = False

    window.save_all()

    assert save_all_prompt.item_lists == [[("sample.png", True)]]


def test_save_all_cancel_writes_nothing_and_leaves_every_document_dirty(
    window, sample_png, tmp_path, monkeypatch, save_all_prompt
):
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    _dirty_pixels(window)
    window.new_file()
    _dirty_pixels(window)
    window.load_path(second)
    _dirty_pixels(window)
    window.activate_document(1)
    first_bytes = sample_png.read_bytes()
    second_bytes = second.read_bytes()
    writes = []
    monkeypatch.setattr(
        main_window.formats, "save_any", lambda *a, **k: writes.append(a)
    )
    dialogs = []
    monkeypatch.setattr(
        main_window,
        "ask_save_image_path",
        lambda *a, **k: dialogs.append(a) or ("", ""),
    )
    save_all_prompt.answer = False

    window.save_all()

    assert save_all_prompt.calls == 1
    assert writes == []
    assert dialogs == []
    assert sample_png.read_bytes() == first_bytes
    assert second.read_bytes() == second_bytes
    for entry in window._docset:
        assert not entry.document.history.is_clean
    assert window._docset.active_index == 1
    assert window.status_message == "Save All cancelled, nothing saved"


def test_save_all_accepted_writes_every_dirty_document(
    window, sample_png, tmp_path, save_all_prompt
):
    """The other answer, set explicitly rather than left to the fixture's
    default, so this test still means "accepting saves" if that default
    ever changes."""
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    _dirty_pixels(window)
    window.load_path(second)
    _dirty_pixels(window)
    save_all_prompt.answer = True

    window.save_all()

    assert save_all_prompt.calls == 1
    assert png_doc.load(sample_png).layers[0].pixels[0, 0] == 1
    assert png_doc.load(second).layers[0].pixels[0, 0] == 1
    assert window.status_message == "Saved 2 images"


def test_save_all_with_no_document_open_is_a_no_op(window):
    window.save_all()
    assert window.document is None


def test_save_all_folds_a_warning_into_the_summary_without_losing_the_count(
    persistent_window, sample_png
):
    """`_write_to`'s own comment records that a separate "Saved" message used
    to replace every save-time warning the program has ever produced; a bulk
    loop re-opens exactly that risk (each file's message overwrites the last,
    and the summary overwrites all of them) unless the warning is folded into
    the one summary. Also pins the singular "1 image" form, since this is a
    single-document run.
    """
    _turn_on(persistent_window).load_path(sample_png)
    document = persistent_window.document
    before = document.active_layer.clone_content()
    document.active_layer.pixels[0, 0] = (7, 9, 11, 255)
    document.active_layer.touch()
    commands.record_snapshot(
        document, before, document.active_index, description="Off Palette"
    )
    assert not document.history.is_clean

    persistent_window.save_all()

    assert persistent_window.status_message == "Saved 1 image, 1 with a warning"


def test_save_all_is_enabled_with_a_document_open_and_disabled_with_none(
    window, sample_png
):
    assert window._actions["file-save-all"].isEnabled() is False
    window.load_path(sample_png)
    assert window._actions["file-save-all"].isEnabled() is True
    window.close_file()
    assert window._actions["file-save-all"].isEnabled() is False


def test_save_all_registry_row_exists_and_ships_unbound():
    row = command_registry.by_id()["file-save-all"]
    assert row.label == "Save All"
    assert row.default == ""


def test_closing_the_window_asks_and_a_refusal_keeps_it_open(
    qapp, sample_png, prompt, settings
):
    """The guard runs before the layout is stored, so a window that stayed
    open has not written its layout on the way to not closing."""
    win = MainWindow(settings=settings)
    try:
        win.load_path(sample_png)
        _dirty(win)
        prompt.answer = main_window.prompts.Decision.CANCEL

        win.close()

        assert prompt.calls == 1
        assert win.isVisible() or win.document is not None
        assert settings.restore_window(win) is False
    finally:
        prompt.answer = main_window.prompts.Decision.DISCARD
        win.close()
        win.deleteLater()


def test_saving_on_the_way_out_does_not_ask_the_save_all_question(
    qapp, sample_png, tmp_path, prompt, save_all_prompt, settings
):
    """Quitting asks its own question per file; answering Save there must
    write without Save All's confirmation stacking a second one on top."""
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    win = MainWindow(settings=settings)
    try:
        win.load_path(sample_png)
        _dirty_pixels(win)
        win.load_path(second)
        _dirty_pixels(win)
        prompt.answer = main_window.prompts.Decision.SAVE

        win.close()

        assert prompt.calls == 2
        assert save_all_prompt.calls == 0
        assert png_doc.load(sample_png).layers[0].pixels[0, 0] == 1
        assert png_doc.load(second).layers[0].pixels[0, 0] == 1
    finally:
        prompt.answer = main_window.prompts.Decision.DISCARD
        win.close()
        win.deleteLater()


def test_the_preference_off_skips_the_prompt_entirely(
    persistent_window, sample_png, prompt
):
    """`persistent_window`, not `window`: the proxy writes through to a
    settings object, so a window built with `settings=None` reports the
    default no matter what the setter is handed."""
    persistent_window.load_path(sample_png)
    _dirty(persistent_window)
    persistent_window.set_confirm_discard(False)
    persistent_window._close_file_command()
    assert prompt.calls == 0
    assert persistent_window.document is None


def test_the_preference_off_still_lands_a_floating_piece(
    persistent_window, sample_png, prompt
):
    """Off, the prompt is not asked and a floating piece is still committed
    rather than cancelled."""
    persistent_window.load_path(sample_png)
    _float_a_piece(persistent_window)
    persistent_window.set_confirm_discard(False)
    steps = len(persistent_window.document.history.undo_items())

    assert persistent_window._may_discard() is True

    assert prompt.calls == 0
    assert len(persistent_window.document.history.undo_items()) == steps + 1
    assert not persistent_window.canvas.tool_is_live


def test_the_guard_is_inert_with_nothing_open(window, prompt):
    assert window._may_discard() is True
    assert prompt.calls == 0


# ----------------------------------------------------------------------
# Dropped files
# ----------------------------------------------------------------------


def test_dropping_a_file_on_an_empty_window_opens_it(window, sample_png):
    window._handle_dropped_files([sample_png])
    assert window.document is not None
    assert window.windowTitle() == "sample.png - daubED"


def test_a_drop_adds_and_activates_a_second_document(window, sample_png, tmp_path):
    """Renamed from `test_a_drop_replaces_the_open_document`: a drop is
    additive now, the same as New, Open and Open Recent, so the
    first document stays open rather than being replaced."""
    window.load_path(sample_png)
    first = window.document
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())

    window._handle_dropped_files([second])

    assert window._path == second
    assert window.windowTitle() == "second.png - daubED"
    assert len(window._docset) == 2
    assert window._docset[0].document is first


def _feather_with_a_file_open_mid_run(window, progress_dialog, monkeypatch, tmp_path, cancel):
    """Runs Feather Selection with a relay attached, offering a second file
    from the first progress report, as a Finder "Open With" pumped through
    the progress dialog would. Returns the relay (kept alive by the caller),
    the open-document counts seen at each report and the path offered."""
    from daubed.core.progress import Cancelled, RecordingProgress
    from daubed.ui.file_open_relay import FileOpenRelay
    from daubed.ui.selection_command_dialog import SelectionCommandDialog

    pixels = np.zeros((32, 32, 4), dtype=np.uint8)
    pixels[..., 0] = 200
    pixels[..., 3] = 255
    _rgba_window(window, pixels)
    commands.set_selection(window.document, Selection.from_rect(Rect(8, 8, 12, 12)))
    window._after_selection_change()
    second = tmp_path / "second.png"
    png_doc.save(_indexed_document(), second)
    monkeypatch.setattr(
        SelectionCommandDialog,
        "exec_",
        lambda self: self.done(QDialog.Accepted) or QDialog.Accepted,
    )
    relay = FileOpenRelay()
    relay.attach(window)
    counts = []

    class OffersMidRun(RecordingProgress):
        def report(self, done, total, note=""):
            super().report(done, total, note)
            if len(self.calls) == 1:
                relay.offer(second)
            counts.append(len(window._docset))
            if cancel:
                raise Cancelled

    progress_dialog.progress = OffersMidRun()
    window.feather_selection()
    return relay, counts, second


# Control: dropping the busy check from `FileOpenRelay.offer` opened the second
# document at the first report (every count 2); red.
def test_a_file_open_event_mid_operation_opens_after_it_finishes(
    qapp, window, progress_dialog, monkeypatch, tmp_path
):
    _relay, counts, second = _feather_with_a_file_open_mid_run(
        window, progress_dialog, monkeypatch, tmp_path, cancel=False
    )

    assert counts and set(counts) == {1}
    assert len(window._docset) == 1, "the drain waits for the event loop"
    qapp.processEvents()
    assert len(window._docset) == 2
    assert window._path == second
    assert window._docset[0].document.history.undo_description == "Feather Selection"


def test_a_file_open_event_mid_operation_still_opens_after_a_cancel(
    qapp, window, progress_dialog, monkeypatch, tmp_path
):
    _relay, counts, second = _feather_with_a_file_open_mid_run(
        window, progress_dialog, monkeypatch, tmp_path, cancel=True
    )

    assert counts == [1]
    assert len(window._docset) == 1
    qapp.processEvents()
    assert len(window._docset) == 2
    assert window._path == second
    assert window._docset[0].document.history.undo_description != "Feather Selection"


@pytest.fixture
def installed_file_open_relay(qapp, window):
    """A relay attached to `window` and installed as an application event
    filter, as `app.py` installs it, so a modal's Hide reaches it. Removed at
    teardown so it cannot keep filtering a later test."""
    from daubed.ui.file_open_relay import FileOpenRelay

    relay = FileOpenRelay()
    relay.attach(window)
    qapp.installEventFilter(relay)
    yield relay
    qapp.removeEventFilter(relay)


def _offer_under_a_modal(window, relay, path):
    """Shows a real application-modal dialog over `window`, offers `path` while
    it is up, as a Finder "Open With" arriving during the dialog's nested loop
    would, and hides it again. Returns the open-document count seen while the
    dialog was up."""
    dialog = QDialog(window)
    dialog.setWindowModality(Qt.ApplicationModal)
    dialog.show()
    try:
        relay.offer(path)
        return len(window._docset)
    finally:
        dialog.hide()
        dialog.deleteLater()


def _red_rgba_window(window):
    pixels = np.zeros((6, 8, 4), dtype=np.uint8)
    pixels[..., 0] = 255
    pixels[..., 3] = 255
    _rgba_window(window, pixels)
    return pixels


# Control: dropping the modal term from the relay's busy test opened `second`
# mid-dialog, and Save As wrote its pixels to `target`; red.
def test_a_file_open_during_save_as_cannot_switch_the_document_it_writes(
    qapp, window, installed_file_open_relay, monkeypatch, tmp_path
):
    pixels = _red_rgba_window(window)
    second = tmp_path / "second.png"
    png_doc.save(_indexed_document(), second)
    target = tmp_path / "target.png"
    counts = []

    def fake_save_as(*_args, **_kwargs):
        counts.append(_offer_under_a_modal(window, installed_file_open_relay, second))
        return str(target), "PNG image (*.png)"

    monkeypatch.setattr(main_window, "ask_save_image_path", fake_save_as)

    assert window.save_file_as() is True

    assert counts == [1]
    written = png_doc.load(target)
    assert written.kind is PixelKind.RGBA8
    assert np.array_equal(written.layers[0].pixels, pixels)
    assert len(window._docset) == 1

    qapp.processEvents()
    assert len(window._docset) == 2
    assert window._path == second
    assert window._docset[0].path == target


# Control: dropping the modal term from the relay's busy test opened `second`
# under the drop prompt, and Import put the layer into it; red.
def test_a_file_open_during_the_drop_prompt_cannot_take_the_import(
    qapp, window, installed_file_open_relay, monkeypatch, tmp_path
):
    _red_rgba_window(window)
    first = window.document
    second = tmp_path / "second.png"
    png_doc.save(_indexed_document(), second)
    layer_source = tmp_path / "layer.png"
    png_doc.save(_indexed_document(), layer_source)
    layers_before = len(first.layers)
    asked = []

    def choose(parent, names):
        asked.append(names)
        if len(asked) > 1:
            return prompts.Destination.OPEN
        _offer_under_a_modal(window, installed_file_open_relay, second)
        return prompts.Destination.IMPORT

    monkeypatch.setattr(prompts, "choose_drop_destination", choose)

    window._handle_dropped_files([layer_source])

    assert len(first.layers) == layers_before + 1
    assert len(window._docset) == 1

    qapp.processEvents()
    assert len(window._docset) == 2
    assert window._path == second
    assert window._docset[0].document is first
    assert len(first.layers) == layers_before + 1


def test_the_operation_flag_announces_only_a_true_to_false_transition(window):
    """A nested save/restore (the Move tool's bar inside a running operation,
    Remap Palette's) puts True back over True, which ends nothing."""
    finished = []
    window.operation_finished.connect(lambda: finished.append(True))

    window._operation_running = True
    running_before = window._operation_running
    window._operation_running = True
    window._operation_running = running_before
    assert finished == []

    window._operation_running = False
    assert finished == [True]
    window._operation_running = False
    assert finished == [True]


def test_a_drop_onto_a_dirty_document_does_not_ask_and_keeps_it_open(
    window, sample_png, tmp_path, prompt
):
    """Inverts `test_a_drop_onto_a_dirty_document_asks_first` from before
    drops became additive: a drop used to be a fifth way to replace the document, guarded
    like the other four. It is additive now, so there is nothing to discard
    and nothing to ask about - the semantics moved, not this guard.
    """
    window.load_path(sample_png)
    _dirty(window)
    first = window.document
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())

    window._handle_dropped_files([second])

    assert prompt.calls == 0
    assert len(window._docset) == 2
    assert window._docset[0].document is first, "the dirty original stayed open"


def test_two_open_copies_of_one_file_get_numbered_titles(window, sample_png):
    """Opening one file twice is supported and gives two independent
    documents. Until this, both carried the identical title, so nothing on
    screen said which of the two was in front of you."""
    window.load_path(sample_png)
    assert window.windowTitle() == "sample.png - daubED"

    window.load_path(sample_png)

    assert window.windowTitle() == "sample.png (2) - daubED"
    window.activate_document(0)
    assert window.windowTitle() == "sample.png (1) - daubED"


def test_closing_one_copy_takes_the_number_back_off_the_other(window, sample_png):
    """The suffix says a duplicate is open, so it has to go when one is not."""
    window.load_path(sample_png)
    window.load_path(sample_png)
    window.close_document(1)
    assert window.windowTitle() == "sample.png - daubED"


def test_a_drop_onto_a_clean_document_does_not_ask(window, sample_png, prompt):
    """Also covers dropping a file that is already open: opening always
    loads a fresh copy now (decided 2026-08-30), so this is a second
    independent document, not a reactivation, and still without a prompt."""
    window.load_path(sample_png)
    window._handle_dropped_files([sample_png])
    assert prompt.calls == 0
    assert len(window._docset) == 2


def test_a_multi_file_drop_opens_every_file(window, sample_png, tmp_path):
    """Inverts `..._opens_the_first_and_says_so`: this is a multi-document
    program now, so a three-file drag opens three documents, the last one
    active, rather than one plus a message naming the two passed over."""
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    third = tmp_path / "third.png"
    third.write_bytes(sample_png.read_bytes())

    window._handle_dropped_files([sample_png, second, third])

    assert len(window._docset) == 3
    assert [entry.path for entry in window._docset] == [sample_png, second, third]
    assert window._path == third, "the last dropped file is the active one"


def test_a_drop_event_carrying_three_urls_opens_all_three(window, sample_png, tmp_path):
    """The same batch through a synthetic `QDropEvent`, so the handler's own
    path list, not a hand-built one, is what reaches the open loop."""
    from PyQt5.QtCore import QMimeData, QPoint, QUrl
    from PyQt5.QtGui import QDropEvent

    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    third = tmp_path / "third.png"
    third.write_bytes(sample_png.read_bytes())
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p)) for p in (sample_png, second, third)])
    drop = QDropEvent(QPoint(0, 0), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)

    window.dropEvent(drop)

    assert drop.isAccepted()
    assert [entry.path for entry in window._docset] == [sample_png, second, third]
    assert window._path == third
    assert window.status_message == "Opened 3 dropped files"


def test_a_drop_answered_open_lands_a_floating_piece_first(
    window, sample_png, tmp_path, drop_destination_prompt
):
    """The Open half of the drop prompt: the piece floating on the document
    being left lands as its own undo step instead of vanishing."""
    window.load_path(sample_png)
    first = window.document
    _float_a_piece(window)
    steps = len(first.history.undo_items())
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    drop_destination_prompt.answer = prompts.Destination.OPEN

    window._handle_dropped_files([second])

    assert drop_destination_prompt.calls == 1
    assert len(window._docset) == 2
    assert len(first.history.undo_items()) == steps + 1
    assert not window.canvas.tool_is_live


def test_a_multi_file_drop_with_one_bad_file_opens_the_rest_and_names_it(
    window, sample_png, tmp_path, monkeypatch
):
    """The batch report: three good files open and the one failure is named
    once, on the status bar, with no modal per file."""
    modals = []
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.critical",
        lambda *a, **k: modals.append(a),
    )
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")

    window._handle_dropped_files([sample_png, bad, second])

    assert len(window._docset) == 2
    assert modals == [], "a batch reports once, never a modal per bad file"
    assert "bad.png" in window.status_message


def test_a_single_failing_drop_still_reaches_the_modal(
    window, sample_png, tmp_path, monkeypatch
):
    """The counterpart to the batch rule above, and the reason
    `report_errors` is a parameter rather than a hardcoded `False`: a lone bad
    file has always raised a modal, and a status message is easy to miss."""
    modals = []
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.critical",
        lambda *a, **k: modals.append(a),
    )
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")

    window._handle_dropped_files([bad])

    assert len(modals) == 1


def test_a_single_file_drop_reports_nothing_about_ignored_files(window, sample_png):
    window._handle_dropped_files([sample_png])
    assert "ignored" not in window.status_message


def test_an_empty_drop_is_inert(window, sample_png, prompt):
    window.load_path(sample_png)
    document = window.document
    window._handle_dropped_files([])
    assert window.document is document
    assert prompt.calls == 0


def test_dropping_a_file_that_fails_to_load_leaves_the_document_alone(
    window, sample_png, tmp_path, monkeypatch
):
    """Losing the open image because a *dropped* file was malformed is the
    same data-loss bug the Open path already guards against."""
    monkeypatch.setattr("PyQt5.QtWidgets.QMessageBox.critical", lambda *a, **k: None)
    window.load_path(sample_png)
    good = window.document
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")

    window._handle_dropped_files([bad])

    assert window.document is good
    assert window.windowTitle() == "sample.png - daubED"


def test_a_drag_over_the_canvas_reaches_the_window(qapp, sample_png):
    """The one drop test that can otherwise fail silently.

    Every assertion above calls `_handle_dropped_files` directly and so passes
    even if the handlers are unreachable through Qt. `QGraphicsView` turns
    drop acceptance on for itself and its viewport as part of its own
    construction, and no item in the scene accepts drops, so left alone, the
    canvas swallows the drag and the drop is dead over the one place a user
    would aim it, while working everywhere else.

    Both events are sent, not just the enter: they are separate propagation
    paths, and accepting the enter while dropping into a dead handler is a
    real shape an enter-only test cannot see.
    """
    from PyQt5.QtCore import QMimeData, QPoint, QUrl
    from PyQt5.QtGui import QDragEnterEvent, QDropEvent

    win = MainWindow()
    try:
        win.resize(800, 600)
        win.show()
        qapp.processEvents()

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(sample_png))])
        viewport = win.canvas.viewport()
        where = QPoint(viewport.width() // 2, viewport.height() // 2)

        enter = QDragEnterEvent(
            where, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier
        )
        qapp.sendEvent(viewport, enter)
        assert enter.isAccepted(), "the canvas swallowed the drag"

        drop = QDropEvent(where, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        qapp.sendEvent(viewport, drop)

        assert win.document is not None
        assert win.windowTitle() == "sample.png - daubED"
    finally:
        win.close()
        win.deleteLater()


def test_a_drag_of_an_unreadable_file_is_refused_at_the_window(qapp, tmp_path):
    """The refusal is what makes the OS draw a no-drop cursor."""
    from PyQt5.QtCore import QMimeData, QPoint, QUrl
    from PyQt5.QtGui import QDragEnterEvent

    unreadable = tmp_path / f"photo{UNCLAIMED_EXTENSION}"
    unreadable.write_bytes(b"")
    win = MainWindow()
    try:
        win.resize(800, 600)
        win.show()
        qapp.processEvents()

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(unreadable))])
        viewport = win.canvas.viewport()
        where = QPoint(viewport.width() // 2, viewport.height() // 2)

        enter = QDragEnterEvent(
            where, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier
        )
        qapp.sendEvent(viewport, enter)

        assert not enter.isAccepted()
        assert win.document is None
    finally:
        win.close()
        win.deleteLater()


def test_the_drag_move_handler_answers_the_same_way_the_enter_did(qapp, sample_png):
    """Implemented rather than left to `QWidget`'s default, which ignores it.

    Which platforms tolerate its absence differs per OS, so it is not a line a
    Linux-only run can prove necessary, but it must at least answer
    consistently, or a drag would be welcomed on entry and refused while
    moving.
    """
    from PyQt5.QtCore import QMimeData, QPoint, QUrl
    from PyQt5.QtGui import QDragMoveEvent

    win = MainWindow()
    try:
        win.resize(800, 600)
        win.show()
        qapp.processEvents()
        viewport = win.canvas.viewport()
        where = QPoint(viewport.width() // 2, viewport.height() // 2)

        good = QMimeData()
        good.setUrls([QUrl.fromLocalFile(str(sample_png))])
        move = QDragMoveEvent(
            where, Qt.CopyAction, good, Qt.LeftButton, Qt.NoModifier
        )
        win.dragMoveEvent(move)
        assert move.isAccepted()

        bad = QMimeData()
        bad.setText("not a file")
        refused = QDragMoveEvent(
            where, Qt.CopyAction, bad, Qt.LeftButton, Qt.NoModifier
        )
        refused.accept()
        win.dragMoveEvent(refused)
        assert not refused.isAccepted()
    finally:
        win.close()
        win.deleteLater()


def test_drop_open_reproduces_todays_behaviour(
    window, sample_png, tmp_path, drop_destination_prompt
):
    window.load_path(sample_png)
    first = window.document
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    drop_destination_prompt.answer = prompts.Destination.OPEN

    window._handle_dropped_files([second])

    assert drop_destination_prompt.calls == 1
    assert window._path == second
    assert len(window._docset) == 2
    assert window._docset[0].document is first


def test_drop_import_adds_a_layer_and_leaves_path_untouched(
    window, sample_png, tmp_path, drop_destination_prompt
):
    window.load_path(sample_png)
    document = window.document
    original_path = window._path
    second_path = tmp_path / "second.png"
    png_doc.save(_indexed_source_doc(fill_value=2), second_path)
    drop_destination_prompt.answer = prompts.Destination.IMPORT

    window._handle_dropped_files([second_path])

    assert len(document.layers) == 2
    assert window._path == original_path
    assert len(window._docset) == 1


def test_importing_two_dropped_files_is_one_undo_step(
    window, sample_png, tmp_path, drop_destination_prompt
):
    """The batch's own control: N sources are one `add_layers`, so one Ctrl+Z
    takes all N back. Reverting to a per-source call turns the undo assertion
    red while the layer count stays green."""
    window.load_path(sample_png)
    document = window.document
    first = tmp_path / "first.png"
    png_doc.save(_indexed_source_doc(fill_value=1), first)
    second = tmp_path / "second.png"
    png_doc.save(_indexed_source_doc(fill_value=2), second)
    drop_destination_prompt.answer = prompts.Destination.IMPORT

    window._handle_dropped_files([first, second])

    assert len(document.layers) == 3
    assert drop_destination_prompt.batches == [["first.png", "second.png"]]
    window.undo()
    assert len(document.layers) == 1, "one undo takes the whole batch back"


def test_the_canvas_fit_prompt_is_asked_once_for_a_batch(
    window, sample_png, tmp_path, drop_destination_prompt, canvas_fit_prompt
):
    """Two over-size sources, one question. Asking per source would put two
    identical dialogs in front of one drag, and the second could contradict
    the first."""
    window.load_path(sample_png)
    big_a = tmp_path / "big_a.png"
    png_doc.save(_indexed_source_doc(size=Size(64, 48), fill_value=1), big_a)
    big_b = tmp_path / "big_b.png"
    png_doc.save(_indexed_source_doc(size=Size(48, 64), fill_value=2), big_b)
    drop_destination_prompt.answer = prompts.Destination.IMPORT
    canvas_fit_prompt.answer = prompts.CanvasFit.EXPAND

    window._handle_dropped_files([big_a, big_b])

    assert canvas_fit_prompt.calls == 1
    assert canvas_fit_prompt.counts == [2], "the prompt is told it speaks for two"
    assert window.document.size == Size(64, 64), "expanded to hold both"


def test_an_imported_layer_is_named_after_its_file(
    window, sample_png, tmp_path, drop_destination_prompt
):
    """Every single-image codec hardcodes `"Background"`, so three imported
    PNGs would otherwise arrive with one name between them."""
    tree = tmp_path / "tree.png"
    png_doc.save(_indexed_source_doc(fill_value=1), tree)
    rock = tmp_path / "rock.png"
    png_doc.save(_indexed_source_doc(fill_value=2), rock)
    window.load_path(sample_png)
    document = window.document
    drop_destination_prompt.answer = prompts.Destination.IMPORT

    window._handle_dropped_files([tree, rock])

    assert [layer.name for layer in document.layers[1:]] == ["tree", "rock"]


def test_importing_a_layered_source_keeps_its_authored_layer_names(
    window, sample_png, tmp_path, drop_destination_prompt
):
    """The rename is gated on `formats.keeps_layers`, never on comparing the
    name against `"Background"`: a format that can hold its own layer names
    has names worth keeping."""
    from daubed.io import daub_doc

    source = _indexed_source_doc(fill_value=1)
    source.layers[0].name = "Chosen By Hand"
    authored = tmp_path / "authored.daub"
    daub_doc.save(source, authored)
    window.load_path(sample_png)
    document = window.document
    drop_destination_prompt.answer = prompts.Destination.IMPORT

    window._handle_dropped_files([authored])

    assert document.layers[1].name == "Chosen By Hand"


def test_drop_cancel_changes_nothing(
    window, sample_png, tmp_path, drop_destination_prompt
):
    window.load_path(sample_png)
    document = window.document
    second_path = tmp_path / "second.png"
    png_doc.save(_indexed_source_doc(fill_value=2), second_path)
    drop_destination_prompt.answer = prompts.Destination.CANCEL

    window._handle_dropped_files([second_path])

    assert len(document.layers) == 1
    assert len(window._docset) == 1


def test_drop_prompt_is_not_raised_with_no_document_open(
    window, sample_png, drop_destination_prompt
):
    window._handle_dropped_files([sample_png])
    assert drop_destination_prompt.calls == 0
    assert window.document is not None


def test_drop_prompt_is_not_raised_on_a_palette_with_no_transparent_index(
    window, sample_png, tmp_path, drop_destination_prompt
):
    """`_handle_dropped_files` asks the identical question `import_layers`'s
    own menu gate does: nothing here can hold an import, so offering one would
    be friction with a single possible answer."""
    window.load_path(sample_png)
    opaque = np.array(
        [[0, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    window.document.palette = Palette(entries=opaque, trns_length=None)
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())

    window._handle_dropped_files([second])

    assert drop_destination_prompt.calls == 0
    assert len(window._docset) == 2, "fell straight through to Open"


def test_drop_import_mid_float_commits_rather_than_discards_the_piece(
    window, sample_png, tmp_path, drop_destination_prompt
):
    """The positive control: without `commit_tool()` in the import
    branch, an import arriving on top of a live Move piece would discard it
    silently, the same failure mode focus loss is already guarded against."""
    window.load_path(sample_png)
    document = window.document
    _float_a_piece(window)
    assert window.canvas.tool_is_live

    second_path = tmp_path / "second.png"
    png_doc.save(_indexed_source_doc(fill_value=2), second_path)
    drop_destination_prompt.answer = prompts.Destination.IMPORT

    window._handle_dropped_files([second_path])

    assert not window.canvas.tool_is_live, "the piece must be committed, not left live"
    assert document.history.undo_description == "Import Layers"
    # The commit and the import are separate, still-undoable steps: undoing
    # the import alone must not also take the committed piece with it.
    window.undo()
    assert len(document.layers) == 1
    assert document.history.can_undo, "the piece's own commit must still be there"


def test_image_payload_import_lands_a_layer_with_a_document_open(window, sample_png):
    window.load_path(sample_png)
    document = window.document
    # Exact match for `_indexed_document`'s red entry: the free path, so this
    # test does not also need to drive the truecolour-conversion prompt.
    image = QImage(4, 3, QImage.Format_RGBA8888)
    image.fill(QColor(255, 0, 0, 255))

    window._import_image_payload(image)

    assert len(document.layers) == 2
    assert window._path is not None, "the *target* document keeps its own path"


def test_image_payload_import_creates_a_new_untitled_document_with_none_open(window):
    assert window.document is None
    image = QImage(5, 2, QImage.Format_RGBA8888)
    image.fill(QColor(9, 9, 9, 255))

    window._import_image_payload(image)

    assert window.document is not None
    assert window.document.kind is PixelKind.RGBA8
    assert window.document.size == Size(5, 2)
    assert window._path is None
    assert len(window._docset) == 1


def test_a_null_image_payload_is_inert(window):
    window._import_image_payload(QImage())
    assert window.document is None


def test_an_image_payload_drag_is_accepted_and_reaches_the_window(qapp):
    """The wiring control for image-payload drops: an image-only payload, with no
    droppable path at all, must still be accepted on enter and land on drop.
    Mirrors `test_a_drag_over_the_canvas_reaches_the_window`'s file-drag
    shape, the one drop test that can otherwise fail silently."""
    from PyQt5.QtCore import QMimeData, QPoint
    from PyQt5.QtGui import QDragEnterEvent, QDropEvent

    win = MainWindow()
    try:
        win.resize(800, 600)
        win.show()
        qapp.processEvents()

        image = QImage(4, 3, QImage.Format_RGBA8888)
        image.fill(QColor(9, 9, 9, 255))
        mime = QMimeData()
        mime.setImageData(image)
        viewport = win.canvas.viewport()
        where = QPoint(viewport.width() // 2, viewport.height() // 2)

        enter = QDragEnterEvent(
            where, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier
        )
        qapp.sendEvent(viewport, enter)
        assert enter.isAccepted(), "an image-only payload must be accepted too"

        drop = QDropEvent(where, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
        qapp.sendEvent(viewport, drop)

        assert win.document is not None
        assert win.document.kind is PixelKind.RGBA8
    finally:
        win.close()
        win.deleteLater()


def test_a_drag_carrying_both_a_path_and_an_image_prefers_the_path(
    window, sample_png, tmp_path
):
    from PyQt5.QtCore import QMimeData, QPoint, QUrl
    from PyQt5.QtGui import QDropEvent

    window.load_path(sample_png)
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())

    image = QImage(4, 3, QImage.Format_RGBA8888)
    image.fill(QColor(9, 9, 9, 255))
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(second))])
    mime.setImageData(image)

    drop = QDropEvent(QPoint(0, 0), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    window.dropEvent(drop)

    assert drop.isAccepted()
    assert window._path == second, "the path must win, not the attached image"
    assert len(window._docset) == 2


def test_the_options_strip_follows_the_open_documents_kind(qapp, settings, sample_png):
    """The wiring, not the widget. `tests/test_toolbars.py` drives the strip
    directly and so proves it behaves correctly *given* a `set_document`; this
    proves the window actually makes the call, on every path that changes what
    kind of document is open.

    Three paths in one test on purpose, because they are three different call
    sites in `main_window.py` and each was capable of being the one that was
    missed: opening a document, converting one in place, and closing it.
    Deleting `options_strip.set_document` from `_hand_out_document` turns this
    red; that was checked by doing it.
    """
    settings.tool_defaults = {"brush": {"edge": "smooth"}}
    window = MainWindow(settings=settings)
    try:
        window.load_path(sample_png)  # indexed
        window.select_tool("brush")
        edge = window.options_strip.fields["edge"]
        assert edge.isEnabled() is False
        assert edge.itemData(edge.currentIndex()) == "stipple"
        # Display only: the stored preference survives an indexed document.
        assert window.canvas.tool.option("edge") == "smooth"

        # The path where the document object stays put and only its kind moves.
        window.convert_to_truecolour()
        assert window.document.kind is PixelKind.RGBA8
        edge = window.options_strip.fields["edge"]
        assert edge.isEnabled() is True
        assert edge.itemData(edge.currentIndex()) == "smooth"
    finally:
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("tool_name", ["brush", "spray", "fill", "text"])
def test_a_stored_blend_restores_and_greys_to_overwrite_on_an_indexed_image(
    qapp, settings, sample_png, tool_name
):
    """The stored diff reaches the tool on startup, the strip shows Overwrite
    greyed on an indexed image (painting an index replaces the pixel) without
    rewriting it, and the choice is back once the image is truecolour."""
    settings.tool_defaults = {tool_name: {"blend": "multiply"}}
    window = MainWindow(settings=settings)
    try:
        window.load_path(sample_png)  # indexed
        window.select_tool(tool_name)
        assert window.canvas.tool.option("blend") == "multiply"
        blend = window.options_strip.fields["blend"]
        assert blend.isEnabled() is False
        assert blend.itemData(blend.currentIndex()) == "overwrite"

        window.convert_to_truecolour()
        blend = window.options_strip.fields["blend"]
        assert blend.isEnabled() is True
        assert blend.itemData(blend.currentIndex()) == "multiply"
    finally:
        window.close()
        window.deleteLater()


# ----------------------------------------------------------------------
# Redo through a tool's step, not only through history
# ----------------------------------------------------------------------
#
# The two Ctrl+Z presses a floating piece answers are both Ctrl+Y presses, and
# neither is a `HistoryItem`, so the tier lives at the tool and the window
# asks it first, exactly as `undo` already does on the way down.


def test_two_undos_after_a_moved_paste_are_two_redos(window, sample_png):
    """**The behaviour this was built for.** Paste, drag, Ctrl+Z Ctrl+Z, then
    Ctrl+Y Ctrl+Y: the piece is floating where it was dragged to, and the real
    edit underneath was never touched on the way through."""
    window.load_path(sample_png)
    window.select_all()  # a real, committed history item: "Select All"
    window.copy()
    window.paste()
    window.canvas.nudge_tool(3, 2)
    piece = window.canvas.tool._piece
    assert piece is not None

    window.undo()  # reverts the nudge
    window.undo()  # discards the paste
    assert window.canvas.tool_is_live is False

    window.redo()  # un-discards it
    assert window.canvas.tool_is_live is True

    window.redo()  # puts the nudge back

    assert window.canvas.tool_is_live is True
    assert window.canvas.tool._piece.origin == piece.origin
    assert window.document.history.undo_description == "Select All", (
        "the real prior edit was never spent on the way through"
    )


def test_redo_with_a_piece_floating_and_nothing_to_step_leaves_both_alone(
    window, sample_png
):
    """**The direct pin on the behaviour change.** Redo used to cancel a live
    tool outright, so Ctrl+Y threw an uncommitted piece away. Left that way, a
    Redo could un-discard a piece and the very next one would destroy it."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.undo()  # a real item now sits on the redo stack
    assert window.document.history.can_redo is True
    window.paste()
    assert window.canvas.tool_is_live is True
    piece = window.canvas.tool._piece

    window.redo()

    assert window.canvas.tool_is_live is True, "the piece was not discarded"
    assert window.canvas.tool._piece.origin == piece.origin
    assert window.document.history.can_redo is True, "and history was not spent"


def test_the_redo_item_is_greyed_with_a_piece_floating_and_says_why(
    window, sample_png
):
    """A Redo that greys while a piece floats is the one place the menu refuses
    something history could otherwise do, so it has to explain itself rather
    than read as a bug."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.undo()
    window.paste()

    redo = window._actions["edit-redo"]

    assert window.document.history.can_redo is True
    assert redo.isEnabled() is False
    assert redo.statusTip() == REDO_HELD_BY_PIECE


def test_the_redo_item_lights_up_for_a_step_the_tool_is_holding(
    window, sample_png
):
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    window.canvas.nudge_tool(1, 1)
    window.undo()  # reverts the nudge, leaving a step to put back

    redo = window._actions["edit-redo"]

    assert redo.isEnabled() is True
    assert redo.text() == "&Redo", "bare: it names no history item"
    assert redo.statusTip() == REDO_TIP


def test_undo_is_offered_for_a_fresh_paste_over_an_empty_history(
    window, sample_png
):
    """A floating piece is not a `HistoryItem`, so an Undo enabled purely off
    `can_undo` would be greyed at exactly the moment Ctrl+Z does something."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.undo()
    assert window.document.history.can_undo is False
    window.paste()

    undo = window._actions["edit-undo"]

    assert undo.isEnabled() is True
    assert undo.text() == "&Undo", "bare: it names no history item"


def test_a_history_jump_forward_terminates_with_a_piece_floating(
    window, sample_png
):
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.undo()
    window.paste()

    window.rewind_to(1)

    assert window.canvas.tool_is_live is False, "the jump discards outright"
    assert len(window.document.history.undo_items()) == 1


def test_a_history_jump_forward_terminates_with_a_step_pending(
    window, sample_png
):
    """**The case a cancel alone does not reach.** Nothing is floating (the
    piece was already discarded), so `cancel_stroke` finds nothing to do, but
    the tool is still holding the step that discard recorded. The redo loop
    turns on the undo count, which `redo()` would then move forward by zero
    twice and never at all: an infinite loop, not a wrong answer.
    """
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.undo()  # a real item on the redo stack for the loop to walk to
    window.paste()
    window.canvas.nudge_tool(1, 1)
    window.undo()  # reverts the nudge
    window.undo()  # discards the paste, recording both steps
    assert window.canvas.tool_is_live is False
    assert window.canvas.tool_can_step_forward is True

    window.rewind_to(1)

    assert len(window.document.history.undo_items()) == 1
    assert window.canvas.tool_can_step_forward is False, (
        "a panel jump drops the tool's step as outright as Escape does"
    )


def test_a_nudge_darkens_a_redo_item_for_the_step_it_just_dropped(
    window, sample_png
):
    """**The enablement's other half.** A nudge is a new gesture, so it drops
    any pending step, and an item left lit over one is exactly the
    click-that-does-nothing that `can_redo_step` taking a context exists to
    prevent. The arrow key reaches no other refresh, so the nudge announces
    itself."""
    window.load_path(sample_png)
    window.select_all()
    window.copy()
    window.paste()
    window.canvas.nudge_tool(1, 1)
    window.undo()  # reverts the nudge, leaving a step to put back
    assert window._actions["edit-redo"].isEnabled() is True

    window.canvas.nudge_tool(1, 0)

    assert window.canvas.tool_can_step_forward is False
    assert window._actions["edit-redo"].isEnabled() is False, (
        "the item must not outlive the step it stands for"
    )


def test_a_tool_switch_keeps_the_outgoing_tools_step_for_a_redo_on_return(
    window, monkeypatch, qapp
):
    """A tool switch does not forget the outgoing tool's step, so switching
    back re-offers it. The incoming tool holds no step of its own, so the item
    is dark while another tool is installed, and the switch has to refresh on
    its way in for that."""
    window.new_file()
    window.select_tool("text")
    window.canvas.tool.set_option("size", 10)
    _press_and_type(window.canvas, (5, 5), "Hi")
    window.undo()  # the tool's own discard, leaving a step to put back
    assert window._actions["edit-redo"].isEnabled() is True

    window.select_tool("pencil")

    assert window._actions["edit-redo"].isEnabled() is False

    window.select_tool("text")

    assert window.canvas.tool_can_step_forward is True
    assert window._actions["edit-redo"].isEnabled() is True


def _lift_nudge_and_undo_twice(window, sample_png):
    """Lift a selection with Move, nudge it, then Ctrl+Z twice: both steps are
    the tool's own, so the Redo is pending on the Move tool, not in history.
    Returns the nudged piece's origin and the layer after the undos."""
    window.load_path(sample_png)
    document = window.document
    commands.set_selection(document, Selection.from_rect(Rect(1, 1, 4, 3)))
    window.select_tool("move")
    tool, context = window.canvas.tool, window.canvas.tool_context()
    tool.on_press(context, 2, 2)
    tool.on_release(context, 2, 2)
    window.canvas.nudge_tool(2, 1)
    nudged = tool._piece.origin
    window.undo()
    window.undo()
    assert window.canvas.tool_is_live is False
    assert window.canvas.tool_can_step_forward is True
    assert document.history.can_redo is False
    return nudged, document.layers[0].pixels.copy()


def test_switching_away_from_move_and_back_redoes_the_piece_where_it_was(
    window, sample_png
):
    """Revert: have `CanvasWidget.set_tool` call `forget_step_history` on the
    outgoing tool again. Switching back finds nothing to redo."""
    nudged, _ = _lift_nudge_and_undo_twice(window, sample_png)
    move = window.canvas.tool

    window.select_tool("pencil")
    window.select_tool("move")

    assert window.canvas.tool is move
    assert window._actions["edit-redo"].isEnabled() is True
    window.redo()
    window.redo()
    assert window.canvas.tool_is_live is True
    assert move._piece.origin == nudged


def test_an_edit_made_under_another_tool_refuses_the_moves_redo_on_return(
    window, qapp, sample_png
):
    """Revert: drop the `undo_items` comparison from `MoveTool._pending_step`.
    The Redo re-cuts the lift over the pencil's edit."""
    _lift_nudge_and_undo_twice(window, sample_png)
    document = window.document
    window.palette_panel.strip.set_selected(1)
    window.select_tool("pencil")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 2), (4, 2))
    edited = document.layers[0].pixels.copy()
    items = document.history.undo_items()
    assert len(items) == 2, "the pencil stroke is a real edit"
    window.select_tool("move")

    assert window._actions["edit-redo"].isEnabled() is False
    window.redo()

    assert window.canvas.tool_is_live is False
    assert np.array_equal(document.layers[0].pixels, edited)
    assert document.history.undo_items() == items


def _draw_line(window, start, end, *, commit):
    """A Line drag through the installed tool, landed or left pending."""
    tool, context = window.canvas.tool, window.canvas.tool_context()
    tool.on_press(context, *start)
    tool.on_move(context, *end)
    tool.on_release(context, *end)
    if commit:
        tool.commit(context)


def test_a_discarded_curve_waits_behind_a_real_undo_taken_after_it(
    window, sample_png
):
    """Ctrl+Z, Ctrl+Z, Ctrl+Y, Ctrl+Y over a pending curve: the first Redo is
    the real edit's, the second brings the curve back. Restoring the curve
    first would block the real Redo until the curve landed and cleared it."""
    window.load_path(sample_png)
    window.select_tool("line")
    _draw_line(window, (0, 1), (7, 1), commit=True)
    document = window.document
    edited = document.layers[0].pixels.copy()
    items = document.history.undo_items()
    assert len(items) == 1
    assert not np.array_equal(edited, _indexed_document().layers[0].pixels)
    _draw_line(window, (0, 4), (7, 4), commit=False)
    assert window.canvas.tool_is_live is True

    window.undo()  # discards the pending curve
    window.undo()  # undoes the real line
    window.redo()
    window.redo()

    assert np.array_equal(document.layers[0].pixels, edited)
    assert document.history.undo_items() == items
    assert document.history.can_redo is False
    assert window.canvas.tool_is_live is True
    tool = window.canvas.tool
    assert (tool.nodes[0].point, tool.nodes[-1].point) == ((0, 4), (7, 4))

    tool.commit(window.canvas.tool_context())
    assert document.history.undo_items()[:1] == items
    assert len(document.history.undo_items()) == 2


def test_a_discarded_lift_waits_behind_a_real_undo_taken_after_it(
    window, sample_png
):
    """Move's side of the same sequence: a Redo the document has not caught
    up with yet is refused, and the refusal must keep the piece for the next."""
    window.load_path(sample_png)
    document = window.document
    commands.set_selection(document, Selection.from_rect(Rect(1, 1, 4, 3)))
    window.select_tool("line")
    _draw_line(window, (0, 2), (7, 2), commit=True)
    items = document.history.undo_items()
    assert len(items) == 2
    edited = document.layers[0].pixels.copy()
    assert not np.array_equal(edited, _indexed_document().layers[0].pixels)
    window.select_tool("move")
    tool, context = window.canvas.tool, window.canvas.tool_context()
    tool.on_press(context, 2, 2)
    tool.on_release(context, 2, 2)
    assert window.canvas.tool_is_live is True
    lifted = document.layers[0].pixels.copy()
    source = tool._source

    window.undo()  # discards the lift, putting the layer back
    window.undo()  # undoes the real line
    window.redo()
    window.redo()

    assert np.array_equal(document.layers[0].pixels, lifted), (
        "the line is back and the hole is re-cut"
    )
    assert document.history.undo_items() == items
    assert document.history.can_redo is False
    assert window.canvas.tool_is_live is True
    assert tool._source is source

    # The hole covers the line, so landing the unmoved piece is what shows it.
    tool.commit(context)
    assert np.array_equal(document.layers[0].pixels, edited)
    assert document.history.undo_items()[:2] == items


def _line_in_a_selection(window, qapp, sample_png):
    """A real drag along row 2 with index 2 as the primary, inside a
    selection over columns 2..4, left pending. Returns the layer before."""
    window.load_path(sample_png)
    document = window.document
    commands.set_selection(document, Selection.from_rect(Rect(2, 1, 3, 3)))
    window.palette_panel.strip.set_selected(2)
    window.select_tool("line")
    before = document.layers[0].pixels.copy()
    _drag_on_canvas(window, qapp, Qt.LeftButton, (0, 2), (7, 2))
    assert window.canvas.tool_is_live is True
    assert np.array_equal(document.layers[0].pixels, before), "pending writes nothing"
    return before


def _landed_line_only_inside_the_selection(document, before):
    changed = document.layers[0].pixels != before
    assert changed.any()
    assert not changed[:, :2].any() and not changed[:, 5:].any()
    assert (document.layers[0].pixels[2, 2:5] == 2).all()


def test_enter_lands_a_real_line_clipped_and_keeps_the_selection(
    window, qapp, sample_png
):
    """Revert: set `LineTool.deselects_on_commit = True`. A "Deselect" item
    follows the line and the selection is gone."""
    before = _line_in_a_selection(window, qapp, sample_png)
    document = window.document
    items = len(document.history.undo_items())

    window._actions["edit-commit"].trigger()

    assert window.canvas.tool_is_live is False
    _landed_line_only_inside_the_selection(document, before)
    assert document.selection is not None
    assert len(document.history.undo_items()) == items + 1
    window.undo()
    assert np.array_equal(document.layers[0].pixels, before), "one Ctrl+Z takes it back"


def test_ctrl_d_lands_a_real_line_then_clears_the_selection(window, qapp, sample_png):
    """Two items in that order: the curve, then the Deselect."""
    before = _line_in_a_selection(window, qapp, sample_png)
    document = window.document
    items = document.history.undo_items()

    window._actions["edit-deselect"].trigger()

    assert window.canvas.tool_is_live is False
    assert document.selection is None
    _landed_line_only_inside_the_selection(document, before)
    added = document.history.undo_items()[len(items):]
    assert len(added) == 2
    assert isinstance(added[0], PixelDiffItem)
    assert document.history.undo_description == "Deselect"


def test_the_finish_button_lands_a_pending_real_line(window, qapp, sample_png):
    """Revert: drop the `finish_requested` connection. The click lands
    nothing and the curve stays pending."""
    before = _line_in_a_selection(window, qapp, sample_png)
    document = window.document
    button = window.options_strip.finish_button
    assert button.isEnabled() is True

    button.click()

    assert window.canvas.tool_is_live is False
    _landed_line_only_inside_the_selection(document, before)
    assert window.options_strip.finish_button.isEnabled() is False


def test_pressing_b_lands_a_pending_real_line_on_the_tool_switch(
    window, qapp, sample_png
):
    before = _line_in_a_selection(window, qapp, sample_png)
    document = window.document
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)

    QTest.keyClick(window.canvas, Qt.Key_B)

    assert window.canvas.tool.name == "brush"
    _landed_line_only_inside_the_selection(document, before)
    assert isinstance(document.history.undo_items()[-1], PixelDiffItem)


# ----------------------------------------------------------------------
# Active-document switching
# ----------------------------------------------------------------------


def test_activate_document_commits_the_outgoing_tool_and_leaves_the_incoming_document_untouched(
    window, sample_png
):
    """The first control for active-document switching. `_float_a_piece` leaves the
    Move tool holding a piece on the active document with nothing on the
    undo stack behind it; switching away through `activate_document` must
    land it as a real undo item rather than losing it to `cancel_stroke`,
    and the document switched *to* must come through unaffected.
    """
    window.load_path(sample_png)
    window.new_file()
    window.activate_document(0)
    first = window.document

    _float_a_piece(window)
    assert window.canvas.tool_is_live
    # After `_float_a_piece`, not before: it records a Select item of its
    # own on the way to the floating Move, so the baseline has to include it
    # or the assertion below would be counting that Select too.
    steps = len(first.history.undo_items())

    second = window._docset[1].document
    second_steps = len(second.history.undo_items())

    window.activate_document(1)

    assert window._docset.active.document is second
    assert len(first.history.undo_items()) == steps + 1, (
        "the floating piece landed as an undo item instead of vanishing"
    )
    assert len(second.history.undo_items()) == second_steps, (
        "the document switched to must not be touched by the switch away"
    )


def test_deleting_the_commit_lets_a_floating_piece_vanish(window, sample_png, monkeypatch):
    """Literal revert-and-recheck for the control above, per this repo's own
    standing instruction to verify a positive control by breaking the fix
    and watching it fail rather than by reading it. Stands in for editing
    `activate_document`'s source and reverting it: patching `commit_tool` to
    a no-op removes exactly the one line the control is protecting.
    """
    window.load_path(sample_png)
    window.new_file()
    window.activate_document(0)
    first = window.document
    _float_a_piece(window)
    steps = len(first.history.undo_items())
    monkeypatch.setattr(window.canvas, "commit_tool", lambda: None)

    window.activate_document(1)

    assert len(first.history.undo_items()) == steps, (
        "with commit_tool removed, the piece must vanish with nothing "
        "recorded to recover it"
    )


def test_activate_document_restores_the_outgoing_zoom_and_scroll_on_return(
    window, sample_png
):
    """The second control for active-document switching: switch away and back, and
    the zoom index and both scroll values must be the ones left behind, not
    defaults and not the incoming document's own last state.
    """
    window.load_path(sample_png)
    window.new_file()
    window.activate_document(0)

    # Move off whatever `set_document`'s own auto-fit picked, to a value
    # distinguishable from every other zoom step in play.
    target_index = 0 if window.canvas.zoom_index != 0 else len(ZOOM_STEPS) - 1
    window.canvas.set_zoom_index(target_index)
    window.canvas.horizontalScrollBar().setValue(3)
    window.canvas.verticalScrollBar().setValue(2)
    saved_zoom = window.canvas.zoom_index
    saved_scroll = (
        window.canvas.horizontalScrollBar().value(),
        window.canvas.verticalScrollBar().value(),
    )

    window.activate_document(1)
    # A different zoom on the second document, so a restore that accidentally
    # carried the *incoming* document's own last state instead of the first
    # document's saved one would be caught rather than accidentally matching.
    other_index = 0 if saved_zoom != 0 else len(ZOOM_STEPS) - 1
    window.canvas.set_zoom_index(other_index)
    window.canvas.horizontalScrollBar().setValue(0)
    window.canvas.verticalScrollBar().setValue(0)

    window.activate_document(0)

    assert window.canvas.zoom_index == saved_zoom
    assert (
        window.canvas.horizontalScrollBar().value(),
        window.canvas.verticalScrollBar().value(),
    ) == saved_scroll


def test_activate_document_is_a_no_op_on_the_already_active_entry(window, sample_png):
    """Not a positive control, but the guard `activate_document` needs to
    avoid resetting the view every time it is called on the entry already
    showing (a click on the already-active thumbnail, say)."""
    window.load_path(sample_png)
    target_index = 0 if window.canvas.zoom_index != 0 else len(ZOOM_STEPS) - 1
    window.canvas.set_zoom_index(target_index)
    window.canvas.horizontalScrollBar().setValue(2)
    zoom_before = window.canvas.zoom_index
    scroll_before = (
        window.canvas.horizontalScrollBar().value(),
        window.canvas.verticalScrollBar().value(),
    )

    window.activate_document(0)

    assert window.canvas.zoom_index == zoom_before
    assert (
        window.canvas.horizontalScrollBar().value(),
        window.canvas.verticalScrollBar().value(),
    ) == scroll_before


def test_switch_to_open_entry_routes_through_activate_document(
    persistent_window, sample_png
):
    """`load_path`'s reactivation of an already-open path (with the
    `reopen_activates_existing` preference on) goes through the one funnel
    rather than a second, subtly different switch path, so `commit_tool`
    fires on the way. The floating piece sits on `second` (the document
    being switched *away* from), not on the reactivated entry, or
    reactivating index 0 while it is already active would be a no-op that
    never reaches `commit_tool` at all.
    """
    window = persistent_window
    window.set_reopen_activates_existing(True)
    window.load_path(sample_png)
    first = window.document
    window.new_file()
    second = window.document
    _float_a_piece(window)
    steps = len(second.history.undo_items())

    window.load_path(sample_png)

    assert len(window._docset) == 2, "must reactivate, not load a second copy"
    assert window._docset.active.document is first
    assert len(second.history.undo_items()) == steps + 1, (
        "load_path's reactivation must commit a live tool on the document "
        "switched away from"
    )


# ----------------------------------------------------------------------
# Ctrl+Tab / Ctrl+Shift+Tab document cycling
# ----------------------------------------------------------------------


def test_next_document_command_cycles_forward_and_wraps(window, sample_png):
    """The first control for document cycling: three documents, `Ctrl+Tab`
    three times, and the active index must return to where it started -
    proof the wrap survives composing `DocumentSet.cycle` with
    `activate_document`.
    """
    window.load_path(sample_png)
    window.new_file()
    window.new_file()
    window.activate_document(0)
    start = window._docset.active.document

    window._next_document_command()
    assert window._docset.active.document is not start
    window._next_document_command()
    window._next_document_command()

    assert window._docset.active.document is start


def test_previous_document_command_cycles_backward_and_wraps(window, sample_png):
    """`Ctrl+Shift+Tab`'s own direction, not merely the reverse read of the
    forward control above."""
    window.load_path(sample_png)
    window.new_file()
    window.new_file()
    window.activate_document(0)
    start = window._docset.active.document

    window._previous_document_command()
    assert window._docset.active.document is not start
    window._previous_document_command()
    window._previous_document_command()

    assert window._docset.active.document is start


def test_next_document_command_is_a_no_op_below_two_documents(window, sample_png):
    """`DocumentSet.cycle` is already a no-op below two documents; the
    handler must not disturb the active document when there is only one."""
    window.load_path(sample_png)
    start = window._docset.active.document

    window._next_document_command()

    assert window._docset.active.document is start
    assert len(window._docset) == 1


def test_next_document_command_routes_through_activate_document(window, sample_png):
    """Cycling must produce the same effect a direct `activate_document`
    call would, not a second, divergent switch path: a live tool on the
    outgoing document has to be committed, exactly as the first switching
    control already checks for a direct call. Calling `DocumentSet.cycle`
    alone (bypassing the funnel) would leave the piece to `cancel_stroke`
    instead.
    """
    window.load_path(sample_png)
    window.new_file()
    window.activate_document(0)
    first = window.document
    _float_a_piece(window)
    assert window.canvas.tool_is_live
    steps = len(first.history.undo_items())

    window._next_document_command()

    assert window._docset.active.document is not first
    assert len(first.history.undo_items()) == steps + 1, (
        "the floating piece must land as an undo item, the same as a direct "
        "activate_document call"
    )


def test_document_cycling_actions_are_disabled_with_one_document(window, sample_png):
    """The second control for document cycling: one document open, both
    cycling actions disabled - they gate on `len(docset) >= 2`, not on
    `has_document` alone, since a single open document has nowhere to cycle
    to."""
    window.load_path(sample_png)

    assert window._actions["file-next-document"].isEnabled() is False
    assert window._actions["file-previous-document"].isEnabled() is False


def test_document_cycling_actions_enable_with_a_second_document(window, sample_png):
    window.load_path(sample_png)
    assert window._actions["file-next-document"].isEnabled() is False

    window.new_file()

    assert window._actions["file-next-document"].isEnabled() is True
    assert window._actions["file-previous-document"].isEnabled() is True


def test_ctrl_tab_switches_the_document_even_with_a_tabified_docks_tab_focused(
    window, sample_png
):
    """The eyes-on ask: does
    `Ctrl+Tab` switch the *document* when a tabified dock's own tab bar has
    keyboard focus, rather than being swallowed as `QTabBar`'s built-in
    `QKeySequence.NextChild` binding? Measured through a real `QTest`
    dispatch at the tab bar, not eyeballed. `file-next-document`'s
    `Qt.WindowShortcut` context wins: the tab bar's own current index is
    unmoved, and the active document has cycled."""
    window.show()
    window.load_path(sample_png)
    window.new_file()
    window.activate_document(0)
    start = window._docset.active.document

    window.tabifyDockWidget(window.tools_panel, window.colour_dock)
    QApplication.instance().processEvents()
    tab_bar = window.tools_panel.parent().findChild(QTabBar)
    assert tab_bar is not None
    tab_bar.setFocus(Qt.OtherFocusReason)
    QApplication.instance().processEvents()
    tab_bar_index_before = tab_bar.currentIndex()

    QTest.keyClick(tab_bar, Qt.Key_Tab, Qt.ControlModifier)

    assert window._docset.active.document is not start
    assert tab_bar.currentIndex() == tab_bar_index_before


# ----------------------------------------------------------------------
# Closing one document, several open
# ----------------------------------------------------------------------


def test_ctrl_w_closes_only_the_active_document_with_several_open(
    window, sample_png, tmp_path
):
    """The gap this fixes: `close_file()` used to empty the whole set
    unconditionally, correct only because there was never more than one
    document open before New and Open became additive. `_close_file_
    command` now routes through `close_document` on the active entry alone.
    """
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.load_path(second)
    assert len(window._docset) == 2

    window._close_file_command()

    assert len(window._docset) == 1
    assert window._docset[0].path == sample_png


def test_close_document_closes_only_the_targeted_entry(window, sample_png):
    window.load_path(sample_png)
    window.new_file()
    first = window._docset[0].document

    window.close_document(1)

    assert len(window._docset) == 1
    assert window._docset[0].document is first


def test_close_document_refused_leaves_the_set_untouched(window, sample_png, prompt):
    window.load_path(sample_png)
    window.new_file()
    _dirty(window)
    prompt.answer = main_window.prompts.Decision.CANCEL

    window.close_document(1)

    assert prompt.calls == 1
    assert len(window._docset) == 2


def test_close_document_on_a_non_active_dirty_entry_names_that_entrys_file(
    window, sample_png, tmp_path, prompt
):
    """The third control for closing with several documents open: `_may_discard_entry` must read
    `entry.path`, not `self._path` (the currently *active* document's path),
    or a close-x click on a background tab would prompt about the wrong
    file entirely.
    """
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.load_path(second)
    assert window._docset.active.path == second

    # Dirty the non-active entry (sample.png, index 0) without it ever being
    # on screen: activate to write the edit in, then switch back to `second`
    # before closing it, matching a click on a background tab's close-x.
    window.activate_document(0)
    _dirty(window)
    window.activate_document(1)
    assert window._docset.active.path == second

    window.close_document(0)

    assert prompt.names == ["sample.png"]
    assert window._docset.active.path == second
    assert window.canvas.document is window._docset.active.document


def test_close_document_save_on_a_non_active_entry_leaves_the_canvas_on_the_survivor(
    window, sample_png, tmp_path, prompt
):
    """`_may_discard_entry`'s SAVE branch activates a non-active `entry`
    before saving it, so `close_document`'s own `was_active` check has to be
    read *after* that call returns, not before - hoisting it above
    `_may_discard_entry` would leave the canvas bound to the document just
    removed from the set instead of rebinding it to the survivor.
    """
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.load_path(second)
    window.activate_document(0)
    _dirty(window)
    window.activate_document(1)
    assert window._docset.active.path == second
    prompt.answer = main_window.prompts.Decision.SAVE

    window.close_document(0)

    assert len(window._docset) == 1
    assert window._docset.active.path == second
    assert window.canvas.document is window._docset.active.document


def test_confirm_discard_off_does_not_commit_an_unrelated_active_tool(
    persistent_window, sample_png, tmp_path
):
    """A deliberate departure from a literal reading of the single-document
    original: `_may_discard_entry`'s `confirm_discard`-off branch commits
    only the *active* entry's tool. A tool can only be live on the document
    actually on screen, so committing unconditionally here would land
    whatever the active tab's tool is holding as a side effect of closing an
    unrelated, non-active one.
    """
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    persistent_window.load_path(sample_png)
    persistent_window.load_path(second)
    persistent_window.set_confirm_discard(False)
    persistent_window.activate_document(1)
    _float_a_piece(persistent_window)
    assert persistent_window.canvas.tool_is_live

    persistent_window.close_document(0)  # sample.png, non-active, clean

    assert persistent_window.canvas.tool_is_live, (
        "closing an unrelated tab must not commit the active tab's live tool"
    )


def test_close_document_on_the_only_entry_matches_the_old_close_file_behaviour(
    window, sample_png
):
    """Closing the last open entry folds into `close_file`, so it must produce
    exactly what `close_file` always has for the single-document case."""
    window.load_path(sample_png)

    window.close_document(0)

    assert window.document is None
    assert window.canvas.document is None
    assert window.windowTitle() == "daubED"
    assert len(window._docset) == 0


def test_close_document_on_the_only_entry_paints_the_no_documents_placeholder(
    window, sample_png
):
    """Reuses the strip tests' own rendered-placeholder control rather than
    inventing a second one."""
    window.load_path(sample_png)
    window.close_document(0)

    strip = window.document_strip
    strip.resize(300, 60)
    image = QImage(strip._content.size(), QImage.Format_ARGB32)
    image.fill(0)
    strip._content.render(image)
    colours = {
        image.pixel(x, y)
        for x in range(image.width())
        for y in range(image.height())
    }
    assert len(colours) > 1
    assert NO_DOCUMENTS_TEXT  # sanity: the constant is not empty


# ----------------------------------------------------------------------
# Click-to-switch and the close-x, wired at the window level
# ----------------------------------------------------------------------


def test_a_click_signal_on_a_non_active_thumbnail_switches_via_activate_document(
    window, sample_png
):
    window.load_path(sample_png)
    window.new_file()
    assert window._docset.active_index == 1

    window.document_strip.documentActivated.emit(0)

    assert window._docset.active_index == 0
    assert len(window._docset) == 2, "a click must switch, never close"


def test_a_close_signal_routes_to_close_document_not_activate_document(
    window, sample_png
):
    window.load_path(sample_png)
    window.new_file()
    assert len(window._docset) == 2

    window.document_strip.documentCloseRequested.emit(1)

    assert len(window._docset) == 1
    assert window._docset.active.path == sample_png


def test_a_reorder_signal_rearranges_the_set_and_refreshes_the_strip(
    window, sample_png, monkeypatch
):
    """Driven through the window, not by calling `strip.refresh` in the test.

    The refresh half has to be a spy rather than an order assertion:
    `refresh` keeps the docset by reference and `_cell_rects` re-derives every
    cell on each paint, so the strip's cells follow the new order whether or
    not it was ever called.
    """
    window.load_path(sample_png)
    window.new_file()
    window.new_file()
    first, second, third = list(window._docset)
    window._docset.activate(0)

    calls = []
    original = window.document_strip.refresh
    monkeypatch.setattr(
        window.document_strip,
        "refresh",
        lambda *args, **kwargs: (calls.append(1), original(*args, **kwargs))[1],
    )

    window.document_strip.reorderRequested.emit([first.uid], third.uid)

    assert list(window._docset) == [second, first, third]
    assert window._docset.active is first
    assert calls, "the strip was never refreshed"


# ----------------------------------------------------------------------
# closeEvent: prompt per dirty file, in strip order
# ----------------------------------------------------------------------


def test_closing_the_window_prompts_once_per_dirty_document_in_strip_order(
    window, sample_png, tmp_path, prompt
):
    """The first control for closing with several documents open: two dirty documents, one
    `window.close()`, and `closeEvent` must prompt once per dirty entry in
    strip order, never stopping after the first. The suite-wide recorder
    answers the several-images question with Review Each, which is this loop.
    """
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    _dirty(window)
    window.load_path(second)
    _dirty(window)
    prompt.answer = prompts.Decision.DISCARD

    window.close()

    assert prompt.calls == 2
    assert prompt.names == ["sample.png", "second.png"]


def test_cancel_during_quit_leaves_everything_open_and_the_layout_unwritten(
    qapp, sample_png, tmp_path, prompt, settings, monkeypatch
):
    """The second control for closing with several documents open. Three documents, the middle
    one dirty, Cancel on its prompt: the window must stay open, nothing may
    be removed from the set, and - the sharp one - the layout must not be
    written, or a window that stayed open would have written state for a
    session that never actually closed.
    """
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    third = tmp_path / "third.png"
    third.write_bytes(sample_png.read_bytes())
    win = MainWindow(settings=settings)
    save_calls = []
    monkeypatch.setattr(
        settings, "save_window", lambda w, *_: (save_calls.append(w), True)[1]
    )
    try:
        win.load_path(sample_png)
        win.load_path(second)
        _dirty(win)
        win.load_path(third)
        win.activate_document(0)  # the active entry need not be the dirty one
        prompt.answer = prompts.Decision.CANCEL

        accepted = win.close()

        assert accepted is False
        assert win.document is not None
        assert prompt.calls == 1
        assert len(win._docset) == 3
        assert save_calls == [], "a refused close must not write the layout"
    finally:
        prompt.answer = prompts.Decision.DISCARD
        win.close()
        win.deleteLater()


def test_quitting_with_three_dirty_documents_cancel_on_the_third_leaves_all_open(
    window, sample_png, tmp_path, monkeypatch
):
    """The eyes-on ask, as one
    scenario rather than the two pieces the controls above prove separately:
    three dirty documents, Cancel on the *third* prompt. The two-document
    ordering control above already proves prompts fire in strip order; the
    one-of-three Cancel control above already proves a mid-sequence Cancel
    aborts cleanly. Neither exercises Cancel landing on the *last* prompt,
    where a fencepost error in the loop bound would most plausibly hide."""
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    third = tmp_path / "third.png"
    third.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    _dirty(window)
    window.load_path(second)
    _dirty(window)
    window.load_path(third)
    _dirty(window)

    scripted = [prompts.Decision.DISCARD, prompts.Decision.DISCARD, prompts.Decision.CANCEL]
    names = []

    def sequenced_confirm_discard(parent, name):
        names.append(name)
        # Falls back to DISCARD once the script is exhausted, the same
        # safety-net reasoning `conftest.py`'s own recorder documents: the
        # `window` fixture's teardown calls `close()` again after this test
        # returns, and that call must not crash looking up a 4th answer.
        return scripted.pop(0) if scripted else prompts.Decision.DISCARD

    monkeypatch.setattr(prompts, "confirm_discard", sequenced_confirm_discard)

    accepted = window.close()

    assert accepted is False
    assert names == ["sample.png", "second.png", "third.png"]
    assert len(window._docset) == 3


def _two_dirty(window, sample_png, tmp_path):
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    _dirty(window)
    window.load_path(second)
    _dirty(window)
    return second


def test_discard_all_at_quit_closes_with_no_prompt_per_image(
    window, sample_png, tmp_path, prompt, quit_many_prompt
):
    _two_dirty(window, sample_png, tmp_path)
    quit_many_prompt.choice = prompts.QuitChoice.DISCARD_ALL

    assert window.close() is True
    assert quit_many_prompt.name_lists == [["sample.png", "second.png"]]
    assert quit_many_prompt.confirm_counts == [2]
    assert prompt.calls == 0


def test_discard_all_declined_on_the_second_question_keeps_the_window_open(
    window, sample_png, tmp_path, prompt, quit_many_prompt
):
    _two_dirty(window, sample_png, tmp_path)
    quit_many_prompt.choice = prompts.QuitChoice.DISCARD_ALL
    quit_many_prompt.confirm = False

    assert window.close() is False
    assert len(window._docset) == 2
    assert prompt.calls == 0


def test_cancel_on_the_quit_question_keeps_the_window_open(
    window, sample_png, tmp_path, prompt, quit_many_prompt
):
    _two_dirty(window, sample_png, tmp_path)
    quit_many_prompt.choice = prompts.QuitChoice.CANCEL

    assert window.close() is False
    assert len(window._docset) == 2
    assert prompt.calls == 0


def test_save_all_at_quit_saves_every_dirty_image_then_closes(
    window, sample_png, tmp_path, prompt, quit_many_prompt
):
    _two_dirty(window, sample_png, tmp_path)
    quit_many_prompt.choice = prompts.QuitChoice.SAVE_ALL

    assert window.close() is True
    assert all(entry.document.history.is_clean for entry in window._docset)
    assert prompt.calls == 0


def test_a_refused_save_during_save_all_aborts_the_quit(
    window, sample_png, tmp_path, prompt, quit_many_prompt, monkeypatch
):
    _two_dirty(window, sample_png, tmp_path)
    quit_many_prompt.choice = prompts.QuitChoice.SAVE_ALL
    monkeypatch.setattr(window, "save_file", lambda: False)

    assert window.close() is False
    assert len(window._docset) == 2
    assert prompt.calls == 0


def test_one_dirty_image_never_sees_the_several_images_question(
    window, sample_png, tmp_path, prompt, quit_many_prompt
):
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    _dirty(window)
    window.load_path(second)

    window.close()

    assert quit_many_prompt.name_lists == []
    assert prompt.names == ["sample.png"]


def test_the_prompt_preference_off_skips_the_several_images_question(
    window, sample_png, tmp_path, prompt, quit_many_prompt, monkeypatch
):
    _two_dirty(window, sample_png, tmp_path)
    monkeypatch.setattr(type(window), "confirm_discard", property(lambda self: False))

    assert window.close() is True
    assert quit_many_prompt.name_lists == []
    assert prompt.calls == 0


def test_closing_documents_drops_references_immediately_with_no_gc(
    window, sample_png, tmp_path
):
    """The deterministic-teardown control. No
    `gc.collect()` anywhere: CPython's refcounting must drop the closed
    entry, and (closing the active entry every time here) the outgoing
    compositor, the instant `close_document` returns.
    """
    for n in range(3):
        path = tmp_path / f"doc{n}.png"
        path.write_bytes(sample_png.read_bytes())
        window.load_path(path)
    assert len(window._docset) == 3

    while len(window._docset) > 0:
        index = window._docset.active_index
        entry = window._docset[index]
        entry_ref = weakref.ref(entry)
        compositor_ref = weakref.ref(window.canvas.compositor)
        del entry

        window.close_document(index)

        assert entry_ref() is None, "the closed OpenDocument must not survive"
        assert compositor_ref() is None, (
            "the outgoing compositor must not survive the rebind"
        )


def test_close_entries_unasked_survives_descending_index_removal(
    window, sample_png, tmp_path
):
    """**Positive control.** Three entries, the first active; closing the
    first and third by uid must leave the second as the sole survivor, on
    the canvas, with the strip showing exactly one cell.

    `_close_entries_unasked` is called directly rather than through
    `close_document`, which only ever closes one entry at a time and so
    cannot exercise the index-shift this control is about; `close_group`
    (the Close Group command itself) is `_close_entries_unasked`'s other
    caller and is the one that actually needs more than one uid closed at
    once.

    Verified red-then-green: iterating `closing_indices` in ascending order
    instead of descending turns this red. `DocumentSet.remove_at` shifts
    every later index down by one as it removes, so removing index 0 first
    means index 2 (originally the third entry) has already slid down to
    index 1 by the time the loop reaches it: it closes the second entry
    instead of the third, leaving the *third* as the wrongly-surviving
    entry rather than the second.
    """
    a = sample_png
    b = tmp_path / "b.png"
    b.write_bytes(sample_png.read_bytes())
    c = tmp_path / "c.png"
    c.write_bytes(sample_png.read_bytes())
    window.load_path(a)
    window.load_path(b)
    window.load_path(c)
    window.activate_document(0)
    uid_a, uid_b, uid_c = (entry.uid for entry in window._docset)

    window._close_entries_unasked({uid_a, uid_c})

    assert len(window._docset) == 1
    assert window._docset[0].uid == uid_b
    assert window._docset.active.uid == uid_b
    assert window.canvas.document is window._docset[0].document
    assert len(list(window.document_strip._content._cell_rects())) == 1


def test_closing_a_non_active_entry_drops_its_reference_immediately_with_no_gc(
    window, sample_png, tmp_path
):
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.load_path(second)
    window.activate_document(1)
    entry_ref = weakref.ref(window._docset[0])

    window.close_document(0)

    assert entry_ref() is None


def test_close_document_evicts_the_thumbnail_cache_entry(window, sample_png, tmp_path):
    """A closed entry's cached thumbnail is gone by the time `close_document`
    returns.

    **Not a discriminating positive control**, despite the shape: dropping
    `self.document_strip.discard(entry.uid)` from `_close_entries_unasked`
    does *not* turn this red. Every branch of `_close_entries_unasked` ends
    in a `document_strip.refresh` call within the same synchronous
    invocation (directly, or through `_rebind_canvas_to` /
    `_after_history_change` / `_refresh_title`, or through `close_file`),
    and `_StripCanvas._sync_cache`'s own lazy prune already drops any uid
    absent from the live `DocumentSet` before that refresh returns. So the
    explicit `discard` call is observably redundant from outside this
    method in every reachable path, a property that predates the
    multi-document close refactor rather than being introduced by it. This
    test still earns its keep as ordinary regression coverage (the cache
    really must not hold a closed uid), just not as a teardown control; see
    the two weakref tests above for what *does* discriminate this refactor
    (`compositor_ref() is None`, verified red by removing
    `self.canvas.set_document(incoming.document)` from the
    `elif active_uid in uids:` branch and watching it fail).
    """
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(sample_png)
    window.load_path(second)
    window.activate_document(0)
    closed_uid = window._docset[0].uid
    window.document_strip.refresh(window._docset, window.canvas.compositor, False)
    assert closed_uid in window.document_strip._content._cache

    window.close_document(0)

    assert closed_uid not in window.document_strip._content._cache


# ----------------------------------------------------------------------
# Import from File
# ----------------------------------------------------------------------


def _indexed_source_doc(size=Size(8, 6), fill_value=1):
    """A document sharing `_indexed_document`'s exact palette, so importing it
    into a `sample_png`-loaded window is the free identical-palette path."""
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    return Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[
            Layer(
                pixels=np.full((size.h, size.w), fill_value, dtype=np.uint8),
                name="Imported",
            )
        ],
        palette=Palette(entries=entries, trns_length=3),
    )


def _rgba_source_doc(size=Size(4, 3), fill=(10, 20, 30, 255)):
    pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    pixels[:, :] = fill
    return Document(
        size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="Imported")]
    )


def test_import_layers_is_gated_like_add_layer(window, sample_png):
    action = window._actions["layer-import"]
    assert action.isEnabled() is False  # no document

    window.load_path(sample_png)
    assert action.isEnabled() is True

    opaque = np.array(
        [[0, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    window.document.palette = Palette(entries=opaque, trns_length=None)
    window._update_document_actions()
    assert action.isEnabled() is False
    assert action.statusTip() == main_window.NO_TRANSPARENT_INDEX


def test_import_layers_does_nothing_when_the_dialog_is_cancelled(
    window, sample_png, open_dialog
):
    window.load_path(sample_png)
    document = window.document
    open_dialog.answer = ("", "")

    window.import_layers()

    assert open_dialog.calls == 1
    assert len(document.layers) == 1
    assert document.history.can_undo is False


def test_import_layers_lands_a_matching_source_flat_above_the_active_layer(
    window, sample_png, open_dialog, tmp_path
):
    """Landed flat, not floating: `MoveTool` holds exactly one `_source`, so a
    floating piece could not express what an import brings in."""
    window.load_path(sample_png)
    document = window.document
    source_path = tmp_path / "source.png"
    png_doc.save(_indexed_source_doc(fill_value=1), source_path)
    open_dialog.answer = (str(source_path), "")

    window.import_layers()

    assert len(document.layers) == 2
    assert document.active_index == 1
    assert document.history.undo_description == "Import Layers"
    assert np.all(document.layers[1].pixels == 1)
    document.validate()


def test_import_layers_over_size_keep_clips_without_growing_the_canvas(
    window, sample_png, open_dialog, canvas_fit_prompt, tmp_path
):
    window.load_path(sample_png)
    document = window.document
    bigger = Size(document.size.w + 4, document.size.h + 2)
    source_path = tmp_path / "bigger.png"
    png_doc.save(_indexed_source_doc(size=bigger, fill_value=2), source_path)
    open_dialog.answer = (str(source_path), "")
    canvas_fit_prompt.answer = prompts.CanvasFit.KEEP

    window.import_layers()

    assert canvas_fit_prompt.calls == 1
    assert document.size == Size(8, 6), "Keep must not change the canvas"
    assert document.layers[1].pixels.shape == (6, 8)
    document.validate()


def test_import_layers_over_size_expand_grows_the_canvas_as_a_separate_step(
    window, sample_png, open_dialog, canvas_fit_prompt, tmp_path
):
    """Two history items, deliberately: an expand and an import each did
    something visible, so undo has to be able to take them back one at a
    time, the same reasoning `paste`'s own convert-then-adopt already rests
    on."""
    window.load_path(sample_png)
    document = window.document
    bigger = Size(document.size.w + 4, document.size.h + 2)
    source_path = tmp_path / "bigger.png"
    png_doc.save(_indexed_source_doc(size=bigger, fill_value=2), source_path)
    open_dialog.answer = (str(source_path), "")
    canvas_fit_prompt.answer = prompts.CanvasFit.EXPAND

    window.import_layers()

    assert document.size == bigger
    assert len(document.layers) == 2
    assert document.history.undo_description == "Import Layers"

    window.undo()
    assert len(document.layers) == 1
    assert document.size == bigger, "the canvas expand is its own, still-applied step"
    assert document.history.undo_description == "Expand Canvas"

    window.undo()
    assert document.size == Size(8, 6)
    document.validate()


def test_import_layers_expand_leaves_the_targets_own_offsets_untouched(
    window, sample_png, open_dialog, canvas_fit_prompt, tmp_path
):
    """The control import's expand path rests on. `geom_ops.canvas_resized`
    really can move content and its `grAb` offset with it, unlike the
    earlier, now-moot "anchor is top left" reasoning: import must ask for the one anchor
    (`Anchor.TOP_LEFT`) that leaves the *target's* own offset alone. The
    source's own offsets are a separate, deliberately dropped loss, asserted
    below."""
    window.load_path(sample_png)
    document = window.document
    commands.set_offsets(document, Point(3, -2))
    bigger = Size(document.size.w + 4, document.size.h + 2)
    source_path = tmp_path / "bigger.png"
    png_doc.save(_indexed_source_doc(size=bigger, fill_value=2), source_path)
    open_dialog.answer = (str(source_path), "")
    canvas_fit_prompt.answer = prompts.CanvasFit.EXPAND

    window.import_layers()

    assert document.offsets == Point(3, -2)
    document.validate()


def test_import_layers_over_size_cancel_changes_nothing(
    window, sample_png, open_dialog, canvas_fit_prompt, tmp_path
):
    window.load_path(sample_png)
    document = window.document
    bigger = Size(document.size.w + 4, document.size.h + 2)
    source_path = tmp_path / "bigger.png"
    png_doc.save(_indexed_source_doc(size=bigger, fill_value=2), source_path)
    open_dialog.answer = (str(source_path), "")
    canvas_fit_prompt.answer = prompts.CanvasFit.CANCEL

    window.import_layers()

    assert document.size == Size(8, 6)
    assert len(document.layers) == 1
    assert document.history.can_undo is False


def test_import_layers_offers_truecolour_conversion_on_a_colour_refusal(
    window, sample_png, open_dialog, monkeypatch, tmp_path
):
    window.load_path(sample_png)
    document = window.document
    source_path = tmp_path / "truecolour.png"
    png_doc.save(_rgba_source_doc(fill=(10, 20, 30, 255)), source_path)
    open_dialog.answer = (str(source_path), "")
    monkeypatch.setattr(
        main_window.MainWindow, "_offer_truecolour_paste", lambda self, refusal: True
    )

    window.import_layers()

    assert document.kind is PixelKind.RGBA8
    assert len(document.layers) == 2
    document.validate()


def test_import_layers_declining_the_conversion_leaves_the_document_untouched(
    window, sample_png, open_dialog, monkeypatch, tmp_path
):
    window.load_path(sample_png)
    document = window.document
    source_path = tmp_path / "truecolour.png"
    png_doc.save(_rgba_source_doc(fill=(10, 20, 30, 255)), source_path)
    open_dialog.answer = (str(source_path), "")
    monkeypatch.setattr(
        main_window.MainWindow, "_offer_truecolour_paste", lambda self, refusal: False
    )

    window.import_layers()

    assert document.kind is PixelKind.INDEX8
    assert len(document.layers) == 1


def test_import_layers_reports_the_sources_dropped_offsets_on_the_status_bar(
    window, sample_png, open_dialog, tmp_path
):
    window.load_path(sample_png)
    source = _indexed_source_doc(fill_value=1)
    source.offsets = Point(5, -7)
    source_path = tmp_path / "with_offsets.png"
    png_doc.save(source, source_path)
    open_dialog.answer = (str(source_path), "")

    window.import_layers()

    assert "5" in window.status_message
    assert "-7" in window.status_message


# ----------------------------------------------------------------------
# Import Sprite Sheet and Slice into Layers
# ----------------------------------------------------------------------


def _four_cell_sheet(cell=Size(4, 6), kind=PixelKind.INDEX8):
    """Four cells side by side, each told apart by its fill: cell n carries
    index (or red) n in its top-left pixel over a body of 1."""
    width, height = cell.w * 4, cell.h
    if kind is PixelKind.INDEX8:
        source = _indexed_source_doc(size=Size(width, height), fill_value=1)
        for n in range(4):
            source.layers[0].pixels[0, n * cell.w] = n % 3
        return source
    source = _rgba_source_doc(size=Size(width, height), fill=(10, 20, 30, 255))
    for n in range(4):
        source.layers[0].pixels[0, n * cell.w] = (n, 0, 0, 255)
    return source


def _answer_sheet_dialog(monkeypatch, cell, *, skip_empty=True, accept=True):
    """Fill the grid dialog and close it without showing it: an unanswered
    modal under offscreen aborts the pytest process."""
    asked = []

    def _exec(self):
        asked.append(self.windowTitle())
        self.cell_w.setValue(cell.w)
        self.cell_h.setValue(cell.h)
        self.skip_empty_box.setChecked(skip_empty)
        return SheetSliceDialog.Accepted if accept else SheetSliceDialog.Rejected

    monkeypatch.setattr(SheetSliceDialog, "exec_", _exec)
    return asked


def test_import_sprite_sheet_lands_every_cell_as_one_undo_step(
    window, sample_png, open_dialog, monkeypatch, tmp_path
):
    window.load_path(sample_png)
    document = window.document
    sheet_path = tmp_path / "walk.png"
    png_doc.save(_four_cell_sheet(), sheet_path)
    open_dialog.answer = (str(sheet_path), "")
    asked = _answer_sheet_dialog(monkeypatch, Size(4, 6))

    window.import_sprite_sheet()

    assert asked == ["Import Sprite Sheet"]
    assert [layer.name for layer in document.layers[1:]] == [
        "walk 1", "walk 2", "walk 3", "walk 4"
    ]
    assert [int(layer.pixels[0, 0]) for layer in document.layers[1:]] == [0, 1, 2, 0]
    assert document.history.undo_description == "Import Layers"
    document.validate()

    window.undo()
    assert len(document.layers) == 1


def test_import_sprite_sheet_by_detection_lands_each_sprite_in_one_undo_step(
    window, sample_png, open_dialog, monkeypatch, tmp_path
):
    """Three sprites at irregular spots on a 20x10 sheet over the transparent
    index 0; the shared cell is 5x5, the largest width by the largest height."""
    window.load_path(sample_png)
    document = window.document
    source = _indexed_source_doc(size=Size(20, 10), fill_value=0)
    sprites = [Rect(1, 1, 3, 4), Rect(7, 2, 2, 5), Rect(13, 2, 5, 3)]
    for value, rect in zip((1, 2, 1), sprites):
        source.layers[0].pixels[rect.slices()] = value
    sheet_path = tmp_path / "walk.png"
    png_doc.save(source, sheet_path)
    open_dialog.answer = (str(sheet_path), "")

    def _exec(self):
        self.by_detection_radio.setChecked(True)
        return SheetSliceDialog.Accepted

    monkeypatch.setattr(SheetSliceDialog, "exec_", _exec)
    window.import_sprite_sheet()

    added = document.layers[1:]
    assert [layer.name for layer in added] == ["walk 1", "walk 2", "walk 3"]
    # Bottom centre in a 5x5 cell, the cell at the canvas's top left.
    expected = [Rect(1, 1, 3, 4), Rect(1, 0, 2, 5), Rect(0, 2, 5, 3)]
    for layer, rect in zip(added, expected):
        ys, xs = np.nonzero(layer.pixels)
        assert Rect.from_bounds(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) == rect
        assert np.count_nonzero(layer.pixels) == rect.w * rect.h
    assert document.history.undo_description == "Import Layers"
    document.validate()

    window.undo()
    assert len(document.layers) == 1


def test_import_sprite_sheet_cell_larger_than_the_canvas_asks_how_to_fit(
    window, sample_png, open_dialog, canvas_fit_prompt, monkeypatch, tmp_path
):
    window.load_path(sample_png)
    sheet_path = tmp_path / "big.png"
    png_doc.save(_four_cell_sheet(cell=Size(12, 9)), sheet_path)
    open_dialog.answer = (str(sheet_path), "")
    _answer_sheet_dialog(monkeypatch, Size(12, 9))

    window.import_sprite_sheet()

    assert canvas_fit_prompt.calls == 1


@pytest.mark.parametrize("answer", ["KEEP", "EXPAND"])
def test_after_the_fit_prompt_one_undo_removes_every_cell(
    window, sample_png, open_dialog, canvas_fit_prompt, monkeypatch, tmp_path, answer
):
    """Expand is its own item before the import, so a second undo is what
    restores the canvas size."""
    from daubed.ui import prompts

    canvas_fit_prompt.answer = getattr(prompts.CanvasFit, answer)
    window.load_path(sample_png)
    document = window.document
    original = document.size
    sheet_path = tmp_path / "big.png"
    png_doc.save(_four_cell_sheet(cell=Size(12, 9)), sheet_path)
    open_dialog.answer = (str(sheet_path), "")
    _answer_sheet_dialog(monkeypatch, Size(12, 9))

    window.import_sprite_sheet()

    assert canvas_fit_prompt.calls == 1
    assert len(document.layers) == 5
    grown = Size(max(original.w, 12), max(original.h, 9))
    assert document.size == (grown if answer == "EXPAND" else original)
    assert grown != original

    window.undo()
    assert len(document.layers) == 1
    if answer == "EXPAND":
        assert document.size == grown
        window.undo()
    assert document.size == original
    assert not document.history.can_undo


def test_import_sprite_sheet_offers_truecolour_on_a_colour_refusal(
    window, sample_png, open_dialog, monkeypatch, tmp_path
):
    window.load_path(sample_png)
    document = window.document
    sheet_path = tmp_path / "truecolour.png"
    png_doc.save(_four_cell_sheet(kind=PixelKind.RGBA8), sheet_path)
    open_dialog.answer = (str(sheet_path), "")
    _answer_sheet_dialog(monkeypatch, Size(4, 6))
    offered = []
    monkeypatch.setattr(
        main_window.MainWindow,
        "_offer_truecolour_paste",
        lambda self, refusal: offered.append(refusal) or True,
    )

    window.import_sprite_sheet()

    assert len(offered) == 1
    assert document.kind is PixelKind.RGBA8
    assert len(document.layers) == 5


def test_import_sprite_sheet_refuses_past_the_undo_budget_before_importing(
    window, sample_png, open_dialog, monkeypatch, tmp_path
):
    """Four 8x6 indexed layers are 192 bytes; a 191-byte budget refuses. The
    limit is patched down rather than a large sheet built."""
    window.load_path(sample_png)
    document = window.document
    sheet_path = tmp_path / "walk.png"
    png_doc.save(_four_cell_sheet(), sheet_path)
    open_dialog.answer = (str(sheet_path), "")
    _answer_sheet_dialog(monkeypatch, Size(4, 6))
    monkeypatch.setattr(history_stack, "MAX_BYTES", 191)

    window.import_sprite_sheet()

    assert len(document.layers) == 1
    assert document.history.can_undo is False
    assert "undo budget" in window.status_message


def test_import_sprite_sheet_at_the_budget_exactly_still_imports(
    window, sample_png, open_dialog, monkeypatch, tmp_path
):
    window.load_path(sample_png)
    sheet_path = tmp_path / "walk.png"
    png_doc.save(_four_cell_sheet(), sheet_path)
    open_dialog.answer = (str(sheet_path), "")
    _answer_sheet_dialog(monkeypatch, Size(4, 6))
    monkeypatch.setattr(history_stack, "MAX_BYTES", 192)

    window.import_sprite_sheet()

    assert len(window.document.layers) == 5


def test_import_sprite_sheet_cancelled_changes_nothing(
    window, sample_png, open_dialog, monkeypatch, tmp_path
):
    window.load_path(sample_png)
    document = window.document
    sheet_path = tmp_path / "walk.png"
    png_doc.save(_four_cell_sheet(), sheet_path)
    open_dialog.answer = (str(sheet_path), "")
    _answer_sheet_dialog(monkeypatch, Size(4, 6), accept=False)

    window.import_sprite_sheet()

    assert len(document.layers) == 1
    assert document.history.can_undo is False


def test_import_sprite_sheet_refuses_a_layered_file_without_opening_the_dialog(
    window, sample_png, open_dialog, monkeypatch, tmp_path
):
    window.load_path(sample_png)
    document = window.document
    animation = _indexed_document(layers=2)
    animation.layers[1].pixels[:] = 2
    gif_path = tmp_path / "anim.gif"
    gif_doc.save(animation, gif_path)
    open_dialog.answer = (str(gif_path), "")
    asked = _answer_sheet_dialog(monkeypatch, Size(4, 6))

    window.import_sprite_sheet()

    assert asked == []
    assert "flatten it before slicing" in window.status_message
    assert len(document.layers) == 1


def test_import_sprite_sheet_is_gated_like_import_from_file(window, sample_png):
    action = window._actions["layer-import-sheet"]
    assert action.isEnabled() is False

    window.load_path(sample_png)
    assert action.isEnabled() is True
    assert action.statusTip() == main_window.IMPORT_SHEET_TIP

    opaque = np.array(
        [[0, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    window.document.palette = Palette(entries=opaque, trns_length=None)
    window._update_document_actions()
    assert action.isEnabled() is False
    assert action.statusTip() == main_window.NO_TRANSPARENT_INDEX


def test_slice_into_layers_opens_a_new_image_and_leaves_the_sheet_alone(
    window, sample_png, monkeypatch
):
    window.load_path(sample_png)
    sheet_document = window.document
    before = sheet_document.layers[0].pixels.copy()
    asked = _answer_sheet_dialog(monkeypatch, Size(4, 6))

    window.slice_into_layers()

    sliced = window.document
    assert asked == ["Slice into Layers"]
    assert sliced is not sheet_document
    assert len(window._docset) == 2
    assert sliced.size == Size(4, 6)
    assert [layer.name for layer in sliced.layers] == ["sample 1", "sample 2"]
    assert np.array_equal(sliced.layers[0].pixels, before[:, :4])
    assert np.array_equal(sliced.layers[1].pixels, before[:, 4:])
    assert np.array_equal(sheet_document.layers[0].pixels, before)
    assert sheet_document.history.can_undo is False
    assert sheet_document.history.is_clean
    assert "New 4x6 image with 2 layers" in window.status_message


def test_slice_into_layers_mid_float_slices_the_landed_piece(
    window, sample_png, monkeypatch
):
    """A floating piece is part of the sheet the user sees, so it lands first
    and the slice reads it; slicing the pixels underneath would drop it."""
    window.load_path(sample_png)
    sheet_document = window.document
    before = sheet_document.layers[0].pixels.copy()
    _float_a_piece(window)
    _answer_sheet_dialog(monkeypatch, Size(4, 6))

    window.slice_into_layers()

    landed = sheet_document.layers[0].pixels
    assert not np.array_equal(landed, before), "the move must have changed the sheet"
    sliced = window.document
    assert np.array_equal(sliced.layers[0].pixels, landed[:, :4])
    assert np.array_equal(sliced.layers[1].pixels, landed[:, 4:])


def test_slice_into_layers_is_greyed_with_the_reason_on_a_layered_image(
    window, sample_png
):
    action = window._actions["image-slice-sheet"]
    assert action.isEnabled() is False

    window.load_path(sample_png)
    assert action.isEnabled() is True
    assert action.statusTip() == main_window.SLICE_SHEET_TIP

    window.add_layer()
    assert action.isEnabled() is False
    assert action.statusTip() == main_window.SLICE_NEEDS_ONE_LAYER


def _answer_pack_dialog(monkeypatch, columns, margin=(0, 0)):
    from daubed.ui.sheet_pack_dialog import SheetPackDialog

    def _exec(self):
        self.columns.setValue(columns)
        self.margin_x.setValue(margin[0])
        self.margin_y.setValue(margin[1])
        return SheetPackDialog.Accepted

    monkeypatch.setattr(SheetPackDialog, "exec_", _exec)


def test_pack_into_sheet_opens_a_new_image_and_leaves_the_source_alone(
    window, sample_png, monkeypatch
):
    window.load_path(sample_png)
    source = window.document
    window.add_layer()
    window.add_layer()
    source.history.mark_clean()
    frames = [layer.pixels.copy() for layer in source.layers]
    _answer_pack_dialog(monkeypatch, 2)

    window.pack_into_sheet()

    packed = window.document
    assert packed is not source
    assert len(window._docset) == 2
    w, h = source.size.w, source.size.h
    assert packed.size == Size(2 * w, 2 * h)
    assert len(packed.layers) == 1
    pixels = packed.layers[0].pixels
    assert np.array_equal(pixels[:h, :w], frames[0])
    assert np.array_equal(pixels[:h, w:], frames[1])
    assert np.array_equal(pixels[h:, :w], frames[2])
    assert len(source.layers) == 3
    assert source.history.is_clean
    assert f"New {2 * w}x{2 * h} sheet from 3 frames." in window.status_message


def test_pack_into_sheet_remembers_margin_but_not_columns(
    persistent_window, settings, sample_png, monkeypatch
):
    persistent_window.load_path(sample_png)
    persistent_window.add_layer()
    _answer_pack_dialog(monkeypatch, 1, margin=(2, 1))
    persistent_window.pack_into_sheet()
    assert settings.packer_layout.margin == (2, 1)
    stored = [k for k in settings.backend.allKeys() if k.startswith("packer/")]
    assert sorted(stored) == ["packer/margin_x", "packer/margin_y"]


def test_pack_into_sheet_is_greyed_with_the_reason_below_two_frames(
    window, sample_png
):
    action = window._actions["image-pack-sheet"]
    assert action.isEnabled() is False

    window.load_path(sample_png)
    assert action.isEnabled() is False
    assert action.statusTip() == main_window.TOO_FEW_FRAMES_REASON

    window.add_layer()
    assert action.isEnabled() is True
    assert action.statusTip() == main_window.PACK_SHEET_TIP

    window.document.layers[1].visible = False
    window._update_document_actions()
    assert action.isEnabled() is False


def test_make_brightmap_creates_a_named_image_without_editing_the_source(
    window, sample_png, monkeypatch,
):
    action = window._actions["image-make-brightmap"]
    assert not action.isEnabled()
    window.load_path(sample_png)
    assert action.isEnabled()
    source = window.document
    window.add_layer()
    before = [layer.pixels.copy() for layer in source.layers]
    undo = source.history.undo_items()
    monkeypatch.setattr(main_window.BrightmapDialog, "exec_", lambda self: QDialog.Accepted)

    action.trigger()

    assert len(window._docset) == 2
    assert window._docset[0].document is source
    assert window.document.size == source.size
    assert window.document.layers[0].name == "Brightmap"
    assert window.document.history.is_clean
    assert window._path is None
    assert window.windowTitle() == f"{sample_png.stem} - daubED"
    assert source.history.undo_items() == undo
    assert all(np.array_equal(a, b.pixels) for a, b in zip(before, source.layers, strict=True))


def test_make_brightmaps_skips_an_animated_active_image_and_selects_the_results(
    window, sample_png, tmp_path, monkeypatch,
):
    window.load_path(sample_png)
    second = tmp_path / "second.png"
    second.write_bytes(sample_png.read_bytes())
    window.load_path(second)
    animated = tmp_path / "animated.png"
    animated.write_bytes(sample_png.read_bytes())
    window.load_path(animated)
    commands.set_loop_count(window.document, 0)
    docset = window._docset
    sources = list(docset)
    docset.select_range((entry.uid for entry in sources), add=False)
    window._refresh_image_selection()
    monkeypatch.setattr(main_window.BrightmapDialog, "exec_", lambda self: QDialog.Accepted)

    window.make_brightmap()

    assert list(docset)[:3] == sources
    assert [entry.name_hint for entry in list(docset)[3:]] == [sample_png.stem, "second"]
    assert docset.selection() == list(docset)[3:]
    assert "Made 2 brightmaps (unsaved: Save Batch As keeps them)" in window.status_message
    assert "skipped animated.png: Make Brightmap works on a still image" in window.status_message


def test_make_brightmap_cancel_creates_nothing_and_preserves_the_remembered_answer(
    persistent_window, settings, monkeypatch,
):
    persistent_window.new_file(Size(16, 16))
    old_answer = main_window.brightmap.BrightmapAnswer(cutoff=42)
    settings.brightmap_answer = old_answer

    def cancel(dialog):
        assert dialog.answer() == old_answer
        return QDialog.Rejected

    monkeypatch.setattr(main_window.BrightmapDialog, "exec_", cancel)
    persistent_window.make_brightmap()

    assert len(persistent_window._docset) == 1
    assert settings.brightmap_answer == old_answer


def test_a_pack_refusal_reaches_the_status_bar(window, sample_png, monkeypatch):
    from daubed.core import sheet as core_sheet

    window.load_path(sample_png)
    window.add_layer()
    _answer_pack_dialog(monkeypatch, 2)

    def refuse(doc, layout):
        raise core_sheet.PackRefused("Nope, not this one.")

    monkeypatch.setattr(core_sheet, "pack_sheet", refuse)
    window.pack_into_sheet()

    assert len(window._docset) == 1
    assert "Cannot pack: Nope, not this one." in window.status_message


def _fill_every_sheet_field(monkeypatch, *, accept):
    """Set all six grid fields off their defaults on the 8x6 sample, one the
    count grid can still slice (2 columns of 2 after a 1px margin and gap)."""

    def _exec(self):
        self.by_count_radio.setChecked(True)
        self.cell_w.setValue(3)
        self.cell_h.setValue(5)
        self.columns.setValue(2)
        self.rows.setValue(1)
        self.margin_x.setValue(1)
        self.margin_y.setValue(0)
        self.spacing_x.setValue(1)
        self.spacing_y.setValue(2)
        self.skip_empty_box.setChecked(False)
        self.merge.setValue(4)
        self.align_combo.setCurrentIndex(self.align_combo.findData("centre"))
        return SheetSliceDialog.Accepted if accept else SheetSliceDialog.Rejected

    monkeypatch.setattr(SheetSliceDialog, "exec_", _exec)


def _record_sheet_fields(monkeypatch):
    """Close the dialog unanswered, keeping what it opened on."""
    seen = []

    def _exec(self):
        seen.append(self.answer())
        return SheetSliceDialog.Rejected

    monkeypatch.setattr(SheetSliceDialog, "exec_", _exec)
    return seen


def test_the_slice_dialog_reopens_on_the_last_accepted_grid(
    persistent_window, settings, sample_png, monkeypatch
):
    persistent_window.load_path(sample_png)
    _fill_every_sheet_field(monkeypatch, accept=True)
    persistent_window.slice_into_layers()
    persistent_window.activate_document(0)
    assert len(persistent_window.document.layers) == 1, "back on the sheet"

    seen = _record_sheet_fields(monkeypatch)
    persistent_window.slice_into_layers()

    assert seen == [
        settings_module.SlicerGrid(
            mode=settings_module.SlicerMode.COUNT, cell=(3, 5), count=(2, 1),
            margin=(1, 0), spacing=(1, 2), skip_empty=False, merge=4,
            align="centre",
        )
    ]


def test_a_cancelled_slice_dialog_remembers_nothing(
    persistent_window, settings, sample_png, monkeypatch
):
    persistent_window.load_path(sample_png)
    _fill_every_sheet_field(monkeypatch, accept=False)
    persistent_window.slice_into_layers()

    assert settings.slicer_grid == settings_module.SlicerGrid()
    assert not [k for k in settings.backend.allKeys() if k.startswith("slicer/")]

    seen = _record_sheet_fields(monkeypatch)
    persistent_window.slice_into_layers()
    assert seen == [settings_module.SlicerGrid()]


def test_a_window_without_settings_still_slices(window, sample_png, monkeypatch):
    window.load_path(sample_png)
    _fill_every_sheet_field(monkeypatch, accept=True)

    window.slice_into_layers()

    assert len(window._docset) == 2


# ----------------------------------------------------------------------
# The Text tool typing on the canvas
# ----------------------------------------------------------------------


def _press_and_type(canvas, point, wording):
    """A click at `point`, then `wording` typed as key presses into the
    canvas, a newline as Return."""
    _press_canvas(canvas, point)
    for character in wording:
        if character == "\n":
            QTest.keyClick(canvas, Qt.Key_Return)
        else:
            QTest.keyClicks(canvas, character)


def _shown_for_keys(window, qapp):
    """Shown, active and the canvas focused: the state Qt's shortcut dispatch
    needs before a key can reach an action rather than the widget."""
    window.resize(1100, 800)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.new_file()
    window.canvas.setFocus(Qt.OtherFocusReason)
    qapp.processEvents()


def _press_canvas(canvas, point):
    """One press-and-release at `point`, in image coordinates, at whatever
    zoom and pan the canvas currently has."""
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent

    scene_point = QPointF(canvas.mapFromScene(QPointF(*point)))
    canvas.mousePressEvent(
        QMouseEvent(
            QEvent.MouseButtonPress, scene_point, Qt.LeftButton, Qt.LeftButton,
            Qt.NoModifier,
        )
    )
    canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.MouseButtonRelease, scene_point, Qt.LeftButton, Qt.NoButton,
            Qt.NoModifier,
        )
    )


def test_clicking_with_the_text_tool_types_at_the_click_and_lands_on_commit(window, qapp):
    """End to end through the real wiring: the press starts typing, each key
    reaches the tool through the canvas's translation and a freshly built
    context, and the commit lands one Text step."""
    window.new_file()
    window.select_tool("text")
    window.canvas.tool.set_option("size", 10)

    _press_canvas(window.canvas, (5, 5))
    assert window.canvas.tool_wants_text_input is True
    assert window.canvas.tool_is_live is False
    QTest.keyClicks(window.canvas, "Hi")

    assert window.canvas.tool_is_live is True
    assert window.canvas.text_caret is not None
    window.canvas.commit_tool()
    assert window.document.history.undo_description == "Text"
    assert window.canvas.text_caret is None


def test_return_types_a_second_line_and_lands_nothing(window, qapp):
    """Return is the Commit and Deselect key everywhere else; typing claims
    it for a new line. The default face is built into Pillow, so no installed
    font decides this."""
    _shown_for_keys(window, qapp)
    window.select_tool("text")
    tool = window.canvas.tool
    assert tool.option("family") == ""
    tool.set_option("size", 12)

    _press_and_type(window.canvas, (5, 5), "Hi\nYo")

    assert tool._text == "Hi\nYo"
    assert not window.document.history.can_undo
    block = window.canvas.floating_block
    inked = (block.pixels[..., 3] > 0).any(axis=1)
    bands = int(inked[0]) + int(np.count_nonzero(inked[1:] & ~inked[:-1]))
    assert bands == 2, inked.astype(int).tolist()


def test_while_typing_a_bare_letter_types_and_placed_it_picks_a_tool(window, qapp):
    """Revert: drop the `ShortcutOverride` claim from `CanvasWidget.event`;
    "p" then picks the Pencil and lands the text."""
    _shown_for_keys(window, qapp)
    window.select_tool("text")
    window.canvas.tool.set_option("size", 10)
    _press_canvas(window.canvas, (5, 5))

    QTest.keyClick(window.canvas, Qt.Key_P)

    assert window.canvas.tool.name == "text"
    assert window.canvas.tool._text == "p"
    assert not window.document.history.can_undo

    QTest.keyClick(window.canvas, Qt.Key_Escape)  # placed: keys are shortcuts again
    QTest.keyClick(window.canvas, Qt.Key_P)
    assert window.canvas.tool.name == "pencil"
    assert window.document.history.undo_description == "Text"


def test_ctrl_alt_with_printable_text_types_rather_than_reaching_a_shortcut(window, qapp):
    """AltGr arrives as Ctrl+Alt on Windows: AltGr+Z on a Polish layout is a
    letter, not Undo Across Images (Ctrl+Alt+Z)."""
    from PyQt5.QtGui import QKeyEvent

    window.new_file()
    window.select_tool("text")
    _press_canvas(window.canvas, (5, 5))
    held = Qt.ControlModifier | Qt.AltModifier

    override = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_Z, held, "ż")
    override.ignore()
    QApplication.sendEvent(window.canvas, override)
    assert override.isAccepted(), "claimed ahead of the shortcut"
    QApplication.sendEvent(window.canvas, QKeyEvent(QEvent.KeyPress, Qt.Key_Z, held, "ż"))
    assert window.canvas.tool._text == "ż"

    bare_ctrl = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_Z, Qt.ControlModifier, "\x1a")
    bare_ctrl.ignore()
    QApplication.sendEvent(window.canvas, bare_ctrl)
    assert not bare_ctrl.isAccepted(), "Ctrl+Z is Undo's"


@pytest.mark.parametrize(
    "key, modifiers",
    [
        (Qt.Key_Return, Qt.ControlModifier),
        (Qt.Key_Enter, Qt.ControlModifier | Qt.KeypadModifier),
    ],
    ids=["ctrl-return", "keypad-ctrl-enter"],
)
def test_place_text_lands_typed_text_without_deselecting(window, qapp, key, modifiers):
    """Either key through the real shortcut, the canvas leaving it unclaimed.
    Return (Commit and Deselect) would drop the selection; the wording
    dialog's Ctrl+Return never touched it."""
    _shown_for_keys(window, qapp)
    window.select_all()
    window.select_tool("text")
    window.canvas.tool.set_option("size", 10)
    place = window._actions["edit-place-text"]
    assert not place.isEnabled()
    _press_canvas(window.canvas, (5, 5))
    assert not place.isEnabled(), "nothing typed, nothing to place"
    QTest.keyClicks(window.canvas, "Hi")
    assert place.isEnabled()

    QTest.keyClick(window.canvas, key, modifiers)

    assert window.document.history.undo_description == "Text"
    assert window.document.selection is not None
    assert window.canvas.tool_is_live is False
    assert not place.isEnabled()


def test_tab_keeps_the_focus_on_the_canvas_while_typing(window, qapp):
    """Revert: drop the Tab branch from `CanvasWidget.event`; the focus moves on."""
    _shown_for_keys(window, qapp)
    window.select_tool("text")
    _press_and_type(window.canvas, (5, 5), "Hi")

    for key, held in ((Qt.Key_Tab, Qt.NoModifier), (Qt.Key_Backtab, Qt.ShiftModifier)):
        window.canvas.setFocus(Qt.OtherFocusReason)
        assert window.canvas.hasFocus()
        QTest.keyClick(window.canvas, key, held)
        assert window.canvas.hasFocus(), key
    assert window.canvas.tool._text == "Hi"


@pytest.mark.parametrize("route", ["canvas", "window"])
def test_escape_stops_typing_then_discards_and_ends_an_empty_placement_at_once(
    window, qapp, route
):
    """Two steps for typed text, from the canvas and from the window's
    declined-Escape route alike; one for a placement with nothing typed."""
    from PyQt5.QtGui import QKeyEvent

    window.new_file()
    window.select_tool("text")
    canvas = window.canvas
    tool = canvas.tool

    def escape():
        event = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        (canvas if route == "canvas" else window).keyPressEvent(event)

    _press_and_type(canvas, (5, 5), "Hi")
    escape()
    assert (canvas.tool_is_live, canvas.tool_wants_text_input) == (True, False)
    assert canvas.text_caret is None
    escape()
    assert canvas.tool_is_live is False and canvas.floating_block is None

    _press_canvas(canvas, (5, 5))
    escape()
    assert (tool.is_awaiting_input, canvas.tool_wants_text_input) == (False, False)
    assert not window.document.history.can_undo


@pytest.fixture
def cleared_clipboard(qapp):
    """The session's clipboard, emptied afterwards: what these tests put there
    must not reach a later test's Paste."""
    yield QApplication.clipboard()
    QApplication.clipboard().clear()


def test_paste_while_typing_types_clipboard_text_and_an_image_pastes_no_layer(
    window, qapp, cleared_clipboard
):
    window.new_file()
    window.select_tool("text")
    canvas = window.canvas
    _press_canvas(canvas, (5, 5))
    QApplication.clipboard().setText("Hi there")

    QTest.keyClick(canvas, Qt.Key_V, Qt.ControlModifier)
    assert canvas.tool._text == "Hi there"

    image = QImage(4, 4, QImage.Format_ARGB32)
    image.fill(QColor(200, 0, 0))
    QApplication.clipboard().setImage(image)
    layers = len(window.document.layers)
    QTest.keyClick(canvas, Qt.Key_V, Qt.ControlModifier)

    assert canvas.tool.name == "text" and canvas.tool._text == "Hi there"
    assert len(window.document.layers) == layers
    assert not window.document.history.can_undo


def test_copy_while_typing_puts_the_selected_text_on_the_clipboard(
    window, qapp, cleared_clipboard
):
    window.new_file()
    window.select_tool("text")
    canvas = window.canvas
    _press_and_type(canvas, (5, 5), "Hello")
    QApplication.clipboard().setText("")

    QTest.keyClick(canvas, Qt.Key_A, Qt.ControlModifier)
    QTest.keyClick(canvas, Qt.Key_C, Qt.ControlModifier)

    assert QApplication.clipboard().text() == "Hello"
    assert window.document.selection is None, "Ctrl+A selected the text, not the image"


def test_undo_steps_typing_and_never_the_document_while_a_placement_is_up(window, qapp):
    window.new_file()
    window.select_tool("pencil")
    _press_canvas(window.canvas, (30, 30))
    history = window.document.history
    assert history.undo_description == "Pencil"
    window.select_tool("text")
    canvas = window.canvas
    _press_and_type(canvas, (5, 5), "ab")
    QTest.keyClick(canvas, Qt.Key_Left)
    QTest.keyClicks(canvas, "c")
    assert canvas.tool._text == "acb"

    window.undo()
    assert canvas.tool._text == "ab" and len(history.undo_items()) == 1
    window.undo()  # the last run would leave nothing: the block goes, redoably
    assert canvas.tool_is_live is False and len(history.undo_items()) == 1
    window.redo()
    assert canvas.tool._text == "ab" and canvas.tool_wants_text_input

    canvas.cancel_stroke()
    _press_canvas(canvas, (5, 5))
    window.undo()  # an empty placement ends, and that is the whole press
    assert canvas.tool_is_awaiting_input is False
    assert history.undo_description == "Pencil"


def test_undo_stays_enabled_over_typing_deleted_back_to_nothing(window, qapp):
    """Not live and an empty history, yet Ctrl+Z has the typing to put back.
    Revert: drop `tool_can_step_back` from `_update_history_actions`."""
    window.new_file()
    window.select_tool("text")
    canvas = window.canvas
    _press_and_type(canvas, (5, 5), "abc")
    for _ in range(3):
        QTest.keyClick(canvas, Qt.Key_Backspace)
    assert canvas.tool_is_live is False
    assert not window.document.history.can_undo

    undo = window._actions["edit-undo"]
    assert undo.isEnabled()
    assert undo.text() == "&Undo"
    undo.trigger()
    assert canvas.tool._text == "abc"


def test_ticking_bold_while_typing_hands_the_focus_back(window, qapp):
    """Clicking the box takes the focus; without the hand-back the next "p"
    reaches the shortcuts, picks the Pencil and lands the text. Revert: drop
    the `field_settled` connection in `_install_tool`."""
    _shown_for_keys(window, qapp)
    window.select_tool("text")
    qapp.processEvents()  # the rebuilt strip's fields are laid out and shown
    canvas = window.canvas
    _press_and_type(canvas, (5, 5), "Hi")
    bold = window.options_strip.fields["bold"]
    assert bold.isVisible()

    QTest.mouseClick(bold, Qt.LeftButton)
    qapp.processEvents()
    assert canvas.tool.option("bold") is True
    QTest.keyClick(QApplication.focusWidget(), Qt.Key_P)

    assert canvas.tool.name == "text"
    assert canvas.tool._text == "Hip"
    assert not window.document.history.can_undo


def test_a_size_box_keeps_the_focus_until_its_typing_is_done(window, qapp):
    _shown_for_keys(window, qapp)
    window.select_tool("text")
    canvas = window.canvas
    _press_and_type(canvas, (5, 5), "Hi")
    size = window.options_strip.fields["size"]
    size.setFocus(Qt.OtherFocusReason)
    qapp.processEvents()

    QTest.keyClick(size, Qt.Key_Up)
    assert size.hasFocus(), "an arrow step is not the end of the edit"
    QTest.keyClick(size, Qt.Key_Return)

    assert canvas.hasFocus()
    assert canvas.tool._text == "Hi"


def test_moving_from_one_strip_box_to_another_while_typing_keeps_the_focus_there(
    window, qapp
):
    """Size finishes on focus-out, after the focus is already in Line
    spacing, so its digits must not type into the text. Revert: drop the
    focus check in `_return_focus_to_typing` (the 3 types, red)."""
    _shown_for_keys(window, qapp)
    window.select_tool("text")
    qapp.processEvents()
    canvas = window.canvas
    _press_and_type(canvas, (5, 5), "Hi")
    size = window.options_strip.fields["size"]
    spacing = window.options_strip.fields["line_spacing"]
    size.setFocus(Qt.OtherFocusReason)
    qapp.processEvents()
    QTest.keyClick(size, Qt.Key_Up)

    spacing.setFocus(Qt.MouseFocusReason)
    qapp.processEvents()
    focus = QApplication.focusWidget()
    assert focus is spacing or spacing.isAncestorOf(focus)
    QTest.keyClick(focus, Qt.Key_3)

    assert canvas.tool._text == "Hi"


def test_a_new_placement_never_redoes_a_discarded_block_over_its_typing(window, qapp):
    """Revert both `TextTool.on_press`'s stash reset and the `_anchor is None`
    guards in `can_redo_step`/`redo_step` (Redo puts "old" over "new", red);
    either alone holds."""
    window.new_file()
    window.select_tool("text")
    canvas = window.canvas
    _press_and_type(canvas, (5, 5), "old")
    window.undo()  # the only run: the block goes, redoably
    assert canvas.tool_is_live is False and canvas.tool_can_step_forward
    _press_and_type(canvas, (40, 40), "new")

    redo = window._actions["edit-redo"]
    assert not redo.isEnabled()
    assert redo.statusTip() == REDO_HELD_BY_TYPING, "Enter types a line here"
    window.redo()
    assert canvas.tool._text == "new"


def test_redo_ends_an_empty_placement_and_redoes_the_document(window, qapp):
    """An empty placement holds nothing to lose, so Redo is not held for it.
    Revert: `holding` back to `live` in `_update_history_actions` (greyed,
    red), or drop `end_empty_placement` from `redo` (nothing redone, red)."""
    window.new_file()
    window.select_tool("pencil")
    _press_canvas(window.canvas, (30, 30))
    history = window.document.history
    window.undo()
    assert history.can_redo
    window.select_tool("text")
    canvas = window.canvas
    _press_canvas(canvas, (5, 5))
    assert canvas.tool_is_awaiting_input

    redo = window._actions["edit-redo"]
    assert redo.isEnabled()
    redo.trigger()
    assert canvas.tool_is_awaiting_input is False
    assert history.undo_description == "Pencil"


@pytest.mark.parametrize("how", ["operation", "layer command"])
def test_an_operation_ends_an_empty_placement_and_is_refused_over_typed_text(
    window, qapp, monkeypatch, how
):
    """An empty placement holds nothing, so it greys nothing and never
    blocks: the command runs and ends it. Typed text refuses, as any live
    content does, where a pending canvas edit refuses at all (Luma to Alpha
    is one of those)."""
    from daubed.ui.main_window import FINISH_CANVAS_EDIT
    from daubed.ui.operation_dialog import OperationDialog

    monkeypatch.setattr(OperationDialog, "exec_", lambda _: QDialog.Rejected)
    window.new_file()
    window.select_tool("text")
    canvas = window.canvas
    luma = window._operation_actions["luma_alpha"]

    _press_canvas(canvas, (5, 5))
    assert luma.isEnabled(), "an empty placement greys nothing"
    if how == "operation":
        window.run_operation("luma_alpha")
    else:
        window.duplicate_layer()
        assert window.document.history.can_undo
    assert canvas.tool_is_awaiting_input is False and canvas.text_caret is None

    _press_and_type(canvas, (5, 5), "Hi")
    assert not luma.isEnabled()
    if how == "operation":
        window.run_operation("luma_alpha")
        assert window.status_message == FINISH_CANVAS_EDIT
        assert canvas.tool_is_live


def test_clicking_an_option_before_typing_keeps_the_empty_placement(window, qapp):
    """The focus loss leaves an empty placement alone: picking a size before
    the first key must not end the placement the key is meant for. Revert:
    drop the `tool_is_awaiting_input` branch from `focusOutEvent`."""
    from PyQt5.QtGui import QFocusEvent

    window.new_file()
    window.select_tool("text")
    canvas = window.canvas
    _press_canvas(canvas, (5, 5))

    canvas.focusOutEvent(QFocusEvent(QEvent.FocusOut, Qt.MouseFocusReason))

    assert canvas.tool_is_awaiting_input is True
    QTest.keyClicks(canvas, "Hi")
    assert canvas.tool_is_live is True


def test_a_press_away_from_typed_text_lands_it_and_refreshes_undo(window, qapp):
    window.new_file()
    window.select_tool("text")
    window.canvas.tool.set_option("size", 10)
    canvas = window.canvas
    _press_and_type(canvas, (2, 2), "A")
    assert window._actions["edit-commit"].isEnabled()

    far = (window.document.size.w - 2, window.document.size.h - 2)
    _press_canvas(canvas, far)

    assert canvas.tool_is_awaiting_input is True
    assert window.document.history.undo_description == "Text"
    assert not window._actions["edit-commit"].isEnabled()
    # The next Ctrl+Z ends the empty placement, so it names no history item yet.
    assert window._actions["edit-undo"].text() == "&Undo"
    window.undo()
    assert window._actions["edit-undo"].text() == "&Undo Text"


@pytest.mark.parametrize("how", ["escape", "tool switch", "document switch"])
def test_escape_and_switches_still_cancel_an_empty_placement(window, qapp, how):
    """Only the focus loss leaves an empty placement alone. Each of these is
    checked after it, the state a click on a strip field leaves the canvas
    in, where no stroke flag is up to carry the cancel by itself.

    Revert: drop `tool_is_awaiting_input` from `cancel_stroke`'s guard, and
    the Escape leg keeps the anchor. The two switches reach `commit_tool`
    first, whose `end_empty_placement` ends it too; with that dropped as
    well, the anchor survives all three.
    """
    from PyQt5.QtGui import QFocusEvent, QKeyEvent

    window.new_file()
    window.select_tool("text")
    canvas = window.canvas
    tool = canvas.tool
    document = window.document

    _press_canvas(canvas, (5, 5))
    canvas.focusOutEvent(QFocusEvent(QEvent.FocusOut, Qt.MouseFocusReason))
    assert tool.is_awaiting_input is True
    if how == "escape":
        canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    elif how == "tool switch":
        window.select_tool("pencil")
    else:
        window.new_file()
        assert window.document is not document

    assert tool.is_awaiting_input is False
    assert canvas.text_caret is None
    assert not document.history.can_undo


def test_live_text_survives_ctrl_z_ctrl_y_and_lands_on_a_tool_switch(window, qapp):
    """Ctrl+Z on one typed run discards the block (stepping it back would
    leave nothing), Ctrl+Y brings the same block back, and switching tools
    lands it as one Text step.

    Revert: drop `commit_tool` from `CanvasWidget.set_tool`. The switch
    discards the text instead.
    """
    window.new_file()
    window.select_tool("text")
    window.canvas.tool.set_option("size", 10)
    _press_and_type(window.canvas, (5, 5), "Hi")
    block = window.canvas.floating_block
    assert block is not None

    window.undo()
    assert window.canvas.tool_is_live is False
    assert not window.document.history.can_undo
    window.redo()
    assert window.canvas.tool_is_live is True
    assert np.array_equal(window.canvas.floating_block.pixels, block.pixels)
    assert window.canvas.floating_block.origin == block.origin

    window.select_tool("pencil")

    assert len(window.document.history.undo_items()) == 1
    assert window.document.history.undo_description == "Text"


def _input_method_attribute(canvas) -> bool:
    return canvas.testAttribute(Qt.WA_InputMethodEnabled)


def test_input_methods_stay_enabled_across_a_focus_round_trip(window, qapp):
    """`QGraphicsView.focusInEvent` resets the attribute from its scene's
    focus item, which this scene has none of. Revert: drop the re-assert from
    `CanvasWidget.focusInEvent`."""
    from PyQt5.QtGui import QFocusEvent

    window.new_file()
    window.select_tool("text")
    canvas = window.canvas
    assert _input_method_attribute(canvas) is False
    _press_and_type(canvas, (5, 5), "Hi")
    assert _input_method_attribute(canvas) is True

    canvas.focusOutEvent(QFocusEvent(QEvent.FocusOut, Qt.ActiveWindowFocusReason))
    canvas.focusInEvent(QFocusEvent(QEvent.FocusIn, Qt.ActiveWindowFocusReason))

    assert _input_method_attribute(canvas) is True
    QTest.keyClick(canvas, Qt.Key_Escape)
    assert _input_method_attribute(canvas) is False


def test_an_input_method_commit_string_types(window, qapp):
    from PyQt5.QtGui import QInputMethodEvent

    window.new_file()
    window.select_tool("text")
    canvas = window.canvas
    _press_and_type(canvas, (5, 5), "Hi")

    event = QInputMethodEvent()
    event.setCommitString("é")
    canvas.inputMethodEvent(event)

    assert canvas.tool._text == "Hié"
    preedit = QInputMethodEvent("e", [])
    canvas.inputMethodEvent(preedit)
    assert canvas.tool._text == "Hié", "preedit alone types nothing"


@pytest.mark.parametrize("zoom", ["actual", "deep"])
def test_the_input_method_cursor_rectangle_is_the_caret_in_widget_coordinates(
    window, qapp, zoom
):
    window.resize(1100, 800)
    window.show()
    qapp.processEvents()
    window.new_file()
    canvas = window.canvas
    canvas.zoom_actual()
    if zoom == "deep":
        for _ in range(3):
            canvas.zoom_in()
    window.select_tool("text")
    _press_and_type(canvas, (5, 5), "Hi")
    caret = canvas.text_caret

    rect = canvas.inputMethodQuery(Qt.ImCursorRectangle)

    top = canvas.mapFromScene(QPointF(caret.x, caret.top)) + canvas.viewport().pos()
    bottom = canvas.mapFromScene(QPointF(caret.x, caret.top + caret.height))
    assert rect.topLeft() == top
    assert abs(rect.height() - (bottom.y() - top.y() + canvas.viewport().pos().y())) <= 1
    assert rect.height() >= caret.height * canvas.scale - 1


def test_each_caret_move_tells_the_input_method_to_ask_again(window, qapp):
    """An input method re-reads the cursor rectangle only when told, so a
    candidate window would stay at the first key. Revert: drop the
    `updateMicroFocus` call from `CanvasWidget.set_text_caret`."""
    _shown_for_keys(window, qapp)
    window.select_tool("text")
    canvas = window.canvas
    _press_and_type(canvas, (5, 5), "H")
    asked = []
    QApplication.inputMethod().cursorRectangleChanged.connect(lambda: asked.append(1))
    try:
        QTest.keyClicks(canvas, "i")
        assert asked, "the caret moved and nothing said so"
    finally:
        QApplication.inputMethod().cursorRectangleChanged.disconnect()


def test_escape_during_a_drag_select_stops_typing_and_keeps_the_text(window, qapp):
    """Two steps even with the button still held: the first Escape ends the
    drag and the typing, never the text."""
    from PyQt5.QtGui import QKeyEvent

    window.resize(1100, 800)
    window.show()
    qapp.processEvents()
    window.new_file()
    canvas = window.canvas
    canvas.zoom_actual()
    window.select_tool("text")
    canvas.tool.set_option("size", 16)
    _press_and_type(canvas, (5, 5), "Hello")
    block = canvas.floating_block
    start = QPointF(canvas.mapFromScene(QPointF(6, block.origin.y + 4)))
    end = QPointF(canvas.mapFromScene(QPointF(block.rect.right - 1, block.origin.y + 4)))
    canvas.mousePressEvent(
        QMouseEvent(QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    )
    canvas.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
    )
    assert canvas.stroke_in_progress and canvas.tool._buffer.selection()

    canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    canvas.mouseReleaseEvent(
        QMouseEvent(QEvent.MouseButtonRelease, end, Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
    )

    assert canvas.tool_is_live and canvas.tool._text == "Hello"
    assert not canvas.tool_wants_text_input and not canvas.stroke_in_progress


def test_picking_a_combo_choice_while_typing_hands_the_focus_back(window, qapp):
    _shown_for_keys(window, qapp)
    window.select_tool("text")
    qapp.processEvents()
    canvas = window.canvas
    _press_and_type(canvas, (5, 5), "Hi")
    align = window.options_strip.fields["align"]
    align.setFocus(Qt.MouseFocusReason)
    assert align.hasFocus()

    align.activated.emit(align.findData("right"))

    assert canvas.hasFocus()
    QTest.keyClick(QApplication.focusWidget(), Qt.Key_P)
    assert canvas.tool.name == "text" and canvas.tool._text == "Hip"


def test_the_caret_is_painted_only_while_the_canvas_has_focus(window, qapp):
    """Measured in the rendered view: the caret's column holds its dark and
    light passes with focus, and the image alone without."""
    from PyQt5.QtGui import QPainter

    window.resize(1100, 800)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.new_file()
    canvas = window.canvas
    canvas.zoom_actual()
    for _ in range(2):
        canvas.zoom_in()
    canvas.centerOn(QPointF(40, 40))
    window.select_tool("text")
    canvas.setFocus(Qt.OtherFocusReason)
    _press_canvas(canvas, (40, 40))
    assert canvas.hasFocus()
    caret = canvas.text_caret
    point = canvas.mapFromScene(QPointF(caret.x, caret.top + caret.height / 2))

    def column():
        image = QImage(canvas.viewport().size(), QImage.Format_ARGB32)
        image.fill(0)
        painter = QPainter(image)
        canvas.viewport().render(painter)
        painter.end()
        return [QColor(image.pixel(point.x() + dx, point.y())).lightness() for dx in (0, 1)]

    canvas._restart_caret_blink()
    shown = column()
    window.options_strip.fields["size"].setFocus(Qt.OtherFocusReason)
    qapp.processEvents()
    assert not canvas.hasFocus()
    hidden = column()

    assert shown[0] < 64 and shown[1] > 192, shown
    assert hidden[0] > 192, "no caret without focus: the white image alone"
    assert canvas._item.caret_shown is False
    assert canvas.text_caret is not None, "the placement itself stays"
    canvas.setFocus(Qt.OtherFocusReason)
    qapp.processEvents()
    assert column() == shown


def _double_click_canvas(canvas, point):
    """The platform's sequence at `point` in image coordinates: press,
    release, double-click, release, each press released."""
    scene_point = QPointF(canvas.mapFromScene(QPointF(*point)))
    for kind, held, handler in (
        (QEvent.MouseButtonPress, Qt.LeftButton, canvas.mousePressEvent),
        (QEvent.MouseButtonRelease, Qt.NoButton, canvas.mouseReleaseEvent),
        (QEvent.MouseButtonDblClick, Qt.LeftButton, canvas.mouseDoubleClickEvent),
        (QEvent.MouseButtonRelease, Qt.NoButton, canvas.mouseReleaseEvent),
    ):
        handler(QMouseEvent(kind, scene_point, Qt.LeftButton, held, Qt.NoModifier))


def test_double_clicking_placed_text_types_into_it_and_escape_keeps_it(window, qapp):
    """Revert: make `TextTool.on_double_click` return False (the keys then
    stay shortcuts). Shown at 100%: an unshown window's view fits the image
    at 1/24, where a click cannot pick out one glyph."""
    window.resize(1100, 800)
    window.show()
    qapp.processEvents()
    window.new_file()
    canvas = window.canvas
    canvas.zoom_actual()
    window.select_tool("text")
    canvas.tool.set_option("size", 16)
    _press_and_type(canvas, (5, 5), "Hello")
    QTest.keyClick(canvas, Qt.Key_Escape)
    assert canvas.tool_wants_text_input is False
    block = canvas.floating_block

    inked = np.argwhere(block.mask)
    y, x = inked[len(inked) // 2]
    _double_click_canvas(canvas, (block.origin.x + int(x), block.origin.y + int(y)))

    assert canvas.tool_wants_text_input is True
    assert canvas.text_caret is not None
    np.testing.assert_array_equal(canvas.floating_block.mask, block.mask)
    assert canvas.floating_block.origin == block.origin
    assert canvas._stroking is False
    QTest.keyClick(canvas, Qt.Key_End)
    QTest.keyClicks(canvas, "!")
    QTest.keyClick(canvas, Qt.Key_Escape)
    assert canvas.tool._text == "Hello!" and canvas.tool_is_live
    assert window.options_strip.finish_button.isEnabled()
    assert not window.document.history.can_undo


def test_a_double_click_with_the_pencil_is_still_one_dab(window, qapp):
    """The tool declines it and the view handles it as before: one dab, one
    history item, no stroke left running."""
    window.new_file()
    window.select_tool("pencil")

    _double_click_canvas(window.canvas, (5, 5))

    assert len(window.document.history.undo_items()) == 1
    assert window.canvas._stroking is False


def _float_text(window, monkeypatch, qapp, wording="Hi", point=(5, 5)):
    """Typed, then placed with the first Escape: floating, not typing."""
    # New's own timed message would keep the bar until it times out.
    window.statusBar().clearMessage()
    window.select_tool("text")
    window.canvas.tool.set_option("size", 10)
    _press_and_type(window.canvas, point, wording)
    QTest.keyClick(window.canvas, Qt.Key_Escape)
    qapp.processEvents()
    assert window.canvas.tool_is_live
    assert not window.canvas.tool_wants_text_input


def test_floating_text_holds_a_hint_a_timed_message_and_a_hover_tip_pass_over(
    window, monkeypatch, qapp
):
    """Revert: drop the hint's re-show from `_on_status_message_changed`'s
    empty branch; a refusal timing out then leaves the bar blank."""
    from daubed.tools.text import FLOATING_HINT

    window.new_file()
    _float_text(window, monkeypatch, qapp)
    assert window.status_message == FLOATING_HINT

    window._show_status_message("Refused", 5000)
    assert window.status_message == "Refused"
    window.statusBar().clearMessage()  # what the timeout does
    assert window.status_message == FLOATING_HINT

    window.statusBar().showMessage("A menu item's tip")
    window.statusBar().showMessage("")  # what ending a hover tip does
    assert window.status_message == FLOATING_HINT

    window.commit_or_deselect()
    assert window.status_message != FLOATING_HINT
    window.statusBar().clearMessage()
    assert window.status_message == ""


def test_landing_text_inside_a_selection_puts_its_readout_back(
    window, monkeypatch, qapp
):
    """Finish keeps the selection (Enter deselects), so its readout, which
    the hint displaced, is what the bar shows once the text lands."""
    from daubed.tools.text import FLOATING_HINT

    window.new_file()
    window.select_all()
    readout = window.status_message
    assert readout.startswith("Sel. ")
    _float_text(window, monkeypatch, qapp)
    assert window.status_message == FLOATING_HINT

    window.options_strip.finish_button.click()
    assert not window.canvas.tool_is_live
    assert window.status_message == readout


def test_text_landing_under_a_hover_tip_puts_the_readout_back_when_it_clears(
    window, monkeypatch, qapp
):
    """A tool switch from the Tools panel lands the text while the button's
    status tip covers the hint. Revert: drop the owed-readout branch from
    `_on_status_message_changed` (the bar goes blank)."""
    window.new_file()
    window.select_all()
    readout = window.status_message
    _float_text(window, monkeypatch, qapp)

    window.statusBar().showMessage("A tool button's tip")
    window.select_tool("pencil")
    assert not window.canvas.tool_is_live
    window.statusBar().showMessage("")  # the hover ending
    assert window.status_message == readout


def test_a_colour_change_under_a_timed_message_waits_for_it_to_clear(
    window, monkeypatch, qapp
):
    """Revert: show the hint whatever the bar holds; the refusal is wiped."""
    from daubed.tools.text import TRANSPARENT_NO_INK_HINT

    window.new_file()
    _float_text(window, monkeypatch, qapp)
    window._show_status_message("Refused", 5000)

    window.colours_panel.set_primary((0, 0, 0, 0))
    assert window.status_message == "Refused"
    window.statusBar().clearMessage()
    assert window.status_message == TRANSPARENT_NO_INK_HINT


def test_a_hint_left_standing_by_an_idle_tool_is_taken_down(window):
    """Revert: drop the backstop from `_update_selection_actions`."""
    window.new_file()
    window.statusBar().clearMessage()
    window._set_tool_hint("A hint nobody withdrew")
    assert window.status_message == "A hint nobody withdrew"

    window._update_selection_actions()
    assert window._tool_hint == ""
    assert window.status_message == ""


def test_escape_takes_the_text_hint_down(window, monkeypatch, qapp):
    window.new_file()
    _float_text(window, monkeypatch, qapp)

    window.canvas.cancel_stroke()
    assert not window.canvas.tool_is_live
    assert window.status_message == ""


def test_the_text_hint_shows_its_first_clause_whole_at_the_default_window(
    qapp, monkeypatch
):
    """Shown and themed: an unshown window's message area is 0 wide, which
    skips eliding and would pass any wording."""
    from daubed.tools.text import (
        FLOATING_HINT,
        TRANSPARENT_HINT,
        TRANSPARENT_NO_INK_HINT,
    )

    apply_theme(qapp)
    window = MainWindow()
    try:
        window.resize(1100, 800)
        window.show()
        qapp.processEvents()
        window.new_file()
        _float_text(window, monkeypatch, qapp)
        qapp.processEvents()
        assert window._status_message_width() > 0
        assert window.status_message == FLOATING_HINT
        assert window.statusBar().currentMessage().startswith("Enter or Finish")

        window.colours_panel.set_primary((0, 0, 0, 0))
        qapp.processEvents()
        assert window.status_message == TRANSPARENT_NO_INK_HINT
        assert window.statusBar().currentMessage().startswith(
            "Transparent paint: this places nothing."
        )

        # Blend Overwrite, chosen in the strip while the text floats, re-hints.
        blend = window.options_strip.fields["blend"]
        blend.setCurrentIndex(blend.findData("overwrite"))
        qapp.processEvents()
        assert window.status_message == TRANSPARENT_HINT
        assert window.statusBar().currentMessage().startswith(
            "Transparent paint: this cuts holes."
        )
    finally:
        window.close()
        window.deleteLater()


def test_finish_tooltip_names_the_commit_key_and_follows_a_rebind(window):
    """Revert: drop `_refresh_finish_tip` from `apply_keybind`; the tooltip
    keeps naming the old key."""
    finish_tip = lambda: window.options_strip.finish_button.toolTip()  # noqa: E731
    shown = command_registry.KEY_JOINER.join(
        QKeySequence(key).toString(QKeySequence.NativeText)
        for key in window.keybinds_for("edit-commit")
    )
    assert shown and f"({shown})" in finish_tip()

    window.set_keybinds("edit-commit", ("Ctrl+Shift+K", ""))
    expected = QKeySequence("Ctrl+Shift+K").toString(QKeySequence.NativeText)
    assert f"({expected})" in finish_tip()
    window.select_tool("line")  # a per-tool rebuild keeps it
    assert f"({expected})" in finish_tip()

    window.set_keybinds("edit-commit", ("", ""))
    assert "(" not in finish_tip() and "Escape" in finish_tip()


def test_the_text_tool_tip_names_the_commit_keys_and_rewording():
    from daubed.ui.tools_panel import TOOL_ROWS

    tip = next(row[3] for row in TOOL_ROWS if row[0] == "text")
    assert "Finish" in tip and "Escape" in tip and "Double-click" in tip
    assert "Ctrl+Return" in tip and "dialog" not in tip


# ----------------------------------------------------------------------
# Doom picture transparent index preference
# ----------------------------------------------------------------------


def _write_gappy_lump(tmp_path) -> Path:
    """A 3x2 Doom picture with three gaps and no covered pixel at 37, so
    opening it raises no ambiguity warning whatever the preference says."""
    from tests.doom_fixtures import build_picture

    path = tmp_path / "gappy.lmp"
    path.write_bytes(
        build_picture(3, 2, 0, 0, [[(0, [1, 2])], [(0, [3])], []])
    )
    return path


def test_opening_a_doom_picture_uses_the_stored_transparent_index(
    persistent_window, open_dialog, tmp_path
):
    """The control a codec-level test cannot be: it goes red if the window
    never hands the preference to the decoder at all. The palette-attach
    prompt is answered Cancel, which leaves the document on its ramp."""
    persistent_window.set_doom_picture_transparent_index(37)
    path = _write_gappy_lump(tmp_path)

    assert persistent_window.load_path(path, report_errors=False) is True

    document = persistent_window._document
    assert open_dialog.calls == 1
    assert document.palette.transparent_indices == (37,)
    assert document.layers[0].pixels.tolist() == [[1, 3, 37], [2, 37, 37]]
    assert document.warnings == []


def _write_lump_covering(tmp_path, index) -> Path:
    """`_write_gappy_lump`'s shape with one covered pixel painted `index`."""
    from tests.doom_fixtures import build_picture

    path = tmp_path / f"covers{index}.lmp"
    path.write_bytes(
        build_picture(3, 2, 0, 0, [[(0, [1, index])], [(0, [3])], []])
    )
    return path


def test_a_changed_doom_index_moves_the_next_open_and_leaves_the_open_one_alone(
    persistent_window, open_dialog, tmp_path
):
    """Default first, then 5: the reopened copy moves, the earlier copy keeps
    what it was opened with, since the preference is never pushed at a
    document already open."""
    path = _write_gappy_lump(tmp_path)
    assert persistent_window.load_path(path, report_errors=False) is True
    first = persistent_window._document
    assert first.palette.transparent_indices == (247,)
    assert first.layers[0].pixels.tolist() == [[1, 3, 247], [2, 247, 247]]

    persistent_window.set_doom_picture_transparent_index(5)
    assert persistent_window.load_path(path, report_errors=False) is True
    second = persistent_window._document

    assert second is not first
    assert second.palette.transparent_indices == (5,)
    assert second.palette.entries[247][3] == 255
    assert second.layers[0].pixels.tolist() == [[1, 3, 5], [2, 5, 5]]
    assert first.palette.transparent_indices == (247,)
    assert first.palette.entries[5][3] == 255
    assert first.layers[0].pixels.tolist() == [[1, 3, 247], [2, 247, 247]]


def test_a_covered_pixel_on_the_chosen_doom_index_is_named_on_the_status_bar(
    persistent_window, open_dialog, tmp_path
):
    persistent_window.set_doom_picture_transparent_index(37)

    assert persistent_window.load_path(_write_lump_covering(tmp_path, 37)) is True

    warning = persistent_window._document.warnings[-1]
    assert "37" in warning
    assert persistent_window.status_message == warning


def test_attaching_a_palette_keeps_the_chosen_doom_index_transparent(
    persistent_window, open_dialog, tmp_path
):
    """The attach takes RGB only: index 37 keeps the alpha the lump's own
    gaps gave it, and 247 takes the palette's colour, fully opaque."""
    palette_path = tmp_path / "playpal.pal"
    palette_path.write_bytes(
        bytes(c for i in range(256) for c in (i, 255 - i, (i * 7) % 256))
    )
    open_dialog.answer = (str(palette_path), "")
    persistent_window.set_doom_picture_transparent_index(37)

    assert persistent_window.load_path(_write_gappy_lump(tmp_path)) is True

    document = persistent_window._document
    assert open_dialog.calls == 1
    assert document.kind is PixelKind.INDEX8
    assert document.palette.transparent_indices == (37,)
    assert document.palette.entries[37][3] == 0
    assert document.palette.entries[247].tolist() == [247, 8, (247 * 7) % 256, 255]
    assert document.layers[0].pixels.tolist() == [[1, 3, 37], [2, 37, 37]]


def _answer_lump_palette(open_dialog, tmp_path):
    """Answer the palette question an import into truecolour asks."""
    palette_path = tmp_path / "playpal.pal"
    palette_path.write_bytes(
        bytes(c for i in range(256) for c in (i, 255 - i, (i * 7) % 256))
    )
    open_dialog.answer = (str(palette_path), "")


def test_a_doom_picture_imported_onto_truecolour_keeps_only_its_gaps_transparent(
    persistent_window, open_dialog, tmp_path
):
    """At 5, a covered pixel painted 247 is opaque and only the gaps are
    holes; an import that ignored the preference would punch it out too."""
    _answer_lump_palette(open_dialog, tmp_path)
    persistent_window._adopt_document(
        Document(
            size=Size(3, 2),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=np.zeros((2, 3, 4), np.uint8), name="Background")],
        ),
        None,
        append=True,
    )
    persistent_window.set_doom_picture_transparent_index(5)

    persistent_window._import_paths([_write_lump_covering(tmp_path, 247)])

    document = persistent_window._document
    assert len(document.layers) == 2
    imported = next(layer for layer in document.layers if layer.name == "covers247")
    assert imported.pixels[..., 3].tolist() == [[255, 255, 0], [255, 0, 0]]


def test_a_doom_picture_opened_as_truecolour_saves_back_to_its_own_file(
    persistent_window, open_dialog, tmp_path
):
    """End to end through the real open flow: the palette prompt answered
    with a real palette, the conversion on open, and a plain save over the
    same path. The lump codec used to refuse any truecolour document here."""
    from daubed.io.doom_codec import decode_picture

    palette_path = tmp_path / "playpal.pal"
    palette_path.write_bytes(
        bytes(c for i in range(256) for c in (i, 255 - i, (i * 7) % 256))
    )
    open_dialog.answer = (str(palette_path), "")
    persistent_window.set_open_indexed_as_truecolour(True)
    path = _write_gappy_lump(tmp_path)
    before = decode_picture(path.read_bytes())

    assert persistent_window.load_path(path, report_errors=False) is True
    document = persistent_window._document
    assert document.kind is PixelKind.RGBA8
    assert document.restore_indexed_on_save is True
    assert persistent_window.status_message == (
        "Opened as truecolour; " + main_window.WRITEBACK_ARMED_NOTE
    )
    assert formats.losses_for(document, path) == ()

    assert persistent_window._write_to(path) is True

    after = decode_picture(path.read_bytes())
    assert np.array_equal(after.covered, before.covered)
    assert np.array_equal(after.indices[after.covered], before.indices[before.covered])
    assert persistent_window._document.kind is PixelKind.RGBA8


@pytest.mark.parametrize("kind", ["picture", "flat"])
def test_a_lump_opened_as_truecolour_takes_an_on_palette_pixel_and_refuses_an_off_one(
    persistent_window, open_dialog, tmp_path, monkeypatch, save_refusal_prompt, kind
):
    """Painted with the pencil and saved with a plain Save each time: an
    on-palette colour lands as its index and reopens as that colour, and an
    off-palette one is refused with the file left as the first save wrote it."""
    from daubed.io import flat_doc
    from daubed.io.doom_codec import decode_flat, decode_picture

    palette_path = tmp_path / "playpal.pal"
    palette_path.write_bytes(
        bytes(c for i in range(256) for c in (i, 255 - i, (i * 7) % 256))
    )
    open_dialog.answer = (str(palette_path), "")
    persistent_window.set_open_indexed_as_truecolour(True)
    if kind == "picture":
        path, codec, decode = _write_gappy_lump(tmp_path), picture_doc, decode_picture
    else:
        path, codec, decode = tmp_path / "floor.flat", flat_doc, decode_flat
        path.write_bytes(bytes(range(64)))
    boxes = []
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda _p, t, *a, **k: boxes.append(t))
    )
    monkeypatch.setattr(
        QMessageBox, "critical", staticmethod(lambda _p, t, *a, **k: boxes.append(t))
    )
    assert persistent_window.load_path(path, report_errors=False) is True
    assert persistent_window.document.kind is PixelKind.RGBA8
    # Load Palette goes too: left below, it would undo a ramp onto truecolour.
    assert persistent_window.document.history.undo_items() == ()
    persistent_window.select_tool("pencil")

    persistent_window._picked_value((9, 246, 63, 255))
    _press_canvas(persistent_window.canvas, (1.5, 0.5))
    assert persistent_window.save_file() is True
    saved = path.read_bytes()
    assert decode(saved).indices[0, 1] == 9

    assert persistent_window.load_path(path, report_errors=False) is True
    assert persistent_window.document.layers[0].pixels[0, 1].tolist() == [9, 246, 63, 255]

    persistent_window._picked_value((1, 2, 3, 255))
    _press_canvas(persistent_window.canvas, (0.5, 0.5))
    assert persistent_window.save_file() is False

    assert boxes == []
    assert len(save_refusal_prompt.asked) == 1
    assert codec.PALETTE_OUTGROWN_REFUSED[1:] in save_refusal_prompt.asked[0][1]
    assert path.read_bytes() == saved
    assert not persistent_window.document.history.is_clean


def test_importing_a_doom_picture_hands_the_stored_index_to_the_codec(
    persistent_window, open_dialog, tmp_path, monkeypatch
):
    """The palette question is answered, so the result says nothing about the
    preference; the discriminator is that the option reached the codec."""
    from daubed.io import picture_doc

    _answer_lump_palette(open_dialog, tmp_path)
    received = []
    real_load = picture_doc.load

    def spy(path, **kwargs):
        received.append(kwargs)
        return real_load(path, **kwargs)

    monkeypatch.setattr(picture_doc, "load", spy)
    persistent_window._adopt_document(
        Document(
            size=Size(8, 6),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=np.zeros((6, 8, 4), np.uint8), name="Background")],
        ),
        None,
        append=True,
    )
    persistent_window.set_doom_picture_transparent_index(37)

    persistent_window._import_paths([_write_gappy_lump(tmp_path)])

    assert received == [{"transparent_index": 37}]
    assert len(persistent_window._document.layers) == 2


def test_load_options_are_empty_for_other_and_unclaimed_formats(
    persistent_window, tmp_path
):
    """Empty keeps `load_any` on its one-argument call for every other codec,
    and an unclaimed extension must not raise from here: the caller's own
    `try` is what turns it into a message."""
    persistent_window.set_doom_picture_transparent_index(37)

    assert persistent_window._load_options_for(tmp_path / "a.png", ask=True) == {}
    assert persistent_window._load_options_for(tmp_path / "a.flat", ask=True) == {}
    assert persistent_window._load_options_for(tmp_path / "a.mip", ask=True) == {}
    assert persistent_window._load_options_for(tmp_path / "a.nosuchformat", ask=True) == {}
    assert persistent_window._load_options_for(tmp_path / "a.lmp", ask=True) == {
        "transparent_index": 37
    }
    assert persistent_window.load_path(
        tmp_path / "a.nosuchformat", report_errors=False
    ) is False


def test_the_doom_transparent_index_without_a_store_is_the_default(window):
    window.set_doom_picture_transparent_index(37)

    assert window.doom_picture_transparent_index == 247


# ----------------------------------------------------------------------
# Favourite colours: the window's half (model, routing, persistence)
# ----------------------------------------------------------------------

FAV_RED = (255, 0, 0, 255)
FAV_NEAR_RED = (255, 0, 1, 255)
FAV_BLUE = (0, 0, 255, 255)


def _click_favourite(window, slot, button=Qt.LeftButton) -> None:
    strip = window.colour_dock.favourites_strip
    QTest.mouseClick(strip, button, Qt.NoModifier, strip.slot_rect(slot).center())


def _favourites(*colours) -> FavouriteColours:
    return FavouriteColours(tuple(colours))


def _gpl(path: Path, *rgbs) -> Path:
    lines = ["GIMP Palette", "Name: test", "#"]
    lines += [f"{r} {g} {b}\tc{n}" for n, (r, g, b) in enumerate(rgbs)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _document_with_a_transparent_rgb_twin() -> Document:
    """Index 1 is transparent and shares its RGB with opaque index 3, with the
    transparent index away from 0 so an RGB-only match cannot land right by luck."""
    entries = np.array(
        [
            [0, 0, 0, 255],
            [10, 20, 30, 0],
            [255, 0, 0, 255],
            [10, 20, 30, 255],
        ],
        dtype=np.uint8,
    )
    return Document(
        size=Size(4, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((2, 4), dtype=np.uint8), name="L0")],
        palette=Palette(entries=entries, trns_length=2),
    )


def test_a_favourite_on_an_indexed_document_selects_only_its_exact_index(
    window, sample_png
):
    """Exact match only: a one-off near miss neither selects nor moves the
    palette selection, while the exact colour selects its own index."""
    window.load_path(sample_png)
    window.palette_panel.strip.set_selected(2)
    window._set_favourites(_favourites(FAV_NEAR_RED, FAV_RED))

    _click_favourite(window, 0)
    assert window.palette_panel.selected_index == 2

    _click_favourite(window, 1)
    assert window.palette_panel.selected_index == 1
    _click_favourite(window, 1, Qt.RightButton)
    assert window.palette_panel.secondary_index == 1


def test_an_opaque_favourite_resolves_to_the_opaque_twin_never_the_transparent(
    window, tmp_path
):
    path = tmp_path / "twin.png"
    png_doc.save(_document_with_a_transparent_rgb_twin(), path)
    window.load_path(path)
    window.palette_panel.strip.set_selected(0)
    window._set_favourites(_favourites((10, 20, 30, 255)))

    _click_favourite(window, 0)

    assert window.palette_panel.selected_index == 3


def test_a_truecolour_favourite_sets_primary_on_left_and_secondary_on_right(
    window, square_sample_png
):
    window.load_path(square_sample_png)
    window._set_favourites(_favourites(FAV_RED, FAV_BLUE))

    _click_favourite(window, 0)
    _click_favourite(window, 1, Qt.RightButton)

    assert window.colours_panel.primary_color == FAV_RED
    assert window.colours_panel.secondary_color == FAV_BLUE


def test_a_favourite_click_goes_through_the_eyedroppers_router(
    window, square_sample_png, monkeypatch
):
    """One router for every picked colour, so a favourite cannot drift from
    what the eyedropper does with the same value."""
    window.load_path(square_sample_png)
    window._set_favourites(_favourites(FAV_RED))
    calls = []
    monkeypatch.setattr(
        window, "_picked_value", lambda value, secondary=False: calls.append(
            (value, secondary)
        )
    )
    _click_favourite(window, 0, Qt.RightButton)
    assert calls == [(FAV_RED, True)]


def test_a_greyed_favourite_still_selects_and_says_why_on_the_status_bar(
    window, sample_png
):
    from daubed.ui.favourites_strip import NOT_IN_PALETTE_REASON

    window.load_path(sample_png)
    window.palette_panel.strip.set_selected(2)
    window._set_favourites(_favourites(FAV_RED, FAV_NEAR_RED))

    _click_favourite(window, 1)

    assert window.colour_dock.favourites_strip.selected_slot == 1
    assert window.status_message == f"#ff0001ff: {NOT_IN_PALETTE_REASON}"
    assert window.palette_panel.selected_index == 2
    assert window.colour_dock.remove_favourite_button.isEnabled() is True


def test_favourite_edits_are_not_document_state(window, sample_png, favourite_prompts):
    """No history item and no modified marker for Add, Remove or Clear: the
    strip is an app preference and has no history tier to belong to. Started
    empty, since both colours added here are among the starters."""
    favourite_prompts.clear.answer = True
    window.load_path(sample_png)
    window._set_favourites(FavouriteColours())
    history = window.document.history
    depth = len(history.undo_items())
    window.palette_panel.strip.set_selected(1)

    window.colour_dock.add_favourite_button.click()
    assert window.favourites.colours == (FAV_RED,)
    window.palette_panel.strip.set_selected(2)
    window.colour_dock.add_favourite_button.click()
    window.colour_dock.favourites_strip.set_selected_slot(0)
    assert window.remove_favourite() is True
    assert window.favourites.colours == ((0, 255, 0, 255),)
    window._actions["favourites-clear"].trigger()
    assert len(window.favourites) == 0

    assert len(history.undo_items()) == depth
    assert history.is_clean is True


def test_add_refuses_a_duplicate_with_its_reason(window, square_sample_png):
    from daubed.core.favourites import PRESENT_REASON

    window.load_path(square_sample_png)
    window._set_favourites(FavouriteColours())
    window.colours_panel.set_primary(FAV_RED)
    assert window.add_favourite() is True
    assert window.add_favourite() is False
    assert window.status_message == PRESENT_REASON
    assert window.favourites.colours == (FAV_RED,)


FAV_GREEN = (0, 255, 0, 255)
FAV_WHITE = (255, 255, 255, 255)


# Control: revert `add_favourite` to `self._favourites.add(...)` alone; the
# colour lands at the end and nothing new is selected.
def test_add_with_a_selection_inserts_after_it_and_selects_the_new_slot(
    window, square_sample_png
):
    window.load_path(square_sample_png)
    window._set_favourites(_favourites(FAV_RED, FAV_GREEN, FAV_BLUE))
    dock = window.colour_dock
    dock.select_favourite(0)
    window.colours_panel.set_primary(FAV_WHITE)
    assert window.add_favourite() is True
    window.colours_panel.set_primary(FAV_NEAR_RED)
    assert window.add_favourite() is True
    assert window.favourites.colours == (
        FAV_RED, FAV_WHITE, FAV_NEAR_RED, FAV_GREEN, FAV_BLUE,
    )
    assert dock.favourites_strip.selected_slot == 2
    assert dock.remove_favourite_button.isEnabled() is True


def test_add_with_nothing_selected_appends(window, square_sample_png):
    window.load_path(square_sample_png)
    window._set_favourites(_favourites(FAV_RED, FAV_GREEN))
    window.colour_dock.select_favourite(-1)
    window.colours_panel.set_primary(FAV_WHITE)
    assert window.add_favourite() is True
    assert window.favourites.colours == (FAV_RED, FAV_GREEN, FAV_WHITE)
    assert window.colour_dock.favourites_strip.selected_slot == -1


def test_set_replaces_the_selected_slot_and_persists(qapp, tmp_path, square_sample_png):
    path = tmp_path / "daubED.ini"
    window = _stored_favourites_window(path)
    try:
        window.load_path(square_sample_png)
        window._set_favourites(_favourites(FAV_RED, FAV_GREEN, FAV_BLUE))
        window.colour_dock.select_favourite(1)
        window.colours_panel.set_primary(FAV_WHITE)
        assert window.colour_dock.set_favourite_button.isEnabled() is True
        window.colour_dock.set_favourite_button.click()
        assert window.favourites.colours == (FAV_RED, FAV_WHITE, FAV_BLUE)
        assert window.colour_dock.favourites_strip.selected_slot == 1
    finally:
        _close_after_flush(window)
    again = _stored_favourites_window(path)
    try:
        assert again.favourites.colours == (FAV_RED, FAV_WHITE, FAV_BLUE)
    finally:
        _close_after_flush(again)


def test_set_refuses_with_its_reason_on_the_button_and_the_status_bar(
    window, square_sample_png
):
    from daubed.core.favourites import PRESENT_REASON, SAME_COLOUR_REASON
    from daubed.ui.colour_dock import NOTHING_SELECTED_REASON
    from daubed.ui.favourites_strip import NO_DOCUMENT_REASON

    dock = window.colour_dock
    button = dock.set_favourite_button
    window._set_favourites(_favourites(FAV_RED, FAV_GREEN))

    def refused(reason):
        assert button.isEnabled() is False
        assert button.toolTip() == reason
        assert window.set_favourite() is False
        assert window.status_message == reason
        assert window.favourites.colours == (FAV_RED, FAV_GREEN)

    refused(NOTHING_SELECTED_REASON)
    dock.select_favourite(0)
    refused(NO_DOCUMENT_REASON)
    window.load_path(square_sample_png)
    window.colours_panel.set_primary(FAV_GREEN)
    refused(PRESENT_REASON)
    window.colours_panel.set_primary(FAV_RED)
    refused(SAME_COLOUR_REASON)


def _double_click_favourite(window, slot) -> None:
    strip = window.colour_dock.favourites_strip
    centre = strip.slot_rect(slot).center()
    QTest.mouseClick(strip, Qt.LeftButton, Qt.NoModifier, centre)
    QTest.mouseDClick(strip, Qt.LeftButton, Qt.NoModifier, centre)
    QTest.mouseRelease(strip, Qt.LeftButton, Qt.NoModifier, centre)
    # The edit is queued, so the picker never opens inside the mouse handler.
    QCoreApplication.processEvents()


@pytest.mark.parametrize(
    ("answer", "expected", "status"),
    [
        (FAV_WHITE, (FAV_RED, FAV_WHITE, FAV_BLUE), None),
        (None, (FAV_RED, FAV_GREEN, FAV_BLUE), None),
        (FAV_BLUE, (FAV_RED, FAV_GREEN, FAV_BLUE), "already a favourite"),
        # OK on the slot's own colour is a no-op, not a refusal.
        (FAV_GREEN, (FAV_RED, FAV_GREEN, FAV_BLUE), None),
    ],
    ids=["ok", "cancel", "duplicate", "same"],
)
def test_a_double_click_edits_the_slot_in_the_picker(
    window, monkeypatch, answer, expected, status
):
    """No document needed: favourites are app state."""
    window._set_favourites(_favourites(FAV_RED, FAV_GREEN, FAV_BLUE))
    asked = []

    def ask(current):
        asked.append(current)
        return answer

    monkeypatch.setattr(window, "_ask_for_favourite_colour", ask)
    _double_click_favourite(window, 1)
    assert asked == [FAV_GREEN]
    assert window.favourites.colours == expected
    assert window.colour_dock.favourites_strip.selected_slot == 1
    if status:
        assert status in window.status_message
    else:
        assert "already" not in (window.status_message or "")


def test_the_edit_picker_is_titled_edit_favourite_and_seeded(window, monkeypatch):
    calls = []
    monkeypatch.setattr(
        window, "_ask_for_colour", lambda current, title: calls.append((current, title))
    )
    window._set_favourites(_favourites(FAV_RED, FAV_GREEN))
    assert window.edit_favourite(1) is False
    assert calls == [(FAV_GREEN, "Edit Favourite")]


def _drag_favourite(window, slot, end, *, release_at=None) -> None:
    from PyQt5.QtGui import QMouseEvent

    strip = window.colour_dock.favourites_strip
    QTest.mousePress(strip, Qt.LeftButton, Qt.NoModifier, strip.slot_rect(slot).center())
    QApplication.sendEvent(
        strip,
        QMouseEvent(
            QEvent.MouseMove, end, strip.mapToGlobal(end),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        ),
    )
    QTest.mouseRelease(strip, Qt.LeftButton, Qt.NoModifier, release_at or end)


def test_dragging_a_favourite_moves_it_selects_it_and_persists(qapp, tmp_path):
    path = tmp_path / "daubED.ini"
    window = _stored_favourites_window(path)
    try:
        window._set_favourites(_favourites(FAV_RED, FAV_GREEN, FAV_BLUE, FAV_WHITE))
        strip = window.colour_dock.favourites_strip
        # The first colour to the gap after the third.
        _drag_favourite(window, 0, strip.slot_rect(2).topRight() + QPoint(-1, 2))
        assert window.favourites.colours == (FAV_GREEN, FAV_BLUE, FAV_RED, FAV_WHITE)
        assert strip.selected_slot == 2
    finally:
        _close_after_flush(window)
    again = _stored_favourites_window(path)
    try:
        assert again.favourites.colours == (FAV_GREEN, FAV_BLUE, FAV_RED, FAV_WHITE)
    finally:
        _close_after_flush(again)


def test_a_favourite_dragged_off_the_strip_stays_where_it_was(window):
    window._set_favourites(_favourites(FAV_RED, FAV_GREEN, FAV_BLUE))
    strip = window.colour_dock.favourites_strip
    end = strip.slot_rect(2).topRight()
    _drag_favourite(window, 0, end, release_at=QPoint(-40, -40))
    assert window.favourites.colours == (FAV_RED, FAV_GREEN, FAV_BLUE)
    assert not strip.is_dragging


def test_removing_leaves_the_neighbour_selected_for_the_next_remove(window):
    window._set_favourites(_favourites(FAV_RED, FAV_NEAR_RED, FAV_BLUE))
    window.colour_dock.favourites_strip.set_selected_slot(2)
    window.colour_dock._update_favourite_buttons()
    window.colour_dock.remove_favourite_button.click()
    window.colour_dock.remove_favourite_button.click()
    assert window.favourites.colours == (FAV_RED,)
    assert window.colour_dock.remove_favourite_button.isEnabled() is True


def test_favourites_survive_a_close_and_reopen_against_a_real_ini(qapp, tmp_path):
    """Read back through a raw `QSettings` over the same file: the instance that
    wrote it would answer from Qt's in-process cache."""
    from PyQt5.QtCore import QSettings

    path = tmp_path / "daubED.ini"
    first_settings = WindowSettings(QSettings(str(path), QSettings.IniFormat))
    first = MainWindow(settings=first_settings)
    try:
        first._set_favourites(_favourites(FAV_RED, FAV_BLUE))
        first_settings.flush()
    finally:
        first.close()
        first.deleteLater()

    raw = QSettings(str(path), QSettings.IniFormat)
    assert json.loads(raw.value(settings_module.KEY_FAVOURITE_COLOURS)) == [
        "#ff0000ff",
        "#0000ffff",
    ]
    second = MainWindow(
        settings=WindowSettings(QSettings(str(path), QSettings.IniFormat))
    )
    try:
        assert second.favourites.colours == (FAV_RED, FAV_BLUE)
        assert second.colour_dock.favourites.colours == (FAV_RED, FAV_BLUE)
    finally:
        second.close()
        second.deleteLater()


def _stored_favourites_window(path: Path, stored=None) -> MainWindow:
    """A window over the ini at `path`, after writing `stored` (raw text, or
    nothing for an absent key) through a separate raw `QSettings`."""
    from PyQt5.QtCore import QSettings

    if stored is not None:
        raw = QSettings(str(path), QSettings.IniFormat)
        raw.setValue(settings_module.KEY_FAVOURITE_COLOURS, stored)
        raw.sync()
    return MainWindow(settings=WindowSettings(QSettings(str(path), QSettings.IniFormat)))


def _raw_favourites(path: Path):
    """The stored favourites text as a later process would read it, or None."""
    from PyQt5.QtCore import QSettings

    return QSettings(str(path), QSettings.IniFormat).value(
        settings_module.KEY_FAVOURITE_COLOURS
    )


def _close_after_flush(window) -> None:
    window._settings.flush()
    window.close()
    window.deleteLater()


# Control: reverted by testing `settings.favourite_colours` (truthiness) in
# place of `has_favourite_colours`; the explicit-empty reopen reseeds and this
# goes red.
@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        (None, "starter"),
        ("[]", ()),
        ('["#ff000080", "#00000000", "#0000ffff"]', ((255, 0, 0, 128), (0, 0, 0, 0), FAV_BLUE)),
        ('["#ff0000ff", "#0000', ()),
        ('["#0000ffff", 7, "red", "#0000ffff", "#ff000080"]', (FAV_BLUE, (255, 0, 0, 128))),
    ],
    ids=["absent", "explicit-empty", "custom-with-alpha", "corrupt", "mixed-malformed"],
)
def test_startup_seeds_the_starter_colours_only_when_none_were_ever_stored(
    qapp, tmp_path, stored, expected
):
    """Presence decides, never emptiness: a stored `[]` is a Clear the user
    chose, and a damaged blob is kept as it is rather than rewritten. Checked
    over three launches against a real ini, read raw between them."""
    starter = FavouriteColours.starter().colours
    want = starter if expected == "starter" else expected
    path = tmp_path / "daubED.ini"
    window = _stored_favourites_window(path, stored)
    try:
        assert window.favourites.colours == want
        assert window.colour_dock.favourites.colours == want
    finally:
        _close_after_flush(window)
    if stored is None:
        assert json.loads(_raw_favourites(path)) == [
            f"#{r:02x}{g:02x}{b:02x}{a:02x}" for r, g, b, a in starter
        ]
    else:
        assert _raw_favourites(path) == stored, "startup rewrote a stored collection"
    for _launch in range(2):
        again = _stored_favourites_window(path)
        try:
            assert again.favourites.colours == want
        finally:
            _close_after_flush(again)


def test_a_cleared_collection_stays_empty_on_every_later_launch(
    qapp, tmp_path, favourite_prompts
):
    favourite_prompts.clear.answer = True
    path = tmp_path / "daubED.ini"
    first = _stored_favourites_window(path)
    try:
        assert first.favourites == FavouriteColours.starter()
        assert first.clear_favourites() is True
    finally:
        _close_after_flush(first)
    assert _raw_favourites(path) == "[]"
    for _launch in range(2):
        again = _stored_favourites_window(path)
        try:
            assert len(again.favourites) == 0
        finally:
            _close_after_flush(again)


# Control: reverted by dropping the `keep_favourites` branch from startup; the
# Keep-off launch shows the stored set and this goes red.
def test_keep_off_launches_with_the_starters_and_leaves_the_store_alone(
    qapp, tmp_path
):
    """Off changes only what a launch shows: the stored set is not rewritten,
    an edit made while off still saves, and turning Keep back on brings that
    stored set back at the next launch."""
    stored = '["#0000ffff"]'
    path = tmp_path / "daubED.ini"
    window = _stored_favourites_window(path, stored)
    try:
        assert window.keep_favourites is True
        assert window.favourites.colours == (FAV_BLUE,)
        window.set_keep_favourites(False)
    finally:
        _close_after_flush(window)

    off = _stored_favourites_window(path)
    try:
        assert off.keep_favourites is False
        assert off.favourites == FavouriteColours.starter()
        assert _raw_favourites(path) == stored, "a Keep-off launch rewrote the store"
        off._set_favourites(FavouriteColours((FAV_RED,)))
        off.set_keep_favourites(True)
    finally:
        _close_after_flush(off)

    on = _stored_favourites_window(path)
    try:
        assert on.favourites.colours == (FAV_RED,)
    finally:
        _close_after_flush(on)


@pytest.mark.parametrize("route", ["method", "action"])
def test_clear_asks_first_and_a_declined_clear_changes_nothing(
    qapp, tmp_path, favourite_prompts, route
):
    """Favourites have no undo, so Clear asks, through the More menu item and
    a bound key alike, since both trigger the one action. Declined (Cancel,
    Escape and the close box all answer no) the collection, its selection and
    the stored value are as they were; accepted, it empties; an empty
    collection is not asked about again."""
    stored = '["#ff0000ff", "#0000ffff"]'
    path = tmp_path / "daubED.ini"
    window = _stored_favourites_window(path, stored)
    action = window._actions["favourites-clear"]
    clear = window.clear_favourites if route == "method" else action.trigger
    try:
        before = window.favourites
        window.colour_dock.favourites_strip.set_selected_slot(1)

        assert clear() is (False if route == "method" else None)
        assert favourite_prompts.clear.asked == [(2,)]
        assert window.favourites == window.colour_dock.favourites == before
        assert window.colour_dock.favourites_strip.selected_slot == 1
        assert window._settings.flush() is True
        assert _raw_favourites(path) == stored

        favourite_prompts.clear.answer = True
        assert clear() is (True if route == "method" else None)
        assert favourite_prompts.clear.asked == [(2,), (2,)]
        assert len(window.favourites) == len(window.colour_dock.favourites) == 0
        assert action.isEnabled() is False
        assert window.clear_favourites() is False
        assert len(favourite_prompts.clear.asked) == 2
    finally:
        _close_after_flush(window)
    assert _raw_favourites(path) == "[]"


def test_a_window_with_no_store_starts_with_the_starter_colours(window):
    assert window.favourites == FavouriteColours.starter()
    assert window.colour_dock.favourites == FavouriteColours.starter()


def test_every_favourites_control_works_with_no_settings_store(
    window, square_sample_png, tmp_path, favourite_prompts
):
    favourite_prompts.clear.answer = True
    window.load_path(square_sample_png)
    assert window.favourites == FavouriteColours.starter()
    window.colours_panel.set_primary((12, 34, 56, 255))
    assert window.add_favourite() is True
    assert window.import_favourites_path(_gpl(tmp_path / "a.gpl", (1, 2, 3))) is True
    assert window.favourites.colours[-2:] == ((12, 34, 56, 255), (1, 2, 3, 255))
    window.colour_dock.favourites_strip.set_selected_slot(0)
    assert window.remove_favourite() is True
    assert window.favourites.colours[0] == FavouriteColours.starter().colours[1]
    assert window.load_favourites_path(_gpl(tmp_path / "b.gpl", (4, 5, 6))) is True
    assert window.favourites.colours == ((4, 5, 6, 255),)
    assert window.save_favourites_path(tmp_path / "out.txt") is True
    assert (tmp_path / "out.txt").exists()
    window.set_favourite_rows(5)
    assert window.favourite_rows == 5
    assert window.colour_dock.favourites_scroll.preferred_rows == 5
    assert window.clear_favourites() is True
    assert len(window.favourites) == 0


def test_import_appends_with_dedupe_rather_than_replacing(window, tmp_path):
    window._set_favourites(_favourites(FAV_RED))
    source = _gpl(tmp_path / "p.gpl", (0, 0, 255), (255, 0, 0), (0, 0, 255), (9, 9, 9))

    assert window.import_favourites_path(source) is True

    assert window.favourites.colours == (FAV_RED, FAV_BLUE, (9, 9, 9, 255))
    assert window.status_message == "Imported 2 colours from p.gpl."


def test_import_fills_to_capacity_and_says_how_many_did_not_fit(window, tmp_path):
    from daubed.core.favourites import FULL_REASON

    window._set_favourites(
        FavouriteColours(tuple((i, 40, 80, 255) for i in range(CAPACITY - 2)))
    )
    source = _gpl(tmp_path / "five.gpl", *[(200, i, 0) for i in range(5)])

    window.import_favourites_path(source)

    assert len(window.favourites) == CAPACITY
    assert window.favourites.colours[-2:] == ((200, 0, 0, 255), (200, 1, 0, 255))
    assert window.status_message == (
        f"Imported 2 colours from five.gpl. 3 more did not fit: {FULL_REASON}"
    )


def test_an_unreadable_import_reports_on_the_status_bar_and_changes_nothing(
    window, tmp_path
):
    window._set_favourites(_favourites(FAV_RED))
    bad = tmp_path / "bad.gpl"
    bad.write_text("not a palette\n")

    assert window.import_favourites_path(bad) is False

    assert window.favourites.colours == (FAV_RED,)
    assert window.status_message.startswith("Could not import favourites from bad.gpl:")


@pytest.mark.parametrize("operation", ["load_favourites", "import_favourites"])
def test_an_unreadable_pick_in_the_dialog_also_shows_an_error_box(
    window, tmp_path, monkeypatch, operation
):
    """A timed status message alone made a refused pick look like a no-op."""
    window._set_favourites(_favourites(FAV_RED))
    bad = tmp_path / "bad.gpl"
    bad.write_text("not a palette\n")
    monkeypatch.setattr(
        main_window.QFileDialog, "getOpenFileName", lambda *a, **k: (str(bad), "")
    )
    shown = []
    monkeypatch.setattr(
        main_window.QMessageBox, "critical", lambda *a, **k: shown.append(a[1:])
    )

    getattr(window, operation)()

    ((title, text),) = shown
    assert title == "Could not read palette"
    assert text.startswith("bad.gpl\n\n")
    assert window.favourites.colours == (FAV_RED,)


def test_import_path_takes_the_requested_block(window, tmp_path):
    window._set_favourites(FavouriteColours())
    source = tmp_path / "two.pal"
    source.write_bytes(bytes([1, 1, 1] * 256) + bytes([2, 2, 2] * 256))
    window.import_favourites_path(source, block=1)
    assert window.favourites.colours == ((2, 2, 2, 255),)


@pytest.mark.parametrize("operation", ["import_favourites_path", "load_favourites_path"])
@pytest.mark.parametrize("block", [2, -1, True])
def test_an_invalid_block_refuses_rather_than_clamping(window, tmp_path, operation, block):
    """-1 would otherwise be Python's last block, and True block 1."""
    window._set_favourites(_favourites(FAV_RED))
    source = tmp_path / "two.pal"
    source.write_bytes(bytes([1, 1, 1] * 256) + bytes([2, 2, 2] * 256))

    assert getattr(window, operation)(source, block=block) is False

    assert window.favourites.colours == (FAV_RED,)
    assert window.status_message == f"two.pal has 2 palettes; there is no palette {block!r}."


@pytest.mark.parametrize("blocks", [1, 2])
def test_the_import_dialog_asks_for_a_block_only_when_there_are_several(
    window, tmp_path, monkeypatch, blocks
):
    window._set_favourites(FavouriteColours())
    source = tmp_path / "blocks.pal"
    source.write_bytes(b"".join(bytes([n + 1] * 768) for n in range(blocks)))
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(source), ""),
    )
    asked = []

    def pick_last(parent, title, label, items, current, editable):
        asked.append(list(items))
        return items[-1], True

    monkeypatch.setattr(main_window.QInputDialog, "getItem", pick_last)

    window.import_favourites()

    assert len(asked) == (1 if blocks > 1 else 0)
    assert window.favourites.colours == ((blocks, blocks, blocks, 255),)


def test_importing_a_playpal_wad_asks_which_of_its_palettes(window, tmp_path, monkeypatch):
    """A synthetic WAD: header, the PLAYPAL lump's three flat blocks, then the
    directory. The picker lists all three and the chosen one is imported."""
    import struct

    window._set_favourites(FavouriteColours())
    playpal = b"".join(bytes([10 * (n + 1)] * 768) for n in range(3))
    directory = struct.pack("<II8s", 12, len(playpal), b"PLAYPAL")
    source = tmp_path / "doom.wad"
    source.write_bytes(
        struct.pack("<4sII", b"IWAD", 1, 12 + len(playpal)) + playpal + directory
    )
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(source), ""),
    )
    asked = []

    def pick_middle(parent, title, label, items, current, editable):
        asked.append(list(items))
        return items[1], True

    monkeypatch.setattr(main_window.QInputDialog, "getItem", pick_middle)

    window.import_favourites()

    (labels,) = asked
    assert len(labels) == 3 and labels[0] == "0 - base"
    assert window.favourites.colours == ((20, 20, 20, 255),)


def test_a_short_paintnet_txt_imports_only_its_own_colours(window, tmp_path):
    """Read at the file's own length, so no padding white joins them: the
    document palette reader would pad this list to 256 with opaque white."""
    window._set_favourites(FavouriteColours())
    source = tmp_path / "short.txt"
    source.write_text("; three colours\nff102030\nff405060\n80708090\n")

    assert window.import_favourites_path(source) is True

    assert window.favourites.colours == (
        (16, 32, 48, 255), (64, 80, 96, 255), (112, 128, 144, 128)
    )
    assert window.status_message == "Imported 3 colours from short.txt."


def _paintnet(path: Path, *rgbas) -> Path:
    path.write_text("".join(f"{a:02x}{r:02x}{g:02x}{b:02x}\n" for r, g, b, a in rgbas))
    return path


def _distinct_favourites(count: int, green: int = 0) -> FavouriteColours:
    return FavouriteColours(tuple((i % 256, green, i // 256, 255) for i in range(count)))


def _choose_file(monkeypatch, path) -> None:
    monkeypatch.setattr(
        main_window.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), "")
    )


def test_load_replaces_with_first_occurrences_where_import_appends(window, tmp_path):
    source = _gpl(tmp_path / "p.gpl", (0, 0, 255), (9, 9, 9), (0, 0, 255), (255, 0, 0))

    window._set_favourites(_favourites(FAV_RED, FAV_NEAR_RED))
    assert window.load_favourites_path(source) is True
    assert window.favourites.colours == (FAV_BLUE, (9, 9, 9, 255), FAV_RED)
    assert window.status_message == "Loaded 3 colours from p.gpl."

    window._set_favourites(_favourites(FAV_NEAR_RED))
    assert window.import_favourites_path(source) is True
    assert window.favourites.colours == (FAV_NEAR_RED, FAV_BLUE, (9, 9, 9, 255), FAV_RED)


def test_load_path_takes_the_requested_block(window, tmp_path):
    source = tmp_path / "two.pal"
    source.write_bytes(bytes([1, 1, 1] * 256) + bytes([2, 2, 2] * 256))
    assert window.load_favourites_path(source, block=1) is True
    assert window.favourites.colours == ((2, 2, 2, 255),)


def test_loading_a_full_256_colour_palette_fills_the_strip_in_one_go(window, tmp_path):
    source = tmp_path / "ramp.pal"
    source.write_bytes(bytes(c for i in range(256) for c in (i, 255 - i, 7)))
    assert window.load_favourites_path(source) is True
    assert len(window.favourites) == 256
    assert window.favourites.is_full


# Control: reverted by skipping the replacement question (applying the
# candidate whatever it answers); the cancelled load replaces and this goes red.
def test_a_cancelled_replacement_changes_nothing_anywhere(
    qapp, tmp_path, monkeypatch, favourite_prompts
):
    """Model, dock, stored text, slot and scroll all as they were, and the
    question named the file and both counts."""
    path = tmp_path / "daubED.ini"
    window = _stored_favourites_window(path, '["#ff0000ff", "#0000ffff"]')
    try:
        window.colour_dock.favourites_strip.set_selected_slot(1)
        _choose_file(monkeypatch, _gpl(tmp_path / "new.gpl", (1, 2, 3), (4, 5, 6), (1, 2, 3)))

        assert window.load_favourites() is False

        assert favourite_prompts.replace.asked == [("new.gpl", 2, 2)]
        assert window.favourites.colours == (FAV_RED, FAV_BLUE)
        assert window.colour_dock.favourites.colours == (FAV_RED, FAV_BLUE)
        assert window.colour_dock.favourites_strip.selected_slot == 1
        window._settings.flush()
        assert _raw_favourites(path) == '["#ff0000ff", "#0000ffff"]'

        favourite_prompts.replace.answer = True
        assert window.load_favourites() is True
        assert window.favourites.colours == ((1, 2, 3, 255), (4, 5, 6, 255))
        window._settings.flush()
        assert json.loads(_raw_favourites(path)) == ["#010203ff", "#040506ff"]
    finally:
        _close_after_flush(window)


@pytest.mark.parametrize("current", ["empty", "identical"])
def test_load_asks_only_when_it_would_discard_a_different_collection(
    window, tmp_path, monkeypatch, favourite_prompts, current
):
    source = _gpl(tmp_path / "p.gpl", (1, 2, 3), (4, 5, 6))
    window._set_favourites(
        FavouriteColours() if current == "empty"
        else _favourites((1, 2, 3, 255), (4, 5, 6, 255))
    )
    _choose_file(monkeypatch, source)

    assert window.load_favourites() is True

    assert favourite_prompts.replace.asked == []
    assert window.favourites.colours == ((1, 2, 3, 255), (4, 5, 6, 255))
    if current == "identical":
        assert window.status_message == "The favourites already match p.gpl."


def test_cancelling_the_block_picker_loads_nothing(
    window, tmp_path, monkeypatch, favourite_prompts
):
    window._set_favourites(_favourites(FAV_RED))
    source = tmp_path / "two.pal"
    source.write_bytes(bytes([1, 1, 1] * 256) + bytes([2, 2, 2] * 256))
    _choose_file(monkeypatch, source)
    monkeypatch.setattr(
        main_window.QInputDialog, "getItem", lambda *a: ("1", False)
    )
    favourite_prompts.replace.answer = True

    assert window.load_favourites() is False

    assert window.favourites.colours == (FAV_RED,)
    assert favourite_prompts.replace.asked == []


def test_loading_a_picked_block_asks_about_that_block(
    window, tmp_path, monkeypatch, favourite_prompts
):
    window._set_favourites(_favourites(FAV_RED))
    source = tmp_path / "two.pal"
    source.write_bytes(bytes([1, 1, 1] * 256) + bytes([2, 2, 2] * 128 + [3, 3, 3] * 128))
    _choose_file(monkeypatch, source)
    monkeypatch.setattr(main_window.QInputDialog, "getItem", lambda *a: (a[3][1], True))
    favourite_prompts.replace.answer = True

    assert window.load_favourites() is True

    assert favourite_prompts.replace.asked == [("two.pal", 1, 2)]
    assert window.favourites.colours == ((2, 2, 2, 255), (3, 3, 3, 255))


def test_replacing_a_same_length_collection_resets_selection_hover_and_scroll(
    qapp, tmp_path
):
    """Equal length on purpose: a shorter replacement would clamp the old
    slot away anyway and pass for the wrong reason."""
    window = MainWindow()
    try:
        window.resize(*DEFAULT_WINDOW_SIZE)
        window.show()
        window.set_favourite_rows(1)
        window._set_favourites(_distinct_favourites(256))
        qapp.processEvents()
        dock = window.colour_dock
        strip = dock.favourites_strip
        bar = dock.favourites_scroll.verticalScrollBar()
        assert bar.maximum() > 0, "the strip has to scroll for this to mean anything"
        bar.setValue(bar.maximum())
        strip.set_selected_slot(200)
        strip._hover = 201
        dock._favourite_hovered(201)
        dock._update_favourite_buttons()
        assert dock.remove_favourite_button.isEnabled()
        assert strip.toolTip()

        source = tmp_path / "other.pal"
        source.write_bytes(bytes(c for i in range(256) for c in (i, 99, 1)))
        assert window.load_favourites_path(source) is True
        qapp.processEvents()

        assert len(window.favourites) == 256
        assert strip.selected_slot == -1
        assert strip._hover == -1
        assert strip.toolTip() == FAVOURITE_GESTURES_TIP
        assert bar.value() == 0
        assert dock.remove_favourite_button.isEnabled() is False
    finally:
        window.close()
        window.deleteLater()


def test_removing_rows_clamps_the_scroll_position(qapp):
    window = MainWindow()
    try:
        window.resize(*DEFAULT_WINDOW_SIZE)
        window.show()
        window.set_favourite_rows(1)
        window._set_favourites(_distinct_favourites(256))
        qapp.processEvents()
        bar = window.colour_dock.favourites_scroll.verticalScrollBar()
        bar.setValue(bar.maximum())
        window._set_favourites(_distinct_favourites(3))
        qapp.processEvents()
        assert bar.maximum() == 0
        assert bar.value() == 0
    finally:
        window.close()
        window.deleteLater()


# Control: reverted by removing `palette_io._read_png`'s two translations; an
# expected parse error escapes Load and Import and this goes red.
@pytest.mark.parametrize("operation", ["load_favourites_path", "import_favourites_path"])
@pytest.mark.parametrize("case", sorted(MALFORMED_PALETTE_PNGS))
def test_a_malformed_png_is_refused_by_load_and_import_and_changes_nothing(
    window, tmp_path, operation, case
):
    window._set_favourites(_favourites(FAV_RED, FAV_BLUE))
    window.colour_dock.favourites_strip.set_selected_slot(1)
    source = tmp_path / "bad.png"
    source.write_bytes(MALFORMED_PALETTE_PNGS[case]())

    assert getattr(window, operation)(source) is False

    verb = "load" if operation.startswith("load") else "import"
    assert window.status_message.startswith(f"Could not {verb} favourites from bad.png:")
    assert window.favourites.colours == (FAV_RED, FAV_BLUE)
    assert window.colour_dock.favourites_strip.selected_slot == 1


def test_an_overlong_or_broken_paintnet_file_is_refused_not_truncated(window, tmp_path):
    window._set_favourites(_favourites(FAV_RED))
    source = _paintnet(tmp_path / "long.txt", *[(i, 0, 0, 255) for i in range(256)])
    source.write_text(source.read_text() + "ff000001\n")
    assert window.load_favourites_path(source) is False
    assert window.favourites.colours == (FAV_RED,)
    assert "more than the 256" in window.status_message


# Control: reverted by ignoring `pad_paintnet` in `_read_paintnet_txt`; the
# reload acquires a padding white and this goes red.
@pytest.mark.parametrize("count", [1, 24, 256])
def test_favourites_round_trip_exactly_through_the_default_paintnet_file(
    window, tmp_path, count
):
    """Count, order and all four channels, hidden RGB under alpha 0 included,
    and no synthetic white on reload. None of these is white."""
    colours = tuple((i % 256, 7, i // 256, (i * 37) % 256) for i in range(count))
    window._set_favourites(FavouriteColours(colours))
    target = tmp_path / "favourites.txt"

    assert window.save_favourites_path(target) is True
    window._set_favourites(FavouriteColours())
    assert window.load_favourites_path(target) is True

    assert window.favourites.colours == colours


def test_the_paintnet_file_holds_literal_aarrggbb_lines(window, tmp_path):
    window._set_favourites(
        _favourites((0x10, 0x20, 0x30, 0xFF), (0xAB, 0xCD, 0xEF, 0x00), (0x10, 0x20, 0x30, 0x80))
    )
    target = tmp_path / "favourites.txt"

    assert window.save_favourites_path(target) is True

    assert target.read_bytes() == (
        b"; paint.net Palette File\n"
        b"; 3 colours, one AARRGGBB value per line\n"
        b"FF102030\n00ABCDEF\n80102030\n"
    )
    assert window.status_message == (
        "Saved 3 favourites to favourites.txt as a Paint.NET palette."
    )


_LOSSY_FAVOURITES = (
    (255, 0, 0, 128),
    (171, 205, 239, 0),
    (0, 0, 255, 255),
    (1, 2, 3, 0),
)
_LOSSY_RGB = bytes([255, 0, 0, 171, 205, 239, 0, 0, 255, 1, 2, 3])


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "f.gpl",
            b"GIMP Palette\nName: Favourites\n#\n"
            b"255   0   0\tIndex 0\n171 205 239\tIndex 1\n"
            b"  0   0 255\tIndex 2\n  1   2   3\tIndex 3\n",
        ),
        ("f.pal", _LOSSY_RGB + bytes(768 - 12)),
        ("f.act", _LOSSY_RGB + bytes(768 - 12) + bytes([0, 4, 0, 1])),
    ],
)
def test_each_lossy_format_keeps_what_it_can_once_the_loss_is_agreed(
    window, tmp_path, name, expected
):
    """Independent expected bytes: four entries in GIMP's text, black padding
    to 768 in a raw block, and the ACT trailer naming the count and only the
    first transparent entry."""
    window._set_favourites(FavouriteColours(_LOSSY_FAVOURITES))
    target = tmp_path / name

    assert window.save_favourites_path(target) is False
    assert not target.exists()
    assert window.status_message.startswith(f"Favourites not saved to {name}:")

    assert window.save_favourites_path(target, allow_losses=True) is True
    assert target.read_bytes() == expected
    assert "Not kept:" in window.status_message


def test_a_jasc_save_keeps_the_count_and_rgb(window, tmp_path):
    window._set_favourites(FavouriteColours(_LOSSY_FAVOURITES))
    target = tmp_path / "f.pal"
    jasc = palette_io.save_filter_entry("jasc")
    assert window.save_favourites_path(target, jasc, allow_losses=True) is True
    assert target.read_bytes() == (
        b"JASC-PAL\r\n0100\r\n4\r\n255 0 0\r\n171 205 239\r\n0 0 255\r\n1 2 3\r\n"
    )


def test_saving_an_empty_collection_or_an_unknown_extension_refuses(window, tmp_path):
    window._set_favourites(FavouriteColours())
    assert window.save_favourites_path(tmp_path / "f.txt") is False
    assert window.status_message == "There are no favourites to save."
    assert window.save_favourites_as() is False

    window._set_favourites(_favourites(FAV_RED))
    assert window.save_favourites_path(tmp_path / "f.bmp") is False
    assert window.status_message.startswith("Could not save favourites: f.bmp")
    assert list(tmp_path.iterdir()) == []


def test_a_failed_write_keeps_the_existing_file_and_says_so(
    window, tmp_path, monkeypatch
):
    target = tmp_path / "f.txt"
    target.write_bytes(b"previous contents")
    window._set_favourites(_favourites(FAV_RED))

    def die(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(palette_io.atomic.os, "replace", die)

    assert window.save_favourites_path(target) is False

    assert target.read_bytes() == b"previous contents"
    assert [p.name for p in tmp_path.iterdir()] == ["f.txt"]
    assert window.status_message == "Could not save favourites to f.txt: disk full"


def _choose_save(monkeypatch, path, selected="") -> list:
    asked = []

    def choose(*args):
        asked.append(args)
        return str(path), selected

    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName", choose)
    return asked


def test_save_as_offers_paintnet_and_favourites_txt_by_default(
    window, tmp_path, monkeypatch
):
    window._set_favourites(_favourites(FAV_RED))
    asked = _choose_save(monkeypatch, tmp_path / "mine.txt")

    assert window.save_favourites_as() is True

    ((_parent, title, start, filters, initial),) = asked
    assert title == "Save Favourites As"
    assert Path(start).name == "favourites.txt"
    assert initial == "Paint.NET palettes (*.txt)"
    assert initial in filters.split(";;")
    assert (tmp_path / "mine.txt").exists()


# Control: reverted by not consulting the loss question (writing whatever it
# answers); the cancelled lossy save replaces the target and this goes red.
def test_a_cancelled_lossy_save_writes_nothing_and_keeps_the_target(
    window, tmp_path, monkeypatch, favourite_prompts
):
    target = tmp_path / "f.gpl"
    target.write_bytes(b"previous contents")
    window._set_favourites(FavouriteColours(_LOSSY_FAVOURITES))
    _choose_save(monkeypatch, target)

    assert window.save_favourites_as() is False

    ((name, format_name, losses),) = favourite_prompts.losses.asked
    assert (name, format_name) == ("f.gpl", "a GIMP palette")
    assert losses == palette_io.save_losses(window._favourites_palette(), "gpl")
    assert target.read_bytes() == b"previous contents"
    assert [p.name for p in tmp_path.iterdir()] == ["f.gpl"]

    favourite_prompts.losses.answer = True
    assert window.save_favourites_as() is True
    assert target.read_bytes().startswith(b"GIMP Palette\n")


def test_an_extension_added_after_the_dialog_asks_before_replacing_that_file(
    window, tmp_path, monkeypatch, favourite_prompts
):
    """The dialog only ever confirmed `mine`; `mine.txt` is a file it never
    saw, so replacing it is asked about here, by its resolved name."""
    resolved = tmp_path / "mine.txt"
    resolved.write_bytes(b"previous contents")
    window._set_favourites(_favourites(FAV_RED))
    _choose_save(monkeypatch, tmp_path / "mine", palette_io.save_filter_entry("paintnet"))

    assert window.save_favourites_as() is False
    assert favourite_prompts.overwrite.asked == [(resolved,)]
    assert resolved.read_bytes() == b"previous contents"
    assert not (tmp_path / "mine").exists()

    favourite_prompts.overwrite.answer = True
    assert window.save_favourites_as() is True
    assert resolved.read_bytes().endswith(b"FFFF0000\n")


def test_a_name_the_dialog_already_confirmed_is_not_asked_about_again(
    window, tmp_path, monkeypatch, favourite_prompts
):
    target = tmp_path / "mine.txt"
    target.write_bytes(b"previous contents")
    window._set_favourites(_favourites(FAV_RED))
    _choose_save(monkeypatch, target)

    assert window.save_favourites_as() is True
    assert favourite_prompts.overwrite.asked == []


def _stock(key):
    from daubed.core.stock_favourites import stock_set

    return stock_set(key)


def test_a_stock_set_loads_into_an_empty_strip_without_asking(window, favourite_prompts):
    window._set_favourites(FavouriteColours())

    assert window.load_stock_favourites("db32") is True

    assert window.favourites == _stock("db32").favourites()
    assert window.colour_dock.favourites == window.favourites
    assert favourite_prompts.replace.asked == []
    assert window.status_message == "Loaded 32 colours from DawnBringer 32."


@pytest.mark.parametrize("answer", [False, True])
def test_a_stock_set_over_different_favourites_asks_without_the_import_hint(
    window, favourite_prompts, answer
):
    window._set_favourites(_favourites(FAV_RED, FAV_BLUE))
    window.colour_dock.favourites_strip.set_selected_slot(1)
    favourite_prompts.replace.answer = answer

    assert window.load_stock_favourites("classic32") is answer

    assert favourite_prompts.replace.asked == [("Classic 32", 2, 32)]
    assert favourite_prompts.replace.keywords == [{"import_hint": False}]
    if answer:
        assert window.favourites == _stock("classic32").favourites()
        assert window.colour_dock.favourites_strip.selected_slot == -1
    else:
        assert window.favourites.colours == (FAV_RED, FAV_BLUE)


def test_a_stock_set_matching_the_strip_changes_nothing_and_says_so(
    window, favourite_prompts
):
    window._set_favourites(_stock("classic32").favourites())

    assert window.load_stock_favourites("classic32") is True

    assert favourite_prompts.replace.asked == []
    assert window.status_message == "The favourites already match Classic 32."


def test_a_48_colour_stock_set_loads_whole_in_order_and_persists(
    qapp, tmp_path, favourite_prompts
):
    stock = _stock("saltmarsh_tideland")
    favourite_prompts.replace.answer = True
    path = tmp_path / "daubED.ini"
    first = _stored_favourites_window(path)
    try:
        assert first.load_stock_favourites(stock.key) is True
        assert first.favourites.colours == stock.colours
        assert len(first.favourites) == 48
        assert first.status_message == "Loaded 48 colours from Saltmarsh & Tideland."
    finally:
        _close_after_flush(first)
    again = _stored_favourites_window(path)
    try:
        assert again.favourites.colours == stock.colours
    finally:
        _close_after_flush(again)


def test_the_starter_stock_set_restores_the_first_run_colours(window, favourite_prompts):
    window._set_favourites(FavouriteColours.starter().add(FAV_NEAR_RED))
    favourite_prompts.replace.answer = True

    assert window.load_stock_favourites("starter") is True

    assert window.favourites == FavouriteColours.starter()


def test_picking_a_stock_menu_item_loads_that_set(window, favourite_prompts):
    window._set_favourites(FavouriteColours())
    items = window.colour_dock.stock_favourites_menu.actions()

    next(a for a in items if a.text() == "Woodland Floor").trigger()

    assert window.favourites == _stock("woodland_floor").favourites()


def test_an_unknown_stock_key_loads_nothing(window, favourite_prompts):
    window._set_favourites(_favourites(FAV_RED))

    assert window.load_stock_favourites("nope") is False

    assert window.favourites.colours == (FAV_RED,)
    assert window.status_message == "There is no stock set 'nope'."


def test_a_stock_set_loaded_with_ask_false_replaces_without_asking(
    window, favourite_prompts
):
    window._set_favourites(_favourites(FAV_RED))

    assert window.load_stock_favourites("db32", ask=False) is True

    assert favourite_prompts.replace.asked == []
    assert window.favourites == _stock("db32").favourites()


def test_the_more_menu_is_load_save_import_then_clear_and_ships_unbound(window):
    menu = window.colour_dock.favourites_menu
    shown = [
        "-" if action.isSeparator() else re.sub(r"&(.)", r"\1", action.text())
        for action in menu.actions()
    ]
    assert shown == [
        "Load Favourites...",
        "Load Stock Set",
        "Save Favourites As...",
        "Import Colours...",
        "-",
        "Clear Favourites",
    ]
    ids = ["favourites-load", "favourites-save", "favourites-import", "favourites-clear"]
    # The stock submenu is the dock's own, not a registry action.
    stock_entry = window.colour_dock.stock_favourites_menu.menuAction()
    assert [
        a for a in menu.actions() if not a.isSeparator() and a is not stock_entry
    ] == [window._actions[i] for i in ids]
    for command_id in ids:
        assert command_registry.by_id()[command_id].default == ""
        assert window._actions[command_id].shortcut().isEmpty()
        assert window._actions[command_id] in window.actions()
    assert [b.text() for b in window.colour_dock.favourite_buttons] == [
        "Add",
        "Set",
        "Remove",
        "More...",
    ]


@pytest.mark.parametrize(
    ("state", "enabled"),
    [
        ("starter", {"load": True, "save": True, "import": True, "clear": True}),
        ("empty", {"load": True, "save": False, "import": True, "clear": False}),
        ("full", {"load": True, "save": True, "import": False, "clear": True}),
    ],
)
def test_the_menu_actions_follow_the_availability_table_with_nothing_open(
    window, state, enabled
):
    from daubed.core.favourites import FULL_REASON, NOTHING_TO_SAVE_REASON
    from daubed.ui.colour_dock import EMPTY_REASON

    if state == "empty":
        window._set_favourites(FavouriteColours())
    elif state == "full":
        window._set_favourites(_distinct_favourites(CAPACITY))
    assert window.document is None
    reasons = {"save": NOTHING_TO_SAVE_REASON, "import": FULL_REASON, "clear": EMPTY_REASON}
    for name, expected in enabled.items():
        action = window._actions[f"favourites-{name}"]
        assert action.isEnabled() is expected, name
        if not expected:
            assert action.statusTip() == action.toolTip() == reasons[name]
    assert window.colour_dock.more_favourites_button.isEnabled() is True


def test_opening_and_closing_documents_leaves_the_menu_actions_live(
    window, sample_png, square_sample_png
):
    """No document-wide enabling pass may grey them: none needs an image."""
    ids = ["favourites-load", "favourites-save", "favourites-import", "favourites-clear"]
    for path in (sample_png, square_sample_png):
        window.load_path(path)
        assert all(window._actions[i].isEnabled() for i in ids), path.name
    window.close_file()
    window.close_file()
    assert window.document is None
    assert all(window._actions[i].isEnabled() for i in ids)


def test_a_key_assigned_to_a_menu_command_works_with_the_menu_shut(
    qapp, favourite_prompts
):
    from PyQt5.QtWidgets import QApplication

    favourite_prompts.clear.answer = True
    window = MainWindow()
    try:
        window.set_keybind("favourites-clear", 0, "Ctrl+Shift+F12")
        window.show()
        QApplication.setActiveWindow(window)
        QTest.qWaitForWindowExposed(window)
        # Hidden, not just shut: a visible dock's More menu keeps the key live
        # by itself, so only the window-level install is left to carry it.
        window.colour_dock.hide()
        window.canvas.setFocus(Qt.OtherFocusReason)
        assert not window.colour_dock.isVisible()
        assert not window.colour_dock.favourites_menu.isVisible()

        QTest.keyClick(window.canvas, Qt.Key_F12, Qt.ControlModifier | Qt.ShiftModifier)

        assert favourite_prompts.clear.asked == [(len(FavouriteColours.starter()),)]
        assert len(window.favourites) == 0
    finally:
        window.close()
        window.deleteLater()


def test_no_favourites_operation_touches_the_document(
    window, tmp_path, monkeypatch, favourite_prompts
):
    """Load, Import, Save and Clear, each through its real entry point: the
    palette object, the pixels, the history, the modified flag and both
    drawing selections are exactly as they were."""
    path = tmp_path / "twin.png"
    png_doc.save(_document_with_a_transparent_rgb_twin(), path)
    window.load_path(path)
    window.palette_panel.strip.set_selected(2)
    window.palette_panel.strip.set_secondary(3)
    document = window.document
    palette = document.palette
    pixels = document.layers[0].pixels.tobytes()
    depth = len(document.history.undo_items())
    selected = (window.palette_panel.selected_index, window.palette_panel.secondary_index)
    favourite_prompts.replace.answer = True
    favourite_prompts.losses.answer = True
    favourite_prompts.clear.answer = True

    _choose_file(monkeypatch, _gpl(tmp_path / "a.gpl", (10, 20, 30), (255, 0, 0)))
    assert window.load_favourites() is True
    _choose_file(monkeypatch, _gpl(tmp_path / "b.gpl", (1, 1, 1)))
    window.import_favourites()
    _choose_save(monkeypatch, tmp_path / "out.gpl")
    assert window.save_favourites_as() is True
    window._actions["favourites-clear"].trigger()

    assert len(window.favourites) == 0
    assert window.document is document
    assert document.palette is palette
    assert document.layers[0].pixels.tobytes() == pixels
    assert len(document.history.undo_items()) == depth
    assert document.history.is_clean is True
    assert (window.palette_panel.selected_index, window.palette_panel.secondary_index) == (
        selected
    )


def test_the_row_preference_persists_and_reaches_the_live_strip(qapp, tmp_path):
    path = tmp_path / "daubED.ini"
    window = _stored_favourites_window(path)
    try:
        assert window.favourite_rows == 2
        assert window.colour_dock.favourites_scroll.preferred_rows == 2
        window.set_favourite_rows(99)
        assert window.favourite_rows == 8
        assert window.colour_dock.favourites_scroll.preferred_rows == 8
    finally:
        _close_after_flush(window)
    again = _stored_favourites_window(path)
    try:
        assert again.favourite_rows == 8
        assert again.colour_dock.favourites_scroll.preferred_rows == 8
    finally:
        _close_after_flush(again)


def test_the_column_preference_persists_and_reaches_the_live_strip(qapp, tmp_path):
    path = tmp_path / "daubED.ini"
    window = _stored_favourites_window(path)
    try:
        assert window.favourite_columns == 16
        assert window.colour_dock.favourites_strip.columns == 16
        window.set_favourite_columns(99)
        assert window.favourite_columns == 32
        window.set_favourite_columns(0)
        assert window.colour_dock.favourites_strip.columns == 0
    finally:
        _close_after_flush(window)
    again = _stored_favourites_window(path)
    try:
        assert again.favourite_columns == 0
        assert again.colour_dock.favourites_strip.columns == 0
    finally:
        _close_after_flush(again)


def test_a_dragged_row_count_is_the_preference_and_persists(qapp, tmp_path):
    """The handle's drag is reported by the dock as a whole row count; the
    window treats it exactly as the Preferences box, stored and reopened."""
    path = tmp_path / "daubED.ini"
    window = _stored_favourites_window(path)
    try:
        window.colour_dock.favourite_rows_dragged.emit(5)
        assert window.favourite_rows == 5
        assert window._settings.favourite_rows == 5
        assert window.colour_dock.favourites_scroll.preferred_rows == 5
    finally:
        _close_after_flush(window)
    again = _stored_favourites_window(path)
    try:
        assert again.favourite_rows == 5
        assert again.colour_dock.favourites_scroll.preferred_rows == 5
    finally:
        _close_after_flush(again)


def test_stored_wheel_bindings_reach_the_canvas_before_any_dialog(qapp, tmp_path):
    """The startup push, not the dialog, is what makes a stored binding real:
    without it a rebound wheel only works after Preferences has been opened."""
    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import KEY_WHEEL_PLAIN, WindowSettings

    path = tmp_path / "daubED.ini"
    backend = QSettings(str(path), QSettings.IniFormat)
    backend.setValue(KEY_WHEEL_PLAIN, "zoom")
    backend.sync()
    window = MainWindow(
        settings=WindowSettings(QSettings(str(path), QSettings.IniFormat))
    )
    try:
        assert window.canvas.wheel_bindings == {
            "plain": "zoom",
            "ctrl": "zoom",
            "shift": "scroll-horizontal",
            "alt": "tool-size",
        }
    finally:
        window.close()
        window.deleteLater()


def test_a_wheel_binding_set_back_to_its_default_leaves_no_stored_key(
    persistent_window, tmp_path
):
    """Only overrides are stored, so a later build changing a default still
    reaches this user. Checked through a fresh `QSettings` on the same file,
    since the window's own object would answer from its cache."""
    from PyQt5.QtCore import QSettings

    from daubed.ui.settings import KEY_WHEEL_PLAIN

    path = str(tmp_path / "daubED.ini")
    persistent_window.set_wheel_binding("plain", "zoom")
    persistent_window._settings.backend.sync()
    assert QSettings(path, QSettings.IniFormat).value(KEY_WHEEL_PLAIN) == "zoom"
    assert persistent_window.canvas.wheel_bindings["plain"] == "zoom"

    persistent_window.set_wheel_binding("plain", "scroll-vertical")
    persistent_window._settings.backend.sync()

    assert not QSettings(path, QSettings.IniFormat).contains(KEY_WHEEL_PLAIN)
    assert persistent_window.canvas.wheel_bindings["plain"] == "scroll-vertical"
    assert persistent_window.wheel_bindings["plain"] == "scroll-vertical"


def test_setting_one_wheel_slot_leaves_the_others_alone(persistent_window):
    persistent_window.set_wheel_binding("shift", "zoom")

    assert persistent_window.canvas.wheel_bindings == {
        "plain": "scroll-vertical",
        "ctrl": "zoom",
        "shift": "zoom",
        "alt": "tool-size",
    }
    assert persistent_window.wheel_bindings == persistent_window.canvas.wheel_bindings


def test_a_wheel_binding_without_a_store_still_reaches_the_canvas(window):
    window.set_wheel_binding("plain", "zoom")
    window.set_wheel_binding("ctrl", "scroll-vertical")

    assert window.canvas.wheel_bindings == {
        "plain": "zoom",
        "ctrl": "scroll-vertical",
        "shift": "scroll-horizontal",
        "alt": "tool-size",
    }
    assert window.wheel_bindings == {
        "plain": "scroll-vertical",
        "ctrl": "zoom",
        "shift": "scroll-horizontal",
        "alt": "tool-size",
    }


def test_an_unknown_wheel_slot_or_action_is_refused(window):
    with pytest.raises(ValueError):
        window.set_wheel_binding("meta", "zoom")
    with pytest.raises(ValueError):
        window.set_wheel_binding("plain", "pan")

    assert window.canvas.wheel_bindings["plain"] == "scroll-vertical"


# ----------------------------------------------------------------------
# Undo and redo of a pixel diff recomposite only its bounds
# ----------------------------------------------------------------------

UNDO_SIZE = Size(40, 30)
#: Inside the edited rect below, so the top layer occludes part of the edit.
UNDO_TOP_PATCH = (slice(10, 14), slice(12, 20))
UNDO_RECT = Rect(8, 6, 14, 10)
UNDO_RGBA_VALUE = (250, 10, 120, 255)
#: Opaque whichever of 0 or 5 is the transparent index.
UNDO_INDEX_VALUE = 3


def _undo_rgba_document(layers: int = 1) -> Document:
    """Random truecolour layers. With three, the middle one multiplies and
    the top one sits at partial opacity, so an edit on the middle layer
    reaches the screen through both."""
    rng = np.random.default_rng(31)
    stack = [
        Layer(
            pixels=rng.integers(
                0, 256, size=(UNDO_SIZE.h, UNDO_SIZE.w, 4), dtype=np.uint8
            ),
            name=f"L{i}",
        )
        for i in range(layers)
    ]
    if layers == 3:
        stack[1].blend_mode = BlendMode.MULTIPLY
        stack[2].opacity = 0.5
    return Document(size=UNDO_SIZE, kind=PixelKind.RGBA8, layers=stack)


def _undo_indexed_document(transparent: int) -> Document:
    """Three indexed layers, the top one transparent except for a patch, with
    the transparent index parametrised: every other indexed fixture puts it
    at 0, where a zero-filled buffer is accidentally right."""
    rng = np.random.default_rng(37)
    entries = rng.integers(0, 256, size=(8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[transparent, 3] = 0
    palette = Palette(entries=entries, trns_length=8)
    shape = (UNDO_SIZE.h, UNDO_SIZE.w)
    top = np.full(shape, transparent, dtype=np.uint8)
    top[UNDO_TOP_PATCH] = (transparent + 1) % 8
    stack = [
        Layer(pixels=rng.integers(0, 8, size=shape, dtype=np.uint8), name="Bottom"),
        Layer(pixels=rng.integers(0, 8, size=shape, dtype=np.uint8), name="Middle"),
        Layer(pixels=top, name="Top"),
    ]
    return Document(
        size=UNDO_SIZE, kind=PixelKind.INDEX8, layers=stack, palette=palette
    )


def _open_for_undo(window, document: Document):
    window._adopt_document(document, None)
    compositor = window.canvas.compositor
    compositor.composite()
    return compositor


def _diff_edit(window, index: int, rect: Rect, value) -> PixelDiffItem:
    """Fill `rect` of layer `index` the way a tool commits a pixel diff:
    write, touch, acknowledge, record, then let the paint composite it."""
    document = window.document
    layer = document.layers[index]
    region = layer.pixels[rect.slices()]
    stored = region.reshape((rect.area,) + region.shape[2:]).copy()
    region[...] = value
    layer.touch()
    window.canvas.invalidate(rect, layer)
    commands.record_pixel_diff(
        document, rect, None, stored, index, description="Test Diff"
    )
    window.canvas.compositor.composite()
    item = document.history.undo_items()[-1]
    assert isinstance(item, PixelDiffItem)
    return item


def _record_composited_rects(monkeypatch, compositor) -> list:
    rects = []
    real = compositor._composite_rect

    def recording(rect):
        rects.append(rect)
        real(rect)

    monkeypatch.setattr(compositor, "_composite_rect", recording)
    return rects


def _assert_canvas_matches_a_fresh_composite(window) -> None:
    compositor = window.canvas.compositor
    compositor.composite()
    fresh = DocumentCompositor(window.document)
    fresh.composite()
    np.testing.assert_array_equal(compositor._buffer.array, fresh._buffer.array)


def _pencil_stroke(window, points) -> None:
    """Drive the canvas the way a mouse does: press, moves, release."""
    canvas = window.canvas
    context = canvas.tool_context()
    tool = canvas.tool
    canvas._stroking = True
    tool.on_press(context, *points[0])
    for point in points[1:]:
        tool.on_move(context, *point)
    canvas._stroking = False
    tool.on_release(context, *points[-1])
    canvas.stroke_finished.emit()


@pytest.mark.parametrize("kind", ["rgba", "index8"])
def test_undo_and_redo_of_a_pencil_stroke_recomposite_only_its_bounds(
    window, monkeypatch, kind
):
    """Each press recomposites the diff's own bounds, once, not the canvas.

    Three separate things each forced the whole canvas before: a rectless
    invalidate, no acknowledgement, and `PixelDiffItem.apply` bumping
    `Document.revision`, which no acknowledgement can predict. Reverting any
    one of them turns this red.

    The clone threshold is lowered so a small canvas takes the tile scratch
    a large one would, which is the tier that records a pixel diff.
    """
    from daubed.core.history import scratch

    monkeypatch.setattr(scratch, "CLONE_THRESHOLD_BYTES", 0)
    if kind == "rgba":
        document = _undo_rgba_document()
    else:
        document = _undo_indexed_document(0)
    compositor = _open_for_undo(window, document)
    window.select_tool("pencil")
    if kind == "index8":
        window.palette_panel.strip.set_selected(UNDO_INDEX_VALUE)
    _pencil_stroke(window, [(5, 4), (20, 15)])
    compositor.composite()
    item = document.history.undo_items()[-1]
    assert isinstance(item, PixelDiffItem)
    assert item.bounds.w > 2 and item.bounds.h > 2
    rects = _record_composited_rects(monkeypatch, compositor)

    window.undo()
    compositor.composite()
    assert rects == [item.bounds]

    rects.clear()
    window.redo()
    compositor.composite()
    assert rects == [item.bounds]


@pytest.mark.parametrize(
    "case", ["rgba-three-layers", "index8-transparent-0", "index8-transparent-5"]
)
def test_every_undo_and_redo_of_a_pixel_diff_matches_a_fresh_composite(
    window, case
):
    """The narrow rect has to be the *whole* change: a rect one pixel short
    leaves the edited ring stale on screen, and only a byte comparison with
    a compositor that has never seen the document can tell."""
    if case == "rgba-three-layers":
        document, value = _undo_rgba_document(layers=3), UNDO_RGBA_VALUE
    else:
        document = _undo_indexed_document(int(case[-1]))
        value = UNDO_INDEX_VALUE
    _open_for_undo(window, document)
    _diff_edit(window, 1, UNDO_RECT, value)
    _assert_canvas_matches_a_fresh_composite(window)

    for _ in range(2):
        window.undo()
        _assert_canvas_matches_a_fresh_composite(window)
        window.redo()
        _assert_canvas_matches_a_fresh_composite(window)


def test_rewinding_across_a_palette_edit_and_two_diffs_matches_a_fresh_composite(
    window,
):
    """A History-panel jump runs `undo`/`redo` in a loop: the palette item
    between the diffs claims no damage and so recomposites everything, and
    the diffs either side of it stay narrow without either one leaving the
    other's pixels stale."""
    document = _undo_indexed_document(5)
    _open_for_undo(window, document)
    base = len(document.history.undo_items())
    _diff_edit(window, 0, Rect(2, 2, 6, 5), UNDO_INDEX_VALUE)
    assert commands.set_palette(
        document, document.palette.with_entry(UNDO_INDEX_VALUE, (1, 2, 250, 255))
    )
    window._after_palette_change()
    _diff_edit(window, 1, Rect(20, 12, 9, 7), UNDO_INDEX_VALUE + 1)
    _assert_canvas_matches_a_fresh_composite(window)

    for target in (2, 0, 3, 1, 3, 0):
        window.rewind_to(base + target)
        assert len(document.history.undo_items()) == base + target
        _assert_canvas_matches_a_fresh_composite(window)


def test_a_reorder_before_a_diff_undo_recomposites_the_whole_canvas(
    window, monkeypatch
):
    """The acknowledgement predicts one layer's revision in an unchanged
    order. Swapped behind its back, with no revision bump and no invalidate
    of its own, the order no longer matches and the fingerprint falls back to
    the full canvas."""
    document = _undo_rgba_document(layers=3)
    compositor = _open_for_undo(window, document)
    _diff_edit(window, 1, UNDO_RECT, UNDO_RGBA_VALUE)
    revision = document.revision
    layers = document.layers
    layers[0], layers[2] = layers[2], layers[0]
    assert document.revision == revision
    rects = _record_composited_rects(monkeypatch, compositor)

    window.undo()
    compositor.composite()

    assert rects == [document.rect]
    _assert_canvas_matches_a_fresh_composite(window)


def test_two_diff_undos_on_different_layers_with_no_composite_between(
    window, monkeypatch
):
    """The two narrow invalidates must union into one rect, with both layers
    acknowledged, and the result must still match a fresh composite. (The
    strip once composited inside every press; the patch below keeps this
    independent of whether it still does.)"""
    document = _undo_rgba_document(layers=3)
    compositor = _open_for_undo(window, document)
    first = _diff_edit(window, 0, Rect(2, 2, 6, 5), UNDO_RGBA_VALUE)
    second = _diff_edit(window, 2, Rect(20, 12, 9, 7), (5, 240, 40, 255))
    monkeypatch.setattr(window.document_strip._content, "_sync_cache", lambda: None)
    rects = _record_composited_rects(monkeypatch, compositor)

    window.undo()
    window.undo()
    assert rects == []
    union = first.bounds.union(second.bounds)
    assert compositor.dirty_rect == union

    compositor.composite()
    assert rects == [union]
    _assert_canvas_matches_a_fresh_composite(window)


def test_undo_never_composites_and_the_strip_render_after_a_paint_is_free(
    window, monkeypatch
):
    """**Named control.** A held Ctrl+Z only coalesces if `undo()` itself does
    no compositing: then every press queued behind a paint is applied before
    that paint composites the union. The document strip's thumbnail used to
    composite inside every press. Red with `deferred=True` dropped from
    `_refresh_title`'s strip refresh."""
    document = _undo_rgba_document(layers=3)
    compositor = _open_for_undo(window, document)
    edits = [
        _diff_edit(window, index % 3, Rect(2 + 3 * index, 2, 5, 4), UNDO_RGBA_VALUE)
        for index in range(4)
    ]
    window.document_strip.render_pending()
    composites = []
    real = compositor.composite
    monkeypatch.setattr(
        compositor, "composite", lambda: composites.append(1) or real()
    )
    rects = _record_composited_rects(monkeypatch, compositor)

    for _ in edits:
        window.undo()
    assert composites == []

    compositor.composite()  # the one paint the queued presses share
    union = edits[0].bounds
    for edit in edits[1:]:
        union = union.union(edit.bounds)
    assert rects == [union]
    window.document_strip.render_pending()
    assert rects == [union]
    _assert_canvas_matches_a_fresh_composite(window)


def _structural_document(kind: str) -> Document:
    if kind == "rgba":
        return _undo_rgba_document(layers=3)
    return _undo_indexed_document(5)


STRUCTURAL_KINDS = ["rgba", "index8-transparent-5"]


@pytest.mark.parametrize("kind", STRUCTURAL_KINDS)
@pytest.mark.parametrize("route", ["menu", "panel"])
def test_add_layer_recomposites_nothing_and_matches_a_fresh_composite(
    window, monkeypatch, kind, route
):
    """**Named control.** A blank layer changes the uid list and the document
    revision but not one pixel on screen, so the compositor is told so rather
    than finding out by recompositing the whole canvas (seconds at 5000x5000
    with a few layers). Red with `_invalidate_for` calling the rectless
    `canvas.invalidate()` in place of `inserted=`: the full rect is recorded."""
    document = _structural_document(kind)
    compositor = _open_for_undo(window, document)
    rects = _record_composited_rects(monkeypatch, compositor)
    count = len(document.layers)

    if route == "menu":
        window.add_layer()
    else:
        window.layers_panel.add_layer()
    compositor.composite()

    assert len(document.layers) == count + 1
    assert rects == []
    _assert_canvas_matches_a_fresh_composite(window)


@pytest.mark.parametrize("kind", STRUCTURAL_KINDS)
def test_undo_and_redo_of_add_and_delete_of_a_blank_layer_recomposite_nothing(
    window, monkeypatch, kind
):
    """Undo of Add Layer is a removal and redo an insertion, so the item's
    damage has to know which way it last went. INDEX8 with transparent index
    5, so a blank layer is not a zero fill."""
    document = _structural_document(kind)
    compositor = _open_for_undo(window, document)
    window.add_layer()
    compositor.composite()
    rects = _record_composited_rects(monkeypatch, compositor)

    for step in (window.undo, window.redo, window.delete_layer, window.undo,
                 window.redo, window.undo):
        step()
        compositor.composite()
        assert rects == []
        _assert_canvas_matches_a_fresh_composite(window)


@pytest.mark.parametrize("kind", STRUCTURAL_KINDS)
def test_a_visible_structural_change_is_never_vouched_for(window, monkeypatch, kind):
    """**Named control, pixel oracle.** Duplicate Layer, Delete Layer and
    Raise Layer of a layer with content all change the picture (the middle
    layer multiplies, the top one is partial), so each must recomposite and
    match a fresh composite. Red with `Layer.is_invisible` answering True:
    the RGBA oracle sees stale pixels. (An indexed duplicate over its own
    original shows no change at all, so there only the rect check is red.)"""
    document = _structural_document(kind)
    compositor = _open_for_undo(window, document)
    rects = _record_composited_rects(monkeypatch, compositor)

    for step in (window.duplicate_layer, window.undo, window.redo,
                 window.delete_layer, window.undo, window.lower_layer):
        document.active_index = 1
        rects.clear()
        step()
        compositor.composite()
        _assert_canvas_matches_a_fresh_composite(window)
        assert rects == [document.rect]


def test_a_stroke_on_a_layer_added_since_the_last_paint_stays_narrow(
    window, monkeypatch
):
    """Add Layer and the first dab on it, with no paint between: the list
    change is replayed before the stroke's revision is substituted in."""
    document = _undo_rgba_document(layers=3)
    compositor = _open_for_undo(window, document)
    rects = _record_composited_rects(monkeypatch, compositor)

    window.add_layer()
    edit = _diff_edit(window, document.active_index, UNDO_RECT, UNDO_RGBA_VALUE)

    assert rects == [edit.bounds]
    _assert_canvas_matches_a_fresh_composite(window)


# ----------------------------------------------------------------------
# Palette Preview: the window's side of the light and cycle views
# ----------------------------------------------------------------------


def _preview_palette() -> Palette:
    """256 colours, transparent at 5 rather than 0."""
    entries = np.random.default_rng(55).integers(0, 256, (256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[5, 3] = 0
    return Palette(entries=entries, trns_length=256)


def _preview_png(tmp_path, name: str, *, truecolour: bool = False):
    """An indexed 256-colour PNG (every one sharing a palette, so their
    light tables are equal), or a truecolour one."""
    path = tmp_path / name
    if truecolour:
        pixels = np.full((6, 8, 4), 200, dtype=np.uint8)
        document = Document(
            size=Size(8, 6), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)]
        )
    else:
        pixels = np.arange(48, dtype=np.uint8).reshape(6, 8)
        document = Document(
            size=Size(8, 6),
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels)],
            palette=_preview_palette(),
        )
    png_doc.save(document, path)
    return path


def _lit(window) -> np.ndarray:
    from daubed.core.palette_view import computed_light_table

    return computed_light_table(window.document.palette, (0, 0, 0))[
        window.palette_preview_dock.row_slider.value()
    ]


def test_the_preview_dock_starts_hidden_and_tabbed_with_history(window):
    dock = window.palette_preview_dock
    assert dock.isHidden()
    assert dock in window.tabifiedDockWidgets(window.history_panel)
    assert not window._actions["view-light-preview"].isChecked()
    assert not window._actions["view-palette-cycle"].isChecked()


def test_the_view_menu_items_are_the_docks_own_toggles(window):
    dock = window.palette_preview_dock
    assert window._actions["view-light-preview"] is dock.light_action
    assert window._actions["view-palette-cycle"] is dock.cycle_action


def test_checking_light_preview_shows_the_dock_and_lights_the_canvas(window, tmp_path):
    window.load_path(_preview_png(tmp_path, "a.png"))
    window._actions["view-light-preview"].trigger()
    assert not window.palette_preview_dock.isHidden()
    window.palette_preview_dock.set_light_row(20)
    np.testing.assert_array_equal(window.canvas.display_remap, _lit(window))
    assert len(window.document.history.undo_items()) == 0, "a view records nothing"


def test_unchecking_the_docks_toggle_clears_the_canvas(window, qapp, tmp_path):
    """Shown, since Qt keeps a dock's toggle in step with it only through
    show and hide events, which a never-shown window does not deliver."""
    window.show()
    try:
        window.load_path(_preview_png(tmp_path, "a.png"))
        window._actions["view-light-preview"].trigger()
        window._actions["view-palette-cycle"].trigger()
        qapp.processEvents()
        toggle = window.palette_preview_dock.toggleViewAction()
        assert toggle.isChecked()
        assert window.canvas.display_remap is not None
        toggle.trigger()
        qapp.processEvents()
        assert window.palette_preview_dock.isHidden()
        assert window.canvas.display_remap is None
        assert not window._actions["view-light-preview"].isChecked()
        assert not window._actions["view-palette-cycle"].isChecked()
    finally:
        window.hide()


def test_tabbing_away_from_the_dock_keeps_the_views_on(window, qapp, tmp_path):
    """Behind History is not hidden: the toggle action stays checked, so the
    views stay on and the cycle keeps running."""
    window.show()
    try:
        window.load_path(_preview_png(tmp_path, "a.png"))
        dock = window.palette_preview_dock
        window._actions["view-light-preview"].trigger()
        dock.cycle_action.setChecked(True)
        dock.set_playing(True)
        qapp.processEvents()
        assert dock.geometry().left() >= 0
        window.history_panel.raise_()
        qapp.processEvents()
        # Qt 5 parks a tabbed-away dock off screen rather than hiding it.
        assert dock.geometry().right() < 0, "really tabbed away"
        assert dock.toggleViewAction().isChecked()
        assert dock.light_action.isChecked()
        assert window.canvas.display_remap is not None
        assert dock.cycle_running
    finally:
        window.palette_preview_dock.set_playing(False)
        window.hide()


def test_switching_documents_puts_the_views_back_on_each(window, tmp_path):
    """The canvas drops its table with every document swap, and two images
    sharing a palette have equal tables, so the dock has nothing new to emit:
    the window itself re-applies the dock's table on the incoming image."""
    window.load_path(_preview_png(tmp_path, "a.png"))
    window.load_path(_preview_png(tmp_path, "b.png"))
    window._actions["view-light-preview"].trigger()
    window.palette_preview_dock.set_light_row(12)
    lit = _lit(window)
    for index in (0, 1, 0):
        window.activate_document(index)
        assert window.canvas.display_remap is not None, f"document {index}"
        np.testing.assert_array_equal(window.canvas.display_remap, lit)


def test_a_truecolour_document_greys_both_views_and_draws_plainly(window, tmp_path):
    window.load_path(_preview_png(tmp_path, "a.png"))
    window.load_path(_preview_png(tmp_path, "rgb.png", truecolour=True))
    window.activate_document(0)
    window._actions["view-light-preview"].trigger()
    window._actions["view-palette-cycle"].trigger()
    assert window.canvas.display_remap is not None

    window.activate_document(1)
    assert window.canvas.display_remap is None
    assert not window._actions["view-light-preview"].isEnabled()
    assert not window._actions["view-palette-cycle"].isEnabled()
    assert not window.palette_preview_dock.cycle_running

    window.activate_document(0)
    assert window._actions["view-light-preview"].isEnabled()
    assert window.canvas.display_remap is not None, "on again coming back"


def _shift_click_swatch(strip, index: int) -> None:
    from PyQt5.QtCore import QPoint

    from daubed.ui.palette_panel import COLUMNS

    position = int(strip._place[index])
    size = strip.swatch_size()
    row, column = divmod(position, COLUMNS)
    point = QPoint(column * size + size // 2, row * size + size // 2)
    QTest.mouseClick(strip, Qt.LeftButton, Qt.ShiftModifier, point)


def test_a_shift_clicked_run_cycles_only_its_own_colours_on_the_canvas(
    window, qapp, tmp_path
):
    """Palette panel to dock to canvas: a Shift-click run in index order seeds
    the range, and a step either way recolours only pixels in the run.
    Revert: hand the dock `marked_indices=lambda: ()`."""
    from daubed.core.palette_view import cycle_remap
    from tests.test_canvas_widget import render_to_image

    window.load_path(_preview_png(tmp_path, "a.png"))
    palette = window.document.palette
    strip = window.palette_panel.strip
    strip.set_selected(10)
    _shift_click_swatch(strip, 17)
    assert strip.marked_indices == tuple(range(10, 18))
    dock = window.palette_preview_dock
    dock.marked_button.click()
    assert dock.cycle_range == (10, 17)
    dock.cycle_action.setChecked(True)
    window.show()
    QTest.qWaitForWindowExposed(window)
    canvas = window.canvas
    canvas.set_zoom_index(ZOOM_STEPS.index(16.0))
    canvas.center_on_image()
    qapp.processEvents()

    def shown(index: int):
        y, x = divmod(index, 8)
        frame = render_to_image(canvas)
        colour = frame.pixelColor(canvas.mapFromScene(QPointF(x + 0.5, y + 0.5)))
        return colour.getRgb()[:3]

    def colour(index: int):
        return tuple(int(v) for v in palette.entries[index, :3])

    for delta, phase in ((+1, 1), (-1, 0), (-1, 7)):
        (dock.forward_button if delta > 0 else dock.back_button).click()
        qapp.processEvents()
        remap = cycle_remap(10, 17, phase)
        np.testing.assert_array_equal(canvas.display_remap, remap)
        assert shown(12) == colour(int(remap[12])), phase
        assert shown(30) == colour(30), phase
        assert shown(3) == colour(3), phase
    assert shown(12) != colour(12), "the last step left the run recoloured"
    assert len(window.document.history.undo_items()) == 0


def test_a_shift_clicked_run_under_a_non_index_sort_is_refused_with_its_reason(
    window, tmp_path
):
    """A run contiguous on screen is not contiguous in index once the grid is
    sorted by hue, so the dock refuses it and says why. Revert: build the
    Shift-click run from raw indices instead of display positions."""
    from daubed.ui.palette_preview_dock import NOT_CONTIGUOUS

    window.load_path(_preview_png(tmp_path, "a.png"))
    strip = window.palette_panel.strip
    strip.set_sort_mode("hue")
    anchor = int(strip._order[40])
    strip.set_selected(anchor)
    _shift_click_swatch(strip, int(strip._order[45]))
    marked = sorted(strip.marked_indices)
    assert len(marked) == 6
    assert marked != list(range(marked[0], marked[0] + 6)), "the sort left it a run"
    dock = window.palette_preview_dock
    before = dock.cycle_range

    dock.marked_button.click()

    assert dock.cycle_range == before
    assert window.status_message == NOT_CONTIGUOUS


def test_a_stroke_painted_during_a_cycle_writes_the_real_palette_index(
    window, qapp, tmp_path
):
    """The cycle is a view: a pencil stroke with index 12 selected writes 12,
    not the index the cycle shows in its place, and leaves the cycle running.
    Revert: build the tool context's `palette_index` through the display remap."""
    from daubed.core.palette_view import cycle_remap

    window.load_path(_preview_png(tmp_path, "a.png"))
    dock = window.palette_preview_dock
    dock.set_cycle_range(10, 17)
    dock.cycle_action.setChecked(True)
    dock.step(+3)
    remap = cycle_remap(10, 17, 3)
    np.testing.assert_array_equal(window.canvas.display_remap, remap)
    assert remap[12] != 12
    window.select_tool("pencil")
    window.palette_panel.strip.set_selected(12)
    before = window.document.layers[0].pixels.copy()

    _drag_on_canvas(window, qapp, Qt.LeftButton, (1.5, 4.5), (3.5, 4.5))

    after = window.document.layers[0].pixels
    changed = after != before
    assert changed.sum() >= 3
    assert set(after[changed].tolist()) == {12}
    assert len(window.document.history.undo_items()) == 1
    np.testing.assert_array_equal(window.canvas.display_remap, remap)


@pytest.mark.parametrize("dock_names", [
    ("palette_preview_dock",), ("sprite_check_dock",),
    ("palette_preview_dock", "sprite_check_dock"),
])
def test_the_window_still_fits_with_the_preview_dock_shown(qapp, dock_names):
    """Tabbed with History, so showing it adds no height to the column. Sprite
    Check shares that tab group, alone or beside Palette Preview."""
    apply_theme(qapp)
    window = MainWindow()
    try:
        for name in dock_names:
            getattr(window, name).show()
            getattr(window, name).raise_()
        window.set_document_thumbnail_size(MAX_THUMBNAIL_BOX)
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("with_preview", [False, True], ids=["wheel", "wheel-and-preview"])
@pytest.mark.parametrize("dock_name", ["colour_wheel_dock", "reference_dock"])
def test_the_window_still_fits_with_the_colour_wheel_dock_shown(qapp, with_preview, dock_name):
    """Tabbed with Layers, so showing it adds a tab bar but no dock height;
    with Palette Preview shown too, the right column carries two tab bars.
    The Reference panel shares that tab group, with a taller body."""
    apply_theme(qapp)
    window = MainWindow()
    try:
        dock = getattr(window, dock_name)
        dock.show()
        dock.raise_()
        if with_preview:
            window.palette_preview_dock.show()
        window.set_document_thumbnail_size(MAX_THUMBNAIL_BOX)
        _assert_fits(window)
    finally:
        window.close()
        window.deleteLater()


def test_the_preview_settings_are_remembered_and_the_views_start_off(
    qapp, settings, prompt, tmp_path
):
    first = MainWindow(settings=settings)
    try:
        first.load_path(_preview_png(tmp_path, "a.png"))
        dock = first.palette_preview_dock
        dock.light_action.setChecked(True)
        dock.set_fade((0, 120, 0))
        dock.set_light_row(7)
        dock.set_speed(15)
        dock.set_cycle_range(32, 47)
    finally:
        first.close()
        first.deleteLater()

    second = MainWindow(settings=settings)
    try:
        dock = second.palette_preview_dock
        assert dock.fade == (0, 120, 0)
        assert dock.row_slider.value() == 7
        assert dock.speed_spin.value() == 15
        assert dock.cycle_range == (32, 47)
        assert not dock.light_action.isChecked()
        assert not dock.cycle_action.isChecked()
    finally:
        second.close()
        second.deleteLater()


def test_the_canvas_scroll_bars_keep_the_arrow_under_a_pan_and_a_crosshair(window, sample_png):
    """The closed hand of a middle-button pan and the plain crosshair a tool
    shows with its badge off are the canvas's own, never its scroll bars'."""
    hover = _hover_the_canvas_middle(window, sample_png)
    window.select_tool("pencil")
    hover()
    canvas = window.canvas
    bars = (canvas.horizontalScrollBar(), canvas.verticalScrollBar())
    pos = canvas.viewport().rect().center()

    canvas.mousePressEvent(
        QMouseEvent(QEvent.MouseButtonPress, pos, Qt.MiddleButton, Qt.MiddleButton, Qt.NoModifier)
    )
    try:
        assert canvas.viewport().cursor().shape() == Qt.ClosedHandCursor
        assert [bar.cursor().shape() for bar in bars] == [Qt.ArrowCursor] * 2
    finally:
        canvas.mouseReleaseEvent(
            QMouseEvent(
                QEvent.MouseButtonRelease, pos, Qt.MiddleButton, Qt.NoButton, Qt.NoModifier
            )
        )
    hover()
    assert canvas.viewport().cursor().shape() == Qt.BitmapCursor

    canvas.set_tool_icon_cursor(False)
    assert canvas.viewport().cursor().shape() == Qt.CrossCursor
    assert [bar.cursor().shape() for bar in bars] == [Qt.ArrowCursor] * 2


def test_the_webp_dialog_refits_its_message_each_time_the_animation_box_toggles(
    window, tmp_path, monkeypatch
):
    """The two wordings differ in length, so a dialog sized for the shorter
    one must grow when the box switches to the longer, or the label's last
    line is cut off below its own bottom edge. Checked from both starting
    states, since each opens sized for its own wording, and again once Lossy
    adds the quality row below."""
    fits = []

    def _exec(self):
        def record():
            QApplication.processEvents()
            label = self.message_label
            fits.append(
                (
                    self.animate_check.isChecked(),
                    label.heightForWidth(label.width()),
                    label.height(),
                )
            )

        self.show()
        record()
        self.animate_check.toggle()
        record()
        self.animate_check.toggle()
        record()
        # Showing the quality row squeezed the message the same way.
        self.lossy_check.setChecked(True)
        record()
        self.hide()
        return QDialog.Rejected

    monkeypatch.setattr(WebpSaveDialog, "exec_", _exec)
    from daubed.core.layer import FrameInfo

    def three_layers():
        window.new_file()
        size = window.document.size
        for index in (1, 2):
            window.document.add_layer(
                Layer(pixels=np.zeros((size.h, size.w, 4), np.uint8)), index=index
            )

    # Frame delays tick the box by default, and the animated wording is the
    # shorter one here, so the dialog opens too short for the still wording.
    three_layers()
    for layer, delay in zip(window.document.layers, (100, 100, 200)):
        layer.frame = FrameInfo(delay)
    assert window._write_to(tmp_path / "delays.webp") is False
    three_layers()
    assert window._write_to(tmp_path / "stack.webp") is False

    assert [ticked for ticked, _, _ in fits] == [True, False, True, True, False, True, False, False]
    assert fits[0][1] < fits[1][1], "the delayed stack must open on its shorter wording"
    for opened, toggled in ((fits[0], fits[1]), (fits[4], fits[5])):
        assert opened[1] != toggled[1], "the two wordings need different heights"
    for ticked, needed, height in fits:
        assert needed <= height, fits


def test_the_webp_dialog_keeps_a_height_the_user_dragged_it_to_across_a_toggle(qapp):
    """A refit only grows the dialog, so the extra height survives ticking
    Lossy. Revert: fit exactly on every toggle, and it snaps back to its
    contents."""
    from tests.qt_teardown import dispose

    dialog = WebpSaveDialog(lambda animate: "A short message.", 90)
    try:
        dialog.show()
        QApplication.processEvents()
        opened = dialog.height()
        # It opens exactly fitted, with no slack it could never shed.
        assert opened == dialog.layout().totalHeightForWidth(dialog.width())
        dialog.resize(dialog.width(), opened + 100)
        QApplication.processEvents()
        assert dialog.height() == opened + 100

        dialog.lossy_check.setChecked(True)
        QApplication.processEvents()

        # The contents still need less, so the kept height is the user's slack.
        assert dialog.layout().totalHeightForWidth(dialog.width()) < opened + 100
        assert dialog.height() >= opened + 100
    finally:
        dispose(qapp, dialog)


def test_the_preview_dock_fits_its_rows_inside_its_viewport_at_the_default_window(
    qapp, tmp_path
):
    """The dock scrolls only vertically, so contents wider than its viewport
    lose their right-hand edge with nothing to say so: measured at 1100x800,
    a 220px viewport over 323px of contents cut the Load button, the Row
    slider and the warning about a mismatched PLAYPAL short by about 100px.
    Checked with that warning shown, since it is the longest thing the dock
    can say."""
    from PyQt5.QtWidgets import QScrollArea

    from tests.qt_teardown import dispose
    from tests.test_palette_preview_dock import _wad, make_palette

    apply_theme(qapp)
    window = MainWindow()
    try:
        window.resize(*DEFAULT_WINDOW_SIZE)
        window.show()
        assert window.load_path(_preview_png(tmp_path, "a.png"))
        dock = window.palette_preview_dock
        dock.light_action.setChecked(True)
        # Laid out before the warning appears, as when a user opens the dock
        # and then loads a table: as a form row, a warning shown only then
        # was given fewer lines than its wording wraps to.
        qapp.processEvents()
        assert dock.load_source(_wad(tmp_path, playpal=make_palette(seed=99))[0])
        assert not dock.mismatch_label.isHidden()
        qapp.processEvents()

        scroll = dock.findChild(QScrollArea)
        contents = scroll.widget()
        contents.layout().invalidate()
        contents.layout().activate()
        assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        assert contents.minimumSizeHint().width() <= scroll.viewport().width()
        assert contents.width() <= scroll.viewport().width()
        # Wrapped that narrow, the warning needs more lines; all of them show.
        label = dock.mismatch_label
        assert label.heightForWidth(label.width()) <= label.height()
    finally:
        window.close()
        dispose(qapp, window)


# Control: installing the callback without `cancellable=False` recorded True;
# red.
def test_a_slow_move_release_shows_a_bar_with_no_cancel_and_holds_operations(
    window, progress_dialog, monkeypatch
):
    """The Move tool's release render through the window's bar: titled with
    the tool, uncancellable, holding `_operation_running` while it reports
    and restoring it after, and stopping playback first."""
    from daubed.core.progress import RecordingProgress
    from daubed.tools import move
    from daubed.tools.base import MOD_SECONDARY

    monkeypatch.setattr(move, "_BAR_PIXELS_ROTATED", 1)
    pixels = np.zeros((24, 24, 4), dtype=np.uint8)
    pixels[..., 0] = np.arange(24, dtype=np.uint8) * 10
    pixels[..., 3] = 255
    _rgba_window(window, pixels)
    window.document.selection = Selection.from_rect(Rect(4, 4, 8, 8))
    window.select_tool("move")
    tool = window._tools["move"]
    tool.set_option("sampling", "bicubic")
    stopped = []
    monkeypatch.setattr(window, "stop_playback", lambda: stopped.append(True))
    held = []

    class WatchesTheWindow(RecordingProgress):
        def report(self, done, total, note=""):
            super().report(done, total, note)
            held.append(window._operation_running)

    progress_dialog.progress = WatchesTheWindow()
    context = window.canvas.tool_context()
    tool.on_press(context, 5, 5)
    tool.on_release(context, 5, 5)
    tool.on_press(context, 8, 8, MOD_SECONDARY)
    tool.on_move(context, 13, 5, MOD_SECONDARY)
    assert progress_dialog.opened == []

    tool.on_release(context, 13, 5, MOD_SECONDARY)

    assert tool._gesture.transform.angle != 0.0
    assert progress_dialog.opened == [(window, MoveTool.title)]
    assert progress_dialog.cancellable == [False]
    assert held and all(held)
    assert window._operation_running is False
    assert stopped == [True]


# Control: dropping `cancellable` from `_tool_progress`'s pass-through recorded
# False; red.
def test_a_smart_fill_brush_release_shows_a_bar_with_cancel(window, progress_dialog):
    from daubed.tools.smart_fill_brush import SmartFillBrushTool

    pixels = np.random.default_rng(3).integers(0, 256, (24, 24, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    pixels[10:13, 8:16] = (255, 0, 255, 255)
    _rgba_window(window, pixels)
    window.select_tool("smart_fill_brush")
    tool = window._tools["smart_fill_brush"]
    tool.set_option("size", 5)
    context = window.canvas.tool_context()
    tool.on_press(context, 8, 11)
    tool.on_move(context, 15, 11)
    tool.on_release(context, 15, 11)

    assert progress_dialog.opened == [(window, SmartFillBrushTool.title)]
    assert progress_dialog.cancellable == [True]
    assert not (window.document.layers[0].pixels[10:13, 8:16] == (255, 0, 255, 255)).all(-1).any()


# ----------------------------------------------------------------------
# Pick Colour from Image: the window's sampler
# ----------------------------------------------------------------------


def _shown_with(window, qapp, document):
    """`document` in a shown window at 8x, so each pixel is a block a
    global point can land in."""
    window._adopt_document(document, None)
    window.show()
    QTest.qWaitForWindowExposed(window)
    return _at_eight_times(window, qapp)


def _global_at(canvas, x: int, y: int):
    """The global point over the centre of image pixel `x, y`."""
    return canvas.viewport().mapToGlobal(canvas.mapFromScene(QPointF(x + 0.5, y + 0.5)))


def test_a_pick_reads_the_active_layer_not_the_preview_on_screen(window, qapp):
    """Revert: sample the canvas's displayed pixel instead. The preview is
    what the screen shows, so the brightened colour comes back."""
    from daubed.core.preview import preview_for
    from daubed.ops.brightness_contrast import BrightnessContrastOperation

    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[...] = (100, 60, 20, 255)
    pixels[2, 3] = (30, 90, 150, 255)
    document = Document(
        size=Size(6, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )
    canvas = _shown_with(window, qapp, document)
    spec = preview_for(BrightnessContrastOperation(), {"brightness": 80, "contrast": 0}, document)
    assert spec is not None
    window._set_operation_preview(spec)
    point = _global_at(canvas, 3, 2)
    # The preview really is on screen there, so reading the screen would differ.
    local = canvas.viewport().mapFromGlobal(point)
    shown = canvas.viewport().grab().toImage().pixelColor(local)
    assert shown.getRgb() != (30, 90, 150, 255)
    assert window._pick_document_colour(point) == (30, 90, 150, 255)
    assert window._pick_document_colour(_global_at(canvas, 0, 0)) == (100, 60, 20, 255)
    window._set_operation_preview(None)


def test_an_indexed_pick_is_the_palette_entry_with_a_transparent_index_away_from_zero(
    window, qapp
):
    entries = np.array(
        [[9, 9, 9, 255], [200, 0, 0, 255], [40, 50, 60, 0], [0, 0, 255, 255]], dtype=np.uint8
    )
    pixels = np.ones((4, 6), dtype=np.uint8)
    pixels[1, 1] = 2
    pixels[1, 2] = 3
    document = Document(
        size=Size(6, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=Palette(entries=entries, trns_length=4),
    )
    canvas = _shown_with(window, qapp, document)
    assert window._pick_document_colour(_global_at(canvas, 1, 1)) == (40, 50, 60, 0)
    assert window._pick_document_colour(_global_at(canvas, 2, 1)) == (0, 0, 255, 255)
    assert window._pick_document_colour(_global_at(canvas, 0, 0)) == (200, 0, 0, 255)


def test_a_pick_outside_the_image_or_under_another_window_is_none(window, qapp):
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[...] = (100, 60, 20, 255)
    document = Document(
        size=Size(6, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )
    canvas = _shown_with(window, qapp, document)
    point = _global_at(canvas, 2, 2)
    assert window._pick_document_colour(point) == (100, 60, 20, 255)
    assert window._pick_document_colour(_global_at(canvas, -3, 2)) is None
    assert window._pick_document_colour(_global_at(canvas, 2, 9)) is None

    over = QDialog(window)
    over.resize(80, 60)
    over.show()
    QTest.qWaitForWindowExposed(over)
    over.move(point.x() - 40, point.y() - 30)
    qapp.processEvents()
    assert QApplication.widgetAt(point) is over
    assert window._pick_document_colour(point) is None
    over.close()
    over.deleteLater()


def test_a_pick_on_the_tiling_ring_takes_the_pixel_the_ring_shows(window, qapp):
    """As the Picker does: the ring shows real pixels, so a pick there is one."""
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[...] = (100, 60, 20, 255)
    pixels[2, 3] = (30, 90, 150, 255)
    document = Document(
        size=Size(6, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )
    canvas = _shown_with(window, qapp, document)
    window._actions["view-tile-both"].trigger()
    qapp.processEvents()
    point = _global_at(canvas, -3, 2)
    assert QApplication.widgetAt(point) is canvas.viewport()
    assert window._pick_document_colour(point) == (30, 90, 150, 255)
    window._actions["view-tile-none"].trigger()


def _open_layer_group(window, *, active_index=3, rgba=False):
    from daubed.core.history import commands

    doc = _undo_rgba_document(layers=4) if rgba else _indexed_document(4)
    commands.group_layers(doc, [("layer", layer.uid) for layer in doc.layers[1:3]], name="Shading")
    group = doc.layer_groups[0].uid
    doc.active_index = active_index
    doc.active_group = None
    doc.history.clear()
    window._adopt_document(doc, None)
    return doc, group, window.layers_panel


@pytest.mark.parametrize("start", ["anchor", "multi", "stale"])
def test_layer_group_activation_commits_a_live_shape_to_its_latched_layer(window, qapp, start):
    from tests.test_layers_panel import _group_click

    doc, group, panel = _open_layer_group(window, active_index=3 if start == "multi" else 2)
    panel.set_thumbnail_box(0)
    window.show()
    qapp.processEvents()
    latched = doc.active_layer
    before = [layer.pixels.copy() for layer in doc.layers]
    window.palette_panel.strip.set_selected(1)
    _pending_shape(window, qapp, style="filled")
    if start == "multi":
        _group_click(panel, 1, modifiers=Qt.ControlModifier)
        assert panel.is_multi_selected() and window.canvas.tool_is_live
    if start == "stale":
        # A raw group uid left over a layer it contains can still resolve;
        # this must not make the click look like an already-current group.
        doc.active_group = group

    _group_click(panel, 1)
    assert not window.canvas.tool_is_live
    assert len(doc.history.undo_items()) == 1
    assert any(
        not np.array_equal(layer.pixels, pixels) for layer, pixels in zip(doc.layers, before)
    )
    for layer, pixels in zip(doc.layers, before):
        if layer is not latched:
            np.testing.assert_array_equal(layer.pixels, pixels)
    assert doc.active_group == group and panel.selected_nodes() == [("group", group)]
    window.undo()
    for layer, pixels in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, pixels)


@pytest.mark.parametrize("block", ["group", "hidden", "locked"])
def test_layer_group_blocks_paint_operation_and_index_only_commands(window, qapp, block):
    doc, group, panel = _open_layer_group(window, rgba=True)
    if block == "group":
        panel.list.setCurrentRow(1)
        reason = '"Shading" is a layer group. Select a layer to paint on it.'
        assert not panel.selected_indices() and not window._operation_layer_members()
        for key in ("layer-merge", "layer-merge-selected", "layer-alpha-from-layer"):
            assert not window._actions[key].isEnabled()
    else:
        panel.list.setCurrentRow(1)
        window._actions["layer-visibility" if block == "hidden" else "layer-lock"].trigger()
        panel.select_layer(2)
        reason = f'Layer group "Shading" is {block}.'
    action = window._operation_actions["invert"]
    assert not action.isEnabled() and action.statusTip() == reason
    assert not window._actions["layer-flip-h"].isEnabled()
    assert window._actions["layer-flip-h"].statusTip() == reason
    count = len(doc.history.undo_items())
    old = doc.active_layer.pixels.copy()
    window.select_tool("pencil")
    _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 1), (3, 2))
    assert window.status_message == reason
    assert not window.flip_layer_horizontal()
    np.testing.assert_array_equal(doc.active_layer.pixels, old)
    assert len(doc.history.undo_items()) == count


def test_layer_group_ctrl_click_nests_group_and_leaf_and_undo_redo(window, qapp):
    from tests.test_layers_panel import _group_click

    doc, group, panel = _open_layer_group(window, rgba=True)
    panel.set_thumbnail_box(0)
    window.show()
    qapp.processEvents()
    _group_click(panel, 1, modifiers=Qt.ControlModifier)
    before = list(doc.layers)
    window._actions["layer-group"].trigger()
    outer = next(node for node in doc.layer_groups if node.uid == doc.active_group)
    assert next(node for node in doc.layer_groups if node.uid == group).parent == outer.uid
    assert doc.layers[3].group_uid == outer.uid
    assert panel.selected_nodes() == [("group", outer.uid)]
    window.undo()
    assert doc.active_group is None and doc.layer_groups[0].parent is None
    assert all(a is b for a, b in zip(doc.layers, before))
    window.redo()
    assert panel.selected_nodes() == [("group", outer.uid)]
    panel.opacity.setValue(60)
    window._actions["layer-ungroup"].trigger()
    assert window.status_message == "The layer group's opacity and blend mode no longer apply."
    assert doc.layer_groups[0].uid == group and doc.layer_groups[0].parent is None
    assert len(doc.layers) == 4
    window.undo()
    assert doc.active_group == outer.uid


def test_layer_group_depth_cap_greys_button_and_menu(window):
    from daubed.core.layer_tree import MAX_GROUP_DEPTH

    doc, _, panel = _open_layer_group(window)
    panel.list.setCurrentRow(1)
    group = window._actions["layer-group"]
    assert group.text() == "&Group Layers" and not group.shortcut().toString()
    assert window._actions["layer-ungroup"].text() == "&Ungroup Layers"
    assert (
        window._actions["layer-ungroup"].statusTip()
        == "Remove the selected layer group, keeping its contents."
    )
    for _ in range(MAX_GROUP_DEPTH - 1):
        assert group.isEnabled() and panel.group_button.isEnabled()
        panel.group_button.click()
    assert not group.isEnabled() and not panel.group_button.isEnabled()
    assert group.statusTip() == f"Layer groups can nest at most {MAX_GROUP_DEPTH} levels deep."
    assert panel.group_button.toolTip() == f"Group. {group.statusTip()}"
    assert len(doc.layer_groups) == MAX_GROUP_DEPTH
    panel.group_selected()
    assert len(doc.layer_groups) == MAX_GROUP_DEPTH
    window.undo()
    assert group.isEnabled() and panel.group_button.isEnabled()


def test_layer_group_collapse_survives_reopen_and_playback_but_not_layer_activation(
    window, tmp_path
):
    from daubed.io import daub_doc

    doc, group, panel = _open_layer_group(window, active_index=2)
    panel.list.disclosurePressed.emit(group)
    assert doc.collapsed_groups == {group} and doc.active_index == 2
    path = tmp_path / "grouped.daub"
    daub_doc.save(doc, path)
    assert window.load_path(path)
    doc = window.document
    group = doc.layer_groups[0].uid
    assert doc.collapsed_groups == {group} and panel._row_for(2) == -1
    window._frame_view_action.setChecked(True)
    window._actions["frame-play"].setChecked(True)
    assert window.canvas.displayed_layer == 2
    window._advance_playback()
    assert window.canvas.displayed_layer == 3 and doc.active_index == 2
    assert doc.collapsed_groups == {group}
    window.stop_playback()
    window.select_layer_command("above")
    window.select_layer_command("below")
    assert doc.active_index == 2 and not doc.collapsed_groups
    assert panel.list.currentItem().text() == doc.layers[2].name


def test_layer_group_duplicate_and_delete_act_on_the_run(window):
    doc, group, panel = _open_layer_group(window)
    panel.list.setCurrentRow(1)
    window._actions["layer-duplicate"].trigger()
    copy = doc.active_group
    assert copy != group and panel.selected_nodes() == [("group", copy)]
    assert len(doc.layers) == 6 and sum(layer.group_uid == copy for layer in doc.layers) == 2
    window._actions["layer-delete"].trigger()
    assert len(doc.layers) == 4 and len(doc.layer_groups) == 1
    window.undo()
    assert len(doc.layers) == 6 and doc.active_group == copy
    window.redo()
    assert len(doc.layers) == 4


def test_layer_group_duplicate_keeps_the_copy_of_a_selected_ancestor_active(window, qapp):
    from tests.test_layers_panel import _group_click

    doc, group, panel = _open_layer_group(window, active_index=2)
    panel.set_thumbnail_box(0)
    window.show()
    qapp.processEvents()
    _group_click(panel, 1, modifiers=Qt.ControlModifier)
    assert panel.selected_nodes() == [("group", group), ("layer", doc.layers[2].uid)]
    window._actions["layer-duplicate"].trigger()
    assert len(doc.layers) == 6  # The explicit child was not copied twice.
    copy = doc.layer_groups[-1].uid
    assert doc.active_group == copy and panel.selected_nodes() == [("group", copy)]


@pytest.mark.parametrize("route", ["action", "handler"])
def test_flatten_image_bakes_a_singleton_layer_group_and_undo_restores_it(window, route):
    from daubed.core.history import commands

    doc = _square_opaque_document()
    original = doc.active_layer
    pixels_before = original.pixels.copy()
    commands.group_layers(doc, [("layer", original.uid)])
    commands.set_group_field(doc, doc.active_group, "opacity", 0.4)
    groups = doc.layer_groups
    doc.history.clear()
    window._adopt_document(doc, None)
    action = window._actions["image-flatten"]

    if route == "action":
        assert action.isEnabled()
        action.trigger()
    else:
        window.flatten_image()

    assert not doc.layer_groups and doc.active_layer.group_uid is None
    expected = pixels_before.copy()
    expected[..., 3] = 102  # 40% of the opaque fixture's alpha.
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert doc.history.undo_description == "Flatten Image"
    assert not action.isEnabled()
    baked = doc.active_layer
    window.flatten_image()
    assert doc.active_layer is baked and len(doc.history.undo_items()) == 1

    window.undo()
    assert doc.active_layer is original and doc.layer_groups is groups
    assert original.group_uid == groups[0].uid
    np.testing.assert_array_equal(original.pixels, pixels_before)
    assert action.isEnabled()


@pytest.mark.parametrize("which, index, group_row", [
    ("top", 2, 0), ("above", 2, 0), ("bottom", 0, 2), ("below", 0, 2),
])
def test_select_end_command_reveals_its_already_active_leaf(window, qapp, which, index, group_row):
    from daubed.core.history import commands
    from tests.test_layers_panel import _group_click

    doc = _indexed_document(3)
    leaf = doc.layers[index]
    commands.group_layers(doc, [("layer", leaf.uid)])
    group = doc.active_group
    doc.active_group = None
    doc.history.clear()
    window._adopt_document(doc, None)
    panel = window.layers_panel
    panel.set_thumbnail_box(0)
    window.show()
    qapp.processEvents()
    _group_click(panel, group_row, disclosure=True)
    assert doc.active_layer is leaf and doc.active_group is None
    assert doc.collapsed_groups == {group} and panel._row_for(index) == -1

    window._actions[f"layer-select-{which}"].trigger()

    assert not doc.collapsed_groups
    assert doc.active_layer is leaf and doc.active_group is None
    assert panel.list.currentItem().text() == leaf.name
    assert not doc.history.can_undo
