"""The main window: menus, the canvas, the status readout, and ownership of
the open document.

**This window owns the Document and the DocumentCompositor**; the canvas owns
neither. That direction matters: the canvas is a view, and a view that owns
its model cannot later be one of several views onto the same document.

**Every menu ships, and the ones with nothing behind them ship disabled.** A
program whose menu bar grows a menu at a time tells the reader nothing about
where it is going; a greyed item that names what it will do, and why it cannot
yet, is a roadmap rather than a gap. The rule that keeps that honest is that
nothing enabled anywhere may advertise capability the program does not have,
so an action is disabled at the same moment in the menu and in the panel, from
one list, not two that can drift.
"""

from __future__ import annotations

import contextlib
import functools
import html
import inspect
import json
import math
import os
import sys
import time
import traceback
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QEvent, QMimeData, QPoint, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QCursor,
    QDesktopServices,
    QFontMetrics,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPalette,
    QPixmap,
)
from PyQt5.QtWidgets import (
    QAction,
    QActionGroup,
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSizeGrip,
    QSlider,
    QStyle,
    QStyleOptionToolButton,
    QToolBar,
    QToolButton,
    QToolTip,
    QWidget,
)

from daubed import __version__ as VERSION
from daubed import perf_trace, session_log
from daubed.core import (
    brightmap,
    clipboard,
    color_profile,
    convert,
    error_diffusion,
    geom_ops,
    importing,
    name_pattern,
    palette_ops,
    palette_remap,
    palette_reorder,
    palette_sort,
    sheet,
    sprite_check,
)
from daubed.core.document import Document, blank_document
from daubed.core.document_groups import DocumentGroup, DocumentGroups
from daubed.core.document_set import DocumentSet, OpenDocument
from daubed.core.favourites import (
    FULL_REASON,
    NOTHING_TO_SAVE_REASON,
    STARTER_COLOURS,
    FavouriteColours,
    RecentColours,
)
from daubed.core.frames import (
    TOO_FEW_FRAMES_REASON,
    frame_position,
    frame_sequence,
    frame_step,
    is_animation,
)
from daubed.core.geometry import CENTRED, MirrorAxes, Point, Size, Symmetry, ring_pixel
from daubed.core.history import FieldDamage, FieldsDamage, StructuralDamage, commands
from daubed.core.history import stack as history_stack
from daubed.core.history.across import AcrossLedger
from daubed.core.icon_names import ADDON_ICON_PREFIX
from daubed.core.layer import Layer, PixelKind
from daubed.core.layer_merge import MergeRefused
from daubed.core.layer_navigation import layer_target
from daubed.core.layer_tree import active_group
from daubed.core.name_pattern import BatchSource, FolderListing
from daubed.core.options import IntOption
from daubed.core.palette import Palette
from daubed.core.palette_sort import DEFAULT_SORT_MODE
from daubed.core.progress import Cancelled
from daubed.core.selection import Selection, SelectionMode, combined
from daubed.core.selection_json import (
    SelectionJsonError,
    looks_like_polygon_json,
    mask_to_polygon_json,
    polygon_json_to_mask,
)
from daubed.edit_log import EditLogger
from daubed.io import art_codec, avif_doc, formats, jpeg_doc, palette_io, svg_doc, webp_doc
from daubed.io.gif_doc import DEFAULT_DELAY_MS
from daubed.io.refusal import SaveRefusal
from daubed.render.ruler_ticks import RULER_STEP_MODES
from daubed.render.viewport import (
    PIXEL_ASPECT_PRESETS,
    PIXEL_ASPECT_SQUARE,
    PIXEL_ASPECT_TALL,
    ZOOM_STEPS,
    axis_factors,
    describe_pixel_aspect,
    nearest_index,
    parse_pixel_aspect,
    parse_zoom_text,
    pixel_aspect_terms,
)

# Re-exported: the save-loss sentences moved to a Qt-free module the batch
# entry shares, and the suite still reads them from here.
from daubed.save_losses import (  # noqa: F401
    ANIMATION_BLENDING_CLAUSE,
    ANIMATION_SINGLE_FRAME_WARNING,
    ANIMATION_WARNING,
    FLATTEN_WARNING,
    LOSSES_INTRO,
    SAVE_LOSSES_HEADER,
    batch_losses_message,
    save_losses_body,
    with_article,
)
from daubed.save_losses import save_losses_message as _save_losses_message
from daubed.tools.eraser import NO_EMPTY_TO_ERASE_TO
from daubed.tools.frame import SHIFT_ASPECT_OPTION, shift_aspect_override

# `prompts` and `progress` as modules, never `from ... import confirm_discard`:
# the suite patches the attribute on the module, and a name bound here at
# import time would not see it, leaving an unanswered modal to abort the run.
from daubed.ui import (
    art_tile_dialog,
    command_registry,
    command_search,
    dialog_memory,
    drops,
    progress,
    prompts,
    svg_size_dialog,
)
from daubed.ui.batch_save_dialog import BatchRow, BatchSaveDialog
from daubed.ui.brightmap_dialog import BrightmapDialog
from daubed.ui.dialog_help import plain_title as _plain_title
from daubed.ui.dialog_memory import DialogMemory
from daubed.ui.dock_share import DockHeightKeeper
from daubed.ui.document_strip import DEFAULT_THUMBNAIL_BOX
from daubed.ui.geometry_dialog import MAX_DIMENSION
from daubed.ui.jpeg_save_dialog import JpegSaveDialog
from daubed.ui.key_tips import KeyTips, key_suffix
from daubed.ui.macro_recorder import MacroRecorder
from daubed.ui.operation_dialog import built_values as _built_operation_values
from daubed.ui.palette_dialogs import (
    ConvertToIndexedDialog,
    LoadPaletteDialog,
    RecolourEntriesDialog,
    _plural,
    consequences_for,
    promotion_for,
)
from daubed.ui.palette_panel import PALETTE_ORDER_GROUPS, chain_phrase
from daubed.ui.settings import (
    COLOUR_READOUT_MODES,
    CONSTRAIN_MODIFIERS,
    DEFAULT_ASPECT_CORRECTED_VIEW,
    DEFAULT_COLOUR_READOUT_MODE,
    DEFAULT_CONFIRM_DISCARD,
    DEFAULT_CONSTRAIN_MODIFIER,
    DEFAULT_DEFAULT_PRIMARY_COLOUR,
    DEFAULT_DEFAULT_SECONDARY_COLOUR,
    DEFAULT_DIALOG_TILE_COPIES,
    DEFAULT_DOOM_PICTURE_TRANSPARENT_INDEX,
    DEFAULT_FAVOURITE_COLUMNS,
    DEFAULT_FAVOURITE_ROWS,
    DEFAULT_KEEP_FAVOURITES,
    DEFAULT_LEVELS_GAMMA_NUMBERING,
    DEFAULT_NEW_IMAGE_HEIGHT,
    DEFAULT_NEW_IMAGE_OPEN_ON_LAST,
    DEFAULT_NEW_IMAGE_SKIP_DIALOG,
    DEFAULT_NEW_IMAGE_WHITE_BACKGROUND,
    DEFAULT_NEW_IMAGE_WIDTH,
    DEFAULT_OPEN_AS_TRUECOLOUR,
    DEFAULT_OPEN_NATIVE_AS_TRUECOLOUR,
    DEFAULT_OPEN_TAGGED_PROFILE,
    DEFAULT_OPEN_ZOOM_MODE,
    DEFAULT_RECENT_LIMIT,
    DEFAULT_REOPEN_ACTIVATES_EXISTING,
    DEFAULT_RULER_STEPS,
    DEFAULT_SELECTION_SHADE_COLOUR,
    DEFAULT_SHOW_BRUSH_OUTLINE,
    DEFAULT_SHOW_RULERS,
    DEFAULT_SHOW_TILE_COPIES,
    DEFAULT_SHOW_TOOL_ICON_CURSOR,
    DEFAULT_TILE_NO_OVERPAINT,
    DEFAULT_TOOL_ICON_SIZE,
    DEFAULT_WHEEL_BINDINGS,
    DEFAULT_WRAP_TOOL_OPTIONS,
    DEFAULT_ZOOM_INTERPOLATION,
    LEVELS_GAMMA_NUMBERINGS,
    MAX_FAVOURITE_COLUMNS,
    MAX_FAVOURITE_ROWS,
    MAX_ONION_COUNT,
    MAX_ONION_OPACITY,
    MAX_RECENT_COMMANDS,
    MIN_FAVOURITE_COLUMNS,
    MIN_FAVOURITE_ROWS,
    MIN_ONION_COUNT,
    MIN_ONION_OPACITY,
    STATE_VERSION,
    WHEEL_ACTIONS,
    BatchSaveFields,
    TilingLattice,
)
from daubed.ui.sheet_dialog import SheetSliceDialog
from daubed.ui.sheet_pack_dialog import SheetPackDialog
from daubed.ui.tiling_dialog import edge_wrap_note, edge_wraps
from daubed.ui.webp_save_dialog import WebpSaveDialog

#: The three commands macOS moves out of their menu into the application menu.
#: Set explicitly rather than left to `QAction`'s default `TextHeuristicRole`,
#: which matches on the action's *text*: an action later called "Options..."
#: would start migrating with nobody deciding it, and one renamed away from the
#: matched words would silently stop. Every other command is pinned to `NoRole`
#: for the same reason. Inert off macOS, where Qt ignores the role entirely.
MENU_ROLES = {
    "file-exit": QAction.QuitRole,
    "edit-preferences": QAction.PreferencesRole,
    "help-about": QAction.AboutRole,
}

#: What a first run opens at, and the ceiling the window's own minimum has to
#: stay under: three docks stacked in one column is how a window ends up
#: unable to open at the size it asks for.
#:
#: **Raised from 750 when the Tools dock reached nine tools**, which took the
#: minimum to 757px. The alternative measured was a three-column tool grid
#: (minimum 695px, dock 299px wide instead of 228px); the height was raised
#: instead, to keep the two-column arrangement the dock was narrowed for. The
#: program has gained a dock's worth of rows since 750 was picked.
#:
#: **The document strip (a third toolbar row) did not need a further raise,
#: even at its largest configurable size.** The thumbnail size is now a
#: preference (`document_strip.MIN_`/`MAX_THUMBNAIL_BOX`, 32-128), and the
#: strip's height grows with it 1:1, so the number that matters is the one at
#: the maximum. Measured: a bare window with no document open has a 638px
#: minimum before the strip; the strip adds 60px at the 32px minimum, 76px at
#: the 48px default, and 156px at the 128px maximum, landing the window
#: minimum at 698px, 714px and 794px respectively against this 816px default,
#: 22px of headroom at the maximum. The 757px figure above is stale; later
#: dock changes lowered the bare minimum well past the headroom that number
#: implied.
#:
#: **Raised again, from 800, when the Tools dock reached fifteen tools**: an
#: odd count leaves one button alone in a final grid row, which needs its own
#: row's worth of height to stay unscrolled at this default size.
#:
#: **Raised again, from 816 to 838, when the Tools dock reached seventeen
#: tools.** Text is a second odd-count tool arriving on top of the first, so
#: this is the same row-of-one cost paid twice rather than a new kind of
#: growth. Measured directly rather than estimated from the row height: 816px
#: left the dock's own scroll bar with 22px still to travel
#: (`verticalScrollBar().maximum()`), and 838px is the first height at which
#: that reaches 0.
#:
#: **Lowered back to 800 once neither row-of-one cost applied**: the Tools
#: dock's buttons now flow to the dock's width, so only an occasional new tool
#: starts a line. Measured at 800 with default thumbnails, offscreen and under
#: a real X server: window minimum 695px, and the dock's scroll bar inert at
#: every icon size once the dock dropped its bottom margin (Large had 1px to
#: travel under X without that). At the largest thumbnails it scrolls at 32px.
DEFAULT_WINDOW_SIZE = (1100, 800)

#: Pixels the status bar keeps for a message at the window's minimum width,
#: which the bar's width is folded into so the readouts can never overlap.
STATUS_MESSAGE_FLOOR = 150

#: Room past a readout's widest text, so a label holding exactly that text is
#: not flush against its neighbour.
READOUT_PAD = 4

#: Spacing between the status bar readouts: tight inside a group that reads as
#: one thing (a position and its unit), wider between groups.
READOUT_GAP_IN_GROUP = 2
READOUT_GAP_BETWEEN_GROUPS = 8

#: The spacer `QStatusBar` puts between its contents and the size grip,
#: hard-coded in Qt rather than taken from the style.
STATUS_BAR_GRIP_SPACER = 1

#: Where `QStatusBar` draws a message: from 6px in to 2px short of the first
#: permanent widget, both hard-coded in Qt rather than taken from the style.
STATUS_MESSAGE_LEAD = 6
STATUS_MESSAGE_GAP = 2

#: Dynamic property marking a menu whose rows answer a hover with their whole
#: status tip when the bar cannot show it. The menu bar wears it too, only so
#: that a menu added to it later is hooked.
ROW_TIP_TOOLTIPS_PROPERTY = "daubed_row_tip_tooltips"

#: The position readout's tooltip, and the one it wears greyed while the
#: pointer is over a tile copy and the readout names the image pixel
#: shown there.
CURSOR_POSITION_TIP = "Cursor position"
CURSOR_ON_COPY_TIP = "Cursor position, on a tile copy"

#: View > Tiling's modes as `(command, label, (horizontal, vertical), tip)`.
#: `view-tile-h` and `view-tile-v` keep the IDs the two old toggles had, so a
#: stored key binding still reaches them.
TILE_MODES = (
    ("view-tile-none", "&None", (False, False), "Paint on the image alone, with no tile copies."),
    (
        "view-tile-h",
        "Hori&zontal",
        (True, False),
        "Copies left and right: painting off one side continues at the other.",
    ),
    (
        "view-tile-v",
        "&Vertical",
        (False, True),
        "Copies above and below: painting off the top or bottom continues at the other.",
    ),
    (
        "view-tile-both",
        "&Both",
        (True, True),
        "Copies on every side: painting off any edge continues at the opposite one.",
    ),
)

#: Filters for the file dialogs, composed from `io/formats.py` rather than
#: written out here. The table of what the program can actually read and write
#: is one thing, and a filter that names a format the codecs do not handle is a
#: lie about what works, so there is one list, and this end formats it.
OPEN_FILTER = formats.filter_string()
SAVE_FILTER = formats.save_filter_string()
PALETTE_OPEN_FILTER = palette_io.palette_filter_string()
PALETTE_SAVE_FILTER = palette_io.palette_save_filter_string()


def build_save_image_dialog(
    parent, caption, start, filters, initial_filter, *, keep_name=False
):
    """The Save As dialog, opened on `initial_filter` with `start`'s name intact.

    An instance rather than `getSaveFileName`, because selecting a filter in a
    save dialog rewrites the name's suffix to the filter's first extension:
    `wall.tiff` became `wall.tif` and `IMP.PNG` became `IMP.png`, so Save As
    would no longer offer the file the document came from. `keep_name`
    re-selects the name after the filter; the caller passes it only for a
    document's own writable path, since a read-only one's rewrite
    (`texture.dds` to `texture.daub`) is the useful proposal there.
    """
    dialog = QFileDialog(parent, caption, start, filters)
    dialog.setAcceptMode(QFileDialog.AcceptSave)
    # What the static call restricts itself to: `_write_to` needs a local path.
    dialog.setSupportedSchemes(["file"])
    dialog.selectNameFilter(initial_filter)
    if keep_name:
        dialog.selectFile(os.path.basename(start))
    return dialog


def ask_save_image_path(
    parent, caption, start, filters, initial_filter, *, keep_name=False
):
    """`getSaveFileName`'s shape over `build_save_image_dialog`: `(path,
    selected filter)`, or two empty strings when cancelled."""
    dialog = build_save_image_dialog(
        parent, caption, start, filters, initial_filter, keep_name=keep_name
    )
    try:
        if dialog.exec_() != QDialog.Accepted or not dialog.selectedFiles():
            return "", ""
        return dialog.selectedFiles()[0], dialog.selectedNameFilter()
    finally:
        dialog.deleteLater()


#: A refused save's box: OK only, since the codec cannot write this document.
SAVE_REFUSED_TITLE = "Cannot save as {format}"
SAVE_REFUSED_TEXT = "{name} was not saved.\n\n{reason}"

#: What `Image > Save Back as Indexed` promises while it is ticked. Shared
#: with the note `load_path` shows on an open-as-truecolour conversion, so the
#: two sentences describing one flag cannot drift apart.
WRITEBACK_ARMED_NOTE = (
    "saving puts it back in its own palette unless off-palette colours are "
    "used."
)

#: And while it is unticked. Same clause shape, so the two status messages
#: differ only where the behaviour does.
WRITEBACK_DISARMED_NOTE = (
    "saving writes this image as truecolour rather than back into its own "
    "palette."
)

#: Introduces either note when the user is the one who just changed it.
WRITEBACK_TOGGLE_PREFIX = "Save Back as Indexed is {state}: "

#: Shown while an operation preview builds on the background worker.
PREVIEW_RENDERING_MESSAGE = "Rendering preview…"


def _holds_addon_feed(method):
    """Hold the addon change feed for the length of `method`, then feed once.

    For a method that activates other documents only to work on them and then
    moves on: subscribers hear where it ended, not every passing switch.

    Surplus positionals are dropped, as PyQt does for a plain method: a menu
    action passes `checked` to its slot, and `save_all` is one.
    """
    takes = len(inspect.signature(method).parameters) - 1

    @functools.wraps(method)
    def held(self, *args):
        self._addon_feed_holds += 1
        try:
            return method(self, *args[:takes])
        finally:
            self._addon_feed_holds -= 1
            if not self._addon_feed_holds:
                self._feed_addons()

    return held


def _brush_window_class(operation):
    """The Effect Brush settings window class for an operation (or its class),
    or None where its dialog opens modally instead. The three places that ask
    "window or modal" ask this, never `operation.dialog` itself."""
    from daubed.ui.effect_brush_settings import BRUSH_WINDOWS

    return BRUSH_WINDOWS.get(getattr(operation, "dialog", None) or "")


def _status_clock() -> float:
    """Seconds, for status-message deadlines. A seam a test can replace."""
    return time.monotonic()


def _remaining_ms(deadline: float) -> int:
    """Milliseconds left before `deadline` on `_status_clock`, zero or less once past."""
    return int(round((deadline - _status_clock()) * 1000.0))


def _preview_window_label(window) -> str:
    """The perf trace's name for a preview session no operation named: the
    title of the dialog or window showing it, else "preview"."""
    shown = QApplication.activeModalWidget() or QApplication.activeWindow()
    if shown is None or shown is window:
        return "preview"
    # A selection suffix in brackets is not part of the name.
    return shown.windowTitle().split(" (")[0].strip() or "preview"


def _menu_title(text: str) -> str:
    """Menu text as read: mnemonic `&` dropped, `&&` back to `&`."""
    return text.replace("&&", "\0").replace("&", "").replace("\0", "&")


def _add_submenu(parent: QMenu, title: str, status_tip: str) -> QMenu:
    """A submenu whose row says what it holds when the pointer rests on it.

    The tip goes on the submenu's `menuAction()`, the row in `parent`. A tip
    set on the `QMenu` itself never reaches the status bar from that row
    (measured offscreen with Qt 5.15.14: hovering the row shows the action's
    tip, and an empty bar for the menu's own).
    """
    submenu = parent.addMenu(title)
    submenu.menuAction().setStatusTip(status_tip)
    return submenu


def plain_text_tooltip(text: str) -> str:
    """`text` as a tooltip that shows exactly as written, markup and all.

    `QToolTip` guesses rich text, so a message quoting a file or macro named
    `<b>x</b>` would show a bold "x". Escaped inside `white-space:pre` rather
    than through `Qt.convertFromPlainText`: the tooltip word-wraps anything
    rich, and every mode of that helper, `WhiteSpacePre` included, came back
    wrapped where the plain message stayed on one line (measured with the
    real tooltip label).
    """
    if not text:
        return ""
    return f'<p style="white-space:pre">{html.escape(text, quote=False)}</p>'


def wrapped_text_tooltip(text: str) -> str:
    """`text` as a tooltip that word-wraps, markup shown as written.

    The sibling of `plain_text_tooltip` for text too long for one line: as
    rich text the tooltip label wraps it into a paragraph, where a 234
    character menu tip kept on one line would be wider than most menus. The
    escaping keeps a file or macro named `<b>x</b>` literal.
    """
    return f"<p>{html.escape(text, quote=False)}</p>" if text else ""


def _save_refused_text(path: Path, reason: str) -> str:
    """A codec's lowercase refusal sentence, as the body of the refusal box."""
    reason = reason[:1].upper() + reason[1:]
    if not reason.endswith("."):
        reason += "."
    return SAVE_REFUSED_TEXT.format(name=path.name, reason=reason)


def _warnings_said_by_save(before: list[str], after: list[str]) -> list[str]:
    """The entries of `after` a save put there, given a copy of the list taken
    before it.

    By identity, not equality: a save re-states a warning that still holds by
    removing its old copy and appending a fresh string, so an equal message
    already in `before` is not evidence the save stayed quiet. Everything else
    in the list (load-time warnings, a conversion's) is the same object it was,
    and repeating it after a save would describe the file just written as
    something it may no longer be. `before` must be a copy holding references,
    which also keeps every id in it alive for the comparison.
    """
    seen = {id(w) for w in before}
    return [w for w in after if id(w) not in seen]


@dataclass(frozen=True)
class _WriteResult:
    """What `MainWindow._write_entry_to` did: `error` is the sentence a user
    reads (or `None` on success), `warnings` what the save itself said."""

    error: str | None = None
    warnings: tuple = ()


def _save_refusal_message(document: Document, path: Path) -> str | None:
    """The refusal box's text for saving `document` to `path`, or `None` when
    the codec can write it. Qt-free for the same reason `_save_losses_message`
    is, and asked before it: a refused save has no losses worth confirming."""
    try:
        reason = formats.refusal_for(document, path)
    except formats.UnknownFormatError:
        # As in `_save_losses_message`: the save reports this itself.
        return None
    if reason is None:
        return None
    return _save_refused_text(path, reason)


#: Shown in Help > About. `VERSION` is imported from `daubed` above rather
#: than defined here, so the packaging scripts can read it without PyQt5.
AUTHOR = "Combinebobnt"
COPYRIGHT_YEAR = "2026"

#: Status tips for the clipboard commands.
#:
#: They once shipped disabled because "a Paste with no selection has
#: genuinely ambiguous semantics: new layer, replace the active one, at what
#: offset". Moving pixels answers it: a paste lands as a *floating* piece the
#: Move tool owns, at the selection's origin or the document's, and the user
#: puts it where they want before it becomes pixels.
CUT_TIP = "Lift the selected pixels onto the clipboard, leaving the area empty."
COPY_TIP = "Put a copy of the selected pixels on the clipboard."
PASTE_TIP = "Drop the clipboard's pixels in as a floating piece you can place."
PASTE_FROM_HISTORY_TIP = "Paste one of the last few things cut or copied in daubED."
CLEAR_RECENT_FILES_TIP = "Empty the Open Recent list."
RECENT_FILES_OFF_TIP = "Turn them on in Preferences > General."
CLEAR_CLIPBOARD_HISTORY_TIP = (
    "Forget everything cut or copied in daubED, and daubED's copy on the "
    "system clipboard."
)
COPY_SELECTION_TIP = (
    "Put the selection's shape, not its pixels, on the clipboard as text."
)
ERASE_SELECTION_TIP = "Erase the selected pixels, keeping the selection."
PASTE_SELECTION_TIP = (
    "Read a selection shape back off the clipboard. Hold Ctrl to add, Alt to "
    "subtract or Ctrl+Alt to intersect, the same as a selection tool's drag."
)
FEATHER_SELECTION_TIP = (
    "Soften the selection's edge by a radius, so it fades out instead of "
    "stopping hard. Changes no pixels until something paints, erases or "
    "fills through it."
)
INVERT_SELECTION_TIP = (
    "Select everything the selection leaves out. With nothing selected, "
    "select everything."
)
SELECT_COLOUR_TIP = (
    "Select every pixel of the active layer near a colour, with the magic "
    "wand's tolerance settings."
)
SELECT_PALETTE_RANGE_TIP = (
    "Select every pixel of the active layer whose palette index lies in a range."
)
#: Feather Selection's messages, shared with its macro step and its dialog.
from daubed.ops.macro_commands import (  # noqa: E402, I001
    FEATHER_SELECTION_BELOW_HALF,
    FEATHER_SELECTION_INDEXED,
    FEATHER_SELECTION_NO_EDGE,
    FEATHER_SELECTION_NOTHING_LEFT,
)
#: A remap onto the palette the image already has records nothing.
REMAP_ALREADY_IN_PALETTE = "The image is already in that palette."

#: Convert to Indexed appended `(0, 0, 0, 0)` to a palette with no
#: transparent entry, so erased pixels had somewhere to go.
TRANSPARENT_ENTRY_ADDED = (
    "A transparent entry was added at {index} for the fully transparent pixels."
)

#: Convert to Indexed under Nearest colour: how many pixels had no exact entry.
NEAREST_MOVED = "{count} moved to their nearest palette entry."

#: Nearest colour made an entry of a full palette alpha 0 for clear pixels.
HOLE_MADE_TRANSPARENT = (
    "Index {index} became transparent for the fully transparent pixels."
)

#: Why Cut refuses on an indexed image whose palette has no transparent entry.
#: The same question Add Layer asks, deliberately: there is no colour meaning
#: "empty" in such a palette, and filling the hole with index 0 would paint a
#: colour into it that composites and saves perfectly well while being wrong.
#:
#: **Names only the "what", not the "why".** The status bar elides rather than
#: wraps text that doesn't fit a narrow window, and the dropped clause (the
#: area left behind would need filling with an opaque colour) explained the
#: reason rather than the refusal itself, so it was the one safe to cut.
NO_EMPTY_TO_CUT_TO = "Cannot cut from this image: its palette has no transparent index."

#: Layer operations still waiting on something unbuilt.
#:
#: **One list, used twice**: this drives both the Layers menu here and the
#: Layers panel's disabled set. Two lists would drift, and the failure mode of
#: drift is a control that quietly destroys a layer with no way back.
#:
#: **Empty now.** Add, Duplicate and Delete left it when they shipped under
#: the "this build has no Save" safety net, and Merge Down leaves it with the
#: undo stack that replaces that net. The seam stays because it is what keeps
#: the next such operation from being gated in two places.
UNBUILT_LAYER_ACTIONS: tuple[str, ...] = ()

#: The onion-skin settings Preferences edits, by their `OnionSkin` field name.
ONION_PREFERENCES = ("before", "after", "opacity", "tint", "wrap")

#: Playback shows no frame for less than this, so a 0 ms delay (which a
#: loaded file can carry) cannot run the timer flat out.
MIN_PLAYBACK_DELAY_MS = 20

#: A strip edit's re-run expected to cost at most one stroke step runs at once.
RERUN_SYNC_BUDGET_MS = 33

#: A dearer one waits this long for the value to settle, the document strip's
#: thumbnail debounce: a slider drag on a large image then floods once, not per tick.
RERUN_SETTLE_MS = 150


def playback_delay(layer) -> int:
    """How long playback shows `layer`: its delay, or the GIF codec's default
    for a layer with none, never under `MIN_PLAYBACK_DELAY_MS`."""
    delay = DEFAULT_DELAY_MS if layer.frame is None else layer.frame.delay_ms
    return max(MIN_PLAYBACK_DELAY_MS, delay)

#: The reason those carry while the list is empty. It shared `NEEDS_EDITING`
#: with Cut/Copy/Paste until those were built, which was always a coincidence
#: of both being unfinished rather than a shared cause.
UNBUILT_LAYER_REASON = "Not available yet: this layer operation is not built."

#: The Help menu's placeholders, as `(text, reason)` pairs rather than
#: `UNBUILT_LAYER_ACTIONS`'s shared-reason shape, since each carries its own
#: reason. What's New is not deferred work: it waits on a build that bundles
#: release notes, which a source checkout does not, so the status tip says
#: that rather than implying a roadmap.
UNBUILT_HELP_ACTIONS: tuple[tuple[str, str], ...] = (
    (
        "&What's New...",
        "Not available yet: this build ships no release notes.",
    ),
)

#: Where Help > Project Page sends the system browser.
PROJECT_PAGE_URL = "https://github.com/Combinebobnt/daubED"

#: Record Macro's status tip when it can start a recording.
RECORD_MACRO_TIP = (
    "Record the adjustments, effects, selection and layer-select steps you "
    "run, to replay them later as a macro."
)

#: The Adjustments menu's Recolour Wizard row: its tip, and why it is greyed
#: with no image open or with nothing it gathers registered.
RECOLOUR_WIZARD_TIP = (
    "Preview colour and tone adjustments by region, then apply them as one undo step."
)
RECIPE_NEEDS_IMAGE = "Open an image to apply a recolour recipe."
COLOR_LOOKUP_TIP = (
    "Recolour with a .cube lookup table from a grading tool: the palette on an "
    "indexed image, the active layer on a truecolour one."
)
COLOR_LOOKUP_NEEDS_IMAGE = "Open an image to apply a lookup table."
COLOR_LOOKUP_NOT_RECORDED = "Stop recording first: a macro cannot record Color Lookup."
COLOR_LOOKUP_CONTEXT_CHANGED = "The image or its active layer changed. Reopen Color Lookup."
#: How many lookup tables Color Lookup's Recent list keeps, per window.
COLOR_LOOKUP_RECENT_LIMIT = 8
STYLE_TRANSFER_TIP = (
    "Rebuild the active layer from patches of another image's texture, "
    "keeping its shapes. Copies pixels only: no new colours on an indexed image."
)
STYLE_TRANSFER_NEEDS_IMAGE = "Open an image to retexture it."
STYLE_TRANSFER_NOT_RECORDED = "Stop recording first: a macro cannot record Style Transfer."
STYLE_TRANSFER_NEEDS_SOURCE = "Open another image, or add a layer, to use as the style source."
STYLE_TRANSFER_CONTEXT_CHANGED = "The image or its active layer changed. Reopen Style Transfer."
DISPLACE_TIP = (
    "Shift the active layer's pixels by amounts read from another image or layer, "
    "the map. Moves pixels only: no new colours on an indexed image."
)
DISPLACE_NEEDS_IMAGE = "Open an image to displace it."
DISPLACE_NOT_RECORDED = "Stop recording first: a macro cannot record Displace by Map."
DISPLACE_NEEDS_SOURCE = "Open another image, or add a layer, to use as the map."
DISPLACE_CONTEXT_CHANGED = "The image or its active layer changed. Reopen Displace by Map."
SYNTHESISE_TEXTURE_TIP = (
    "Grow a new image of a chosen size from a sample of the active layer, "
    "optionally tileable. Copies pixels only: no new colours on an indexed image."
)
SYNTHESISE_TEXTURE_NEEDS_IMAGE = "Open an image to take a sample from."
EFFECT_BRUSH_SETTINGS_TIP = (
    "Change the settings of the effect the Effect Brush paints, with a "
    "preview. The window can stay open while you paint, and each change "
    "applies to the next stroke. Nothing is applied to the image."
)
#: The tip for an effect whose dialog has no settings window, so opens modally.
EFFECT_BRUSH_SETTINGS_MODAL_TIP = (
    "Change the settings of the effect the Effect Brush paints, with a "
    "preview. Nothing is applied to the image."
)
#: The Settings button's text on the options strip, where the tool is named already.
EFFECT_BRUSH_SETTINGS_SHORT = "Settings..."
EFFECT_BRUSH_SETTINGS_NEEDS_IMAGE = "Open an image to set up the Effect Brush's effect."
EFFECT_BRUSH_NO_SETTINGS = "{label} has no settings."
#: The settings window's reason for a refusal that gave none.
STORE_REFUSED = "These settings cannot be used on this image."
SYNTHESISE_TEXTURE_NOT_RECORDED = "Stop recording first: a macro cannot record Synthesise Texture."
CHANNEL_OPERATIONS = frozenset({"channel_mixer", "colour_to_alpha", "luma_alpha"})
ALPHA_FROM_LAYER_TIP = "Replace alpha on the active layer of the active image using another layer."
FINISH_CANVAS_EDIT = "Finish or cancel the current canvas edit first."
RECOLOUR_WIZARD_NEEDS_IMAGE = "Open an image to recolour it."
RECOLOUR_WIZARD_NOTHING_TO_GATHER = "No colour or tone adjustment is available."

_REPEAT_EFFECT_ACTIONS = (
    (False, "Reapply the last adjustment or effect to the active image with the same settings."),
    (True, "Open the last adjustment or effect with its previous settings on the active image."),
)

#: The Macros menu's placeholder row, shown while no macro is saved.
NO_MACROS_TIP = "Macros you record are listed here."

#: Why no macro can run while one is recording: the run's own steps would be
#: recorded into it, or be missing from it, and neither is what was asked.
STOP_RECORDING_FIRST = "Stop recording before running a macro."

#: The Scripts submenu's placeholder row, shown while the folder holds none.
NO_SCRIPTS_TIP = "Put .py files in the scripts folder to list them here."

#: Why no script can run while a macro is recording: a script's edits are
#: not steps a macro can replay.
STOP_RECORDING_FOR_SCRIPT = "Stop recording before running a script."

#: Why no script can run this session: `--no-addons` and `DAUBED_NO_ADDONS`
#: are the "no third-party code" switch, and a script is third-party code.
SCRIPTS_DISABLED = "Scripts are off for this session, along with addons."

#: Help > Find Command's tip.
FIND_COMMAND_TIP = "Search every command by name, and run it or see where it lives."
#: Find Command's id prefix for a View > Panels toggle, which has no registry row.
PANEL_COMMAND_PREFIX = "panel-"
#: Find Command's reason for a greyed row whose action names none.
NO_DOCUMENT_REASON = "Open or create an image first."
GENERIC_REFUSAL = "Not available right now."
#: Reasons a sweep puts on a greyed row's status tip, shared by several rows.
SELECT_FIRST = "Select an area first."
NOTHING_HELD = "Nothing is selected or floating."
ONE_IMAGE_OPEN = "Only one image is open."
FRAME_VIEW_OFF = "Turn on Frame View first."
PALETTE_NEEDS_INDEXED = "Needs an indexed image (Image > Convert to Indexed)."
NOT_IN_GROUP = "This image is not in a group."
#: Rows whose sweep always names its reason on the tip when it greys them.
_ROW_FAMILY_PREFIXES = (
    command_registry.MACRO_RUN_PREFIX,
    command_registry.SCRIPT_RUN_PREFIX,
    command_registry.RECIPE_RUN_PREFIX,
)
#: A row built with its refusal as its tip, whose sweep always names one:
#: no tip is descriptive, so any tip on it while greyed is the reason.
_TIP_BASELINES = {"layer-merge-selected": ""}
#: Where a command no menu bar menu holds is found instead, by id prefix.
_NAMED_SURFACES = {
    "favourites-": "Colours panel > More",
    "effects-brush-settings": "Effect Brush options",
}

#: The Python Console row's tip while it can open.
CONSOLE_TIP = "Type Python against the open images, one undo entry per statement."

#: Why a console statement cannot run while a macro is recording.
STOP_RECORDING_FOR_CONSOLE = "Stop recording before running console code."

#: Why a console statement cannot run while something else is.
CONSOLE_BUSY = "Something else is running; try again once it finishes."

#: How much of one script run's printed output the session log keeps: the
#: tail, since a traceback or a final summary is what a reader wants.
SCRIPT_OUTPUT_LOG_LIMIT = 8000

#: The Layers menu's four navigation commands, which a macro can record.
LAYER_SELECT_COMMANDS = (
    "layer-select-above",
    "layer-select-below",
    "layer-select-top",
    "layer-select-bottom",
)

#: Which documents `MainWindow.run_macro` runs on.
MACRO_SCOPE_ACTIVE = "active"
#: The strip's selection, which is the active image unless several are.
MACRO_SCOPE_SELECTED = "selected"
MACRO_SCOPE_ALL = "all"
MACRO_SCOPE_GROUP = "group"
#: Every open document but the active one.
MACRO_SCOPE_OTHERS = "others"
#: One open document, named by its entry's uid.
MACRO_SCOPE_ENTRY = "entry"


def _name_list(paths) -> str:
    """File names for a status sentence, the first five then a count."""
    shown = ", ".join(path.name for path in paths[:5])
    if len(paths) > 5:
        shown += f", and {len(paths) - 5} more"
    return shown


def _import_load_warnings(sources) -> tuple[str, ...]:
    """The loader warnings of sources about to be imported, which are never
    adopted and so have no other route to the status bar. Leaves out what the
    load said about a tag as an opened document keeps it: an import compares
    that tag against the destination's and says so itself."""
    warnings: list[str] = []
    for source in sources:
        about_tag = color_profile.open_warnings(source.color_profile)
        warnings += [w for w in source.warnings if w not in about_tag]
    return tuple(dict.fromkeys(warnings))


def _opens_one_tile(path) -> bool:
    """Whether `path`'s codec opens one chosen tile of a file (a Build Engine
    `.art`) rather than the whole file. False for an unclaimed extension."""
    try:
        return "tile" in getattr(formats.codec_for(path), "LOAD_OPTIONS", ())
    except formats.UnknownFormatError:
        return False


#: Why steps cannot be transferred: the only open image is their source.
TRANSFER_NEEDS_ANOTHER_IMAGE = "Open another image to transfer these steps to."

#: Why steps cannot be transferred while another operation is running.
TRANSFER_BUSY = CONSOLE_BUSY

#: Transfer Steps from History's status tip when it can open.
TRANSFER_STEPS_TIP = (
    "Pick adjustments and effects already applied to this image and run them on other images."
)

#: Why Add Layer is unavailable on an indexed image whose palette has no
#: transparent entry. Not a missing feature: there is no colour that means
#: "empty" in that palette, and filling with index 0 would paint over the
#: whole document.
NO_TRANSPARENT_INDEX = (
    "Not available for this image: its palette has no transparent index, so "
    "an empty layer would have to be filled with an opaque colour."
)

#: Add Layer's status tip when it *is* available.
ADD_LAYER_TIP = "Add a new empty layer above the selected one."

#: The status bar's word on a Ctrl or Shift click that leaves several layers
#: selected, so the reach of the next Layers menu command is visible.
LAYERS_SELECTED_MESSAGE = "{count} layers selected"

#: Import from File's status tip when it *is* available.
IMPORT_LAYERS_TIP = "Bring another image's layers into this document."

#: Import Sprite Sheet's status tip when it *is* available.
IMPORT_SHEET_TIP = "Cut a sheet from a file into cells, one new layer per cell."

#: Slice into Layers' status tip while it is live, and why it greys.
SLICE_SHEET_TIP = "Cut this image into cells, one layer per cell, as a new image."
PACK_SHEET_TIP = "Lay this image's frames out as a grid on one new image."
IMAGE_STATISTICS_TIP = "Average, median and extreme colours of the image or the selection."
SPRITE_CHECK_TIP = (
    "List likely mistakes in the active layer, such as stray pixels and pinholes,"
    " with a one-step Fix for some."
)
SPRITE_CHECK_STALE_MESSAGE = "Sprite Check is out of date: check again."
SPRITE_CHECK_NOTHING_MESSAGE = "Nothing left to fix there."
#: How long a burst of edits is gathered into one Sprite Check, as Image Statistics does.
SPRITE_CHECK_DEBOUNCE_MS = 200
COLOR_PROFILE_TIP = (
    "See which colour profile the image is tagged with; assign another or convert to sRGB."
)
SLICE_NEEDS_ONE_LAYER = (
    "Needs a single-layer image: flatten it first, so the slice never "
    "composites frames or layers into one picture behind your back."
)

#: The Layers menu's flip, rotate and offset rows, each with its status tip
#: while live. Each says "whole", since the selection does not limit
#: it, and that the selection stays put, since it does not move with it either.
LAYER_GEOMETRY_TIPS = {
    "layer-flip-h": (
        "Mirror each selected layer, whole, left to right. "
        "The selection and the other layers stay put."
    ),
    "layer-flip-v": (
        "Mirror each selected layer, whole, top to bottom. "
        "The selection and the other layers stay put."
    ),
    "layer-rotate-cw": (
        "Turn each selected layer, whole, a quarter turn clockwise. "
        "The selection and the other layers stay put."
    ),
    "layer-rotate-ccw": (
        "Turn each selected layer, whole, a quarter turn anticlockwise. "
        "The selection and the other layers stay put."
    ),
    "layer-rotate-180": (
        "Turn each selected layer, whole, upside down. "
        "The selection and the other layers stay put."
    ),
    "layer-offset": (
        "Slide each selected layer, whole, wrapping what falls off the edge. "
        "The selection and the other layers stay put."
    ),
}

#: Why the two quarter turns grey on a non-square image.
QUARTER_TURN_NEEDS_SQUARE = (
    "Only on a square image: a quarter turn would not fit the canvas."
)

class GeometryRefusal(Exception):
    """A whole-image command declining one image, in words for the user."""


#: Why Crop to Selection refuses an image the active image's rectangle misses.
CROP_MISSES_IMAGE = "The selection rectangle lies outside this image."

#: Under the size boxes of a Resize or Canvas Size run over differently sized images.
SELECTION_SIZES_DIFFER = (
    "The selected images differ in size. Pixels gives every image this size; "
    "Percent scales each one."
)

#: Why Flatten Image did nothing to a one-layer image.
NOTHING_TO_FLATTEN = "This image has only one layer, so there is nothing to flatten."

#: Redo's status tip when it *is* available.
REDO_TIP = "Put back the edit you just took back."

#: Place Text's status tip. Return types a new line while typing, so this is
#: the key that lands the text there; it keeps the selection, as Finish does.
PLACE_TEXT_TIP = "Land the text being typed or placed, keeping the selection."

#: Why Redo is unavailable while a piece is floating. Not a missing feature:
#: spending a history redo here would land on a document the uncommitted piece
#: has no item to be recovered from, so the press waits until the piece is
#: settled with Enter or Ctrl+D, or thrown away with Escape.
REDO_HELD_BY_PIECE = (
    "Not available while pixels are being moved: finish the move with Enter, "
    "or press Escape to drop it, and Redo comes back."
)
#: `REDO_HELD_BY_PIECE` while text is typed, where Enter types a new line.
REDO_HELD_BY_TYPING = (
    "Not available while typing: place the text with Ctrl+Return, "
    "or press Escape twice to drop it, and Redo comes back."
)

#: Undo and Redo Across Images: their texts with nothing to name, the status
#: tips when available, and why each is greyed.
UNDO_ACROSS_TEXT = "Undo Across Images"
REDO_ACROSS_TEXT = "Redo Across Images"
UNDO_ACROSS_TIP = "Take back the last run over several images, on every image it changed."
REDO_ACROSS_TIP = "Put back the run over several images you just took back, on every image."
NOTHING_TO_UNDO_ACROSS = "No run over several images to undo."
NOTHING_TO_REDO_ACROSS = "No run over several images to redo."
UNDO_ACROSS_BLOCKED = '"{name}" has been edited since {run}. Undo that first.'
REDO_ACROSS_BLOCKED = '"{name}" has been undone past {run}. Redo that first.'
#: Committing the piece would bury the active image's member under it.
ACROSS_HELD_BY_PIECE = "Finish or cancel the floating piece first."
ACROSS_BUSY = "Not available while an operation is running."


def _undo_top(document):
    """`document`'s newest undo item, or None with nothing to undo."""
    items = document.history.undo_items()
    return items[-1] if items else None


def _sole_new_damage(history, before):
    """The damage claim of the one item a run pushed on top of `before` (the
    undo items held beforehand), or None to redraw the whole canvas.

    Only when exactly one item is new, by identity as `ops/provenance.py`
    marks items, and the old top is still under it. A claim vouches for the
    pixels its own item wrote, so two pushes must not narrow to the second
    one's rect, and a `replace_top` leaves the replaced item's pixels
    unclaimed. An eviction from the bottom of a full stack changes neither.
    """
    items = history.undo_items()
    old = {id(item) for item in before}
    new = [item for item in items if id(item) not in old]
    if len(new) != 1 or new[0] is not items[-1]:
        return None
    if before and (len(items) < 2 or items[-2] is not before[-1]):
        return None
    return new[0].damage


def _recent_with(paths: list[str], path: str) -> list[str]:
    """`paths` with `path` moved or added to the front, one entry per file."""
    path = os.path.abspath(path)

    def key(p: str) -> str:
        # normcase is a no-op on macOS, whose default volumes ignore case too.
        return p.casefold() if sys.platform == "darwin" else os.path.normcase(p)

    kept = [p for p in paths if key(p) != key(path)]
    return [path, *kept][:COLOR_LOOKUP_RECENT_LIMIT]


def block_to_image(block) -> QImage | None:
    """A `PixelBlock` as a **detached** RGBA QImage, for the system clipboard.

    Detached is the whole point of the `.copy()`. A QImage constructed over a
    numpy buffer views that memory rather than owning it, and QImage is
    implicitly shared, so handing one to `QClipboard` would leave the
    clipboard pointing at an array this function is about to drop. The copy
    makes Qt allocate and own the bytes, which is the only form safe to give
    away.

    RGBA and not indices, because that is all a system clipboard can carry.
    It is interop only: this program's own Paste reads the native block, so a
    same-document copy never passes through here. A feathered copy's alpha is
    scaled by its coverage, so another program receives the soft edge.
    """
    if block is None or block.is_empty:
        return None
    rgba = (
        block.palette.lut_straight[block.pixels]
        if block.kind is PixelKind.INDEX8
        else clipboard.faded_pixels(block)
    )
    rgba = np.ascontiguousarray(rgba)
    if block.mask is not None:
        rgba = rgba.copy()
        rgba[~block.mask] = 0
    size = block.size
    view = QImage(rgba.data, size.w, size.h, 4 * size.w, QImage.Format_RGBA8888)
    return view.copy()


def thumbnail_rgba(block, edge: int = 48) -> np.ndarray:
    """A block's straight RGBA at no more than `edge` pixels a side.

    **Strided before converting**, so a huge copy costs a few kilobytes here
    rather than a full-size RGBA array: indices go through the palette and a
    feather's coverage fades the alpha on the small array only.
    """
    height, width = block.pixels.shape[:2]
    step = max(1, math.ceil(max(height, width) / edge))
    pixels = block.pixels[::step, ::step]
    if block.kind is PixelKind.INDEX8:
        rgba = block.palette.lut_straight[pixels]
    elif block.coverage is not None:
        rgba = clipboard.fade_by_coverage(pixels, block.coverage[::step, ::step])
    else:
        rgba = pixels.copy()
    if block.mask is not None:
        rgba[~block.mask[::step, ::step]] = 0
    return np.ascontiguousarray(rgba)


def clip_thumbnail(block, edge: int = 48) -> QIcon:
    """A history row's icon: the block shrunk (or grown, nearest neighbour)
    to fit `edge` square on transparency. Display only; never feeds a paste."""
    rgba = thumbnail_rgba(block, edge)
    height, width = rgba.shape[:2]
    small = QImage(rgba.data, width, height, 4 * width, QImage.Format_RGBA8888).copy()
    scaled = small.scaled(edge, edge, Qt.KeepAspectRatio, Qt.FastTransformation)
    canvas = QImage(edge, edge, QImage.Format_ARGB32_Premultiplied)
    canvas.fill(Qt.transparent)
    painter = QPainter(canvas)
    painter.drawImage((edge - scaled.width()) // 2, (edge - scaled.height()) // 2, scaled)
    painter.end()
    return QIcon(QPixmap.fromImage(canvas))


def image_to_block(image: QImage | None, origin: Point) -> clipboard.PixelBlock | None:
    """The system clipboard's `QImage`, converted to a `PixelBlock` this
    program can place. `None` for a null image: nothing on the clipboard, or
    something Qt could not decode as a picture at all.

    **The missing half of interop until now.** `block_to_image` put daubED's
    own copies where other programs could read them; nothing read the other
    direction back in, so Paste from outside the program had no path to
    follow regardless of what the clipboard held. `_update_clipboard_actions`
    only ever asked the *native* clipboard whether it was empty.

    Converted through Qt (`convertToFormat`) rather than by hand: the
    clipboard can hand back any of several premultiplied or alpha-less
    formats depending on the source program, and `Format_RGBA8888` is the same
    straight-alpha target `block_to_image` writes for the opposite direction,
    so the two are symmetric.

    The read-into-numpy shape matches `ui/colours_panel.py`'s own
    `_ensure_image`: `bits()` then `setsize()` then `frombuffer`, respecting
    `bytesPerLine()` rather than assuming no row padding, and `.copy()`ing out
    immediately so the array is fully daubED's own rather than a view into
    memory Qt could still touch.
    """
    if image is None or image.isNull():
        return None
    converted = image.convertToFormat(QImage.Format_RGBA8888)
    width, height = converted.width(), converted.height()
    buffer = converted.bits()
    buffer.setsize(converted.byteCount())
    view = np.frombuffer(buffer, dtype=np.uint8).reshape(
        height, converted.bytesPerLine() // 4, 4
    )
    pixels = view[:, :width, :].copy()
    return clipboard.PixelBlock(pixels=pixels, kind=PixelKind.RGBA8, origin=origin)


def _clip_description(entry: clipboard.ClipEntry) -> str:
    """`64 x 48, indexed, SPRITE.png`: an entry's size, kind and source."""
    size = entry.block.size
    kind = "indexed" if entry.block.kind is PixelKind.INDEX8 else "truecolour"
    parts = [f"{size.w} x {size.h}", kind]
    if entry.source:
        parts.append(entry.source)
    return ", ".join(parts)


def clipboard_history_label(position: int, entry: clipboard.ClipEntry) -> str:
    """A history row's text: mnemonic 1 to 9 then 0, the verb, what it holds.

    The source name is the user's own text, so a literal `&` in it is doubled
    rather than read as a second mnemonic.
    """
    mnemonic = (position + 1) % 10
    description = _clip_description(entry).replace("&", "&&")
    return f"&{mnemonic}  {entry.verb}  {description}"


def clipboard_history_tip(entry: clipboard.ClipEntry) -> str:
    """A history row's status tip, saying what choosing it does."""
    return (
        f"Paste this {entry.verb.lower()} ({_clip_description(entry)}) and make "
        "it the current copy."
    )


def system_clipboard_has_image() -> bool:
    """Whether the system clipboard currently holds something paste-able.

    Checked through `mimeData().hasImage()` rather than by calling
    `QClipboard.image()` and looking: this runs from every gating refresh
    (every stroke, every history change), and the MIME check answers without
    decoding pixels, where `.image()` cannot avoid it.
    """
    mime = QApplication.clipboard().mimeData()
    return mime is not None and mime.hasImage()


def system_clipboard_has_selection_json() -> bool:
    """Whether the system clipboard currently holds parseable polygon-list
    selection JSON, the fact Paste Selection's enabled state gates on.

    Mime-first, like `system_clipboard_has_image` just above: `hasText()`
    answers without reading the string, and the string itself is small enough
    that parsing it on every gating refresh is not worth avoiding the way
    decoding a pasted image would be. `looks_like_polygon_json` is the same
    structural check `polygon_json_to_mask` runs before it commits to
    rasterising, so a payload that is well-formed but selects nothing (an
    empty `polygonList`) reports as no selection to paste, matching what
    `paste_selection` itself would do with it.
    """
    mime = QApplication.clipboard().mimeData()
    if mime is None or not mime.hasText():
        return False
    try:
        data = json.loads(mime.text())
    except (ValueError, RecursionError):
        return False
    return looks_like_polygon_json(data)


#: Rides along on the system clipboard beside the image, naming the daubED
#: copy that put it there.
#:
#: **This exists because `QClipboard.ownsClipboard()` cannot be trusted.**
#: Measured under the `offscreen` platform the tests run on: it returns False
#: even immediately after this process sets the clipboard itself, so a
#: precedence rule built on it silently inverts. Whether it is honest on the
#: user's real desktop is not something a headless test run can check, and the
#: decision it would gate is the one that can punch a transparent hole through
#: a sprite, so it is not a question worth asking a platform API at all.
#:
#: A token we write and read ourselves answers the same question with no
#: platform behaviour in the middle: another program's copy simply has no
#: token on it. Other applications ignore the extra MIME type.
CLIPBOARD_TOKEN_MIME = "application/x-daubed-clipboard-token"


def system_clipboard_token() -> bytes | None:
    """The daubED token on the system clipboard, or None if it carries none.

    None means the clipboard's contents came from somewhere else: either
    another program, or a daubED that has since been replaced by one.
    """
    mime = QApplication.clipboard().mimeData()
    if mime is None or not mime.hasFormat(CLIPBOARD_TOKEN_MIME):
        return None
    return bytes(mime.data(CLIPBOARD_TOKEN_MIME))


#: The palette commands, as `(key, label, status tip)`.
#:
#: **One list, used twice**, the same seam `UNBUILT_LAYER_ACTIONS` uses: it
#: builds the actions here and the two host lists below name the same objects.
#: It was written this way because *where* these belong was genuinely open,
#: and the decision was deliberately left until they had been used:
#: **answered 2026-08-15**, and the answer really did cost one line per
#: action, which is what the arrangement was for.
PALETTE_ACTIONS = (
    (
        "palette-recolour",
        "Recolour Entry...",
        "Change the colour of the selected palette entry. Every pixel using "
        "it follows; the indices are untouched.",
    ),
    (
        "palette-primary",
        "Colour Wheel",
        "Show the colour wheel for the active drawing colour.",
    ),
    (
        "palette-swap",
        "Swap Colours",
        "Exchange the two entries the left and right mouse buttons paint "
        "with.",
    ),
    (
        "palette-to-rgba",
        "Convert to Truecolour",
        "Expand this indexed image to full RGBA. Always exact.",
    ),
    (
        "palette-to-indexed",
        "Convert to Indexed",
        "Reduce this image back to its palette, refusing any pixel with no "
        "exact entry. One that never had a palette asks which to use and how to match.",
    ),
)

#: The option each built-in tool calls its size: a dab's Size, an outline's
#: Width, a font's Size. Written out rather than searched for by name, so a
#: tolerance, a spacing or an addon's own `size` is never mistaken for one.
TOOL_SIZE_OPTIONS = {
    "pencil": "size",
    "brush": "size",
    "eraser": "size",
    "recolour": "size",
    "spray": "size",
    "clone": "size",
    "smudge": "size",
    "effect_brush": "size",
    "smart_fill_brush": "size",
    "liquify": "size",
    "shapes": "width",
    "line": "width",
    "text": "size",
}

#: `(command id, action text, direction, large, status tip)` per size command.
#: A large command steps by the window's `tool_size_step`, read at each press.
#: Menu-less, like the palette and tool actions: added to the window so the
#: key fires without a menu item.
TOOL_SIZE_ACTIONS = (
    (
        "tool-size-decrease",
        "Decrease Tool Size",
        -1,
        False,
        "Make the active tool's size, width or font size one smaller.",
    ),
    (
        "tool-size-increase",
        "Increase Tool Size",
        1,
        False,
        "Make the active tool's size, width or font size one larger.",
    ),
    (
        "tool-size-decrease-large",
        "Decrease Tool Size by Step",
        -1,
        True,
        "Make the active tool's size smaller by the Large tool size step setting.",
    ),
    (
        "tool-size-increase-large",
        "Increase Tool Size by Step",
        1,
        True,
        "Make the active tool's size larger by the Large tool size step setting.",
    ),
)

#: Where each palette command lives, decided 2026-08-15 after using them.
#:
#: The split is by **how often you reach for it while drawing**, not by
#: subject. Recolouring an entry and picking the pencil's colour are part of
#: drawing and belong under the hand that is already in the Palette panel;
#: converting a whole document between colour kinds is a once-in-a-while
#: whole-image operation, which is what the Image menu is for.
#:
#: The two conversions are **never both enabled** (a document is either
#: indexed or truecolour), so the Image menu always shows one of them greyed.
#: That is a statement about the document rather than about the build, which
#: is why they are not in the unbuilt list.
#: `palette-primary` left this list when the Colours panel arrived. That was
#: always where the full colour controls were going; what stays in the Palette
#: panel is what edits the *palette*, and picking a drawing colour never did.
#:
#: **Each is reached by a gesture, and the drawing colour by a button too.**
#: Double-clicking a swatch (in either panel) triggers the matching action;
#: `palette-primary` is also the default action of the Colours panel's
#: Wheel button, the way the Palette panel's Swap button holds
#: `palette-swap`. Both stay in these lists because the exactly-one-host
#: invariant below is about which panel owns a command, not about how that
#: panel exposes it.
#: `palette-swap` is hosted here rather than in the Colours panel, even though
#: the primary/secondary pair is that panel's idea. The Colours panel had a
#: Swap button of its own before this command existed and still calls its own
#: method; this panel is where the command is the *only* way to reach a swap,
#: because that button is disabled on an indexed document and this dock does
#: not even show that page there. Host follows the panel that needs it.
PALETTE_PANEL_ACTIONS = ("palette-recolour", "palette-swap")
COLOURS_PANEL_ACTIONS = ("palette-primary",)

#: `palette-primary`'s tooltip, which only the Colours panel's Wheel button
#: shows (a menu shows the text and the status tip). The action shows the
#: Colour Wheel dock; the modal picker stays for value-returning callers.
PICKER_TIP = (
    "Show the Colour Wheel panel: drag on the wheel to change the active "
    "colour as you paint, with value, alpha and hex beneath."
)
IMAGE_MENU_PALETTE_ACTIONS = ("palette-to-rgba", "palette-to-indexed")

#: Image > Animation Properties' status tip while it is live.
ANIMATION_PROPERTIES_TIP = "Set how many times the animation loops when saved."

#: Image > Copy / Apply Sprite Offsets' status tips.
COPY_OFFSETS_TIP = (
    "Remember this image's sprite origin, to give to other images with Apply "
    "Sprite Offsets."
)
APPLY_OFFSETS_TIP = (
    "Give this image, or every image selected in the strip, the copied sprite "
    "origin."
)

#: The toolbar's object name. `saveState` skips any toolbar or dock without
#: one (and warns to stderr, which nobody reads), so the layout would
#: silently fail to persist.
TOOLBAR_OBJECT_NAME = "MainToolBar"

#: Which command wears which icon, command id on the left, icon name on the
#: right.
#:
#: **Written out rather than derived from the id.** Most of the two
#: vocabularies happen to agree, which is exactly what makes deriving one from
#: the other tempting and wrong: they are different lists that overlap. Several
#: pairs disagree (`layer-delete` wears `layer-remove`, `edit-deselect` wears
#: `select-none`, the four palette sorts share `palette-sort`) and plenty of
#: commands have no icon at all, so a derived mapping would resolve `file-exit`
#: to a name the closed vocabulary raises on.
#:
#: **Checkable items stay text-only, the View menu's display toggles aside**
#: (Pixel Grid, Show Tile Copies, both Mirror toggles, Frame View,
#: Onion Skin, Play Animation, Light Preview and Palette Cycle). The tiling
#: mode's radio items are text-only too: an icon would replace the radio mark.
#: Under Fusion an icon replaces a menu item's tick and its checked state then
#: shows only as a sunken frame, which is too faint where the state matters.
#:
#: **One table rather than an argument at each call site.** Around fifty
#: places call `_add_action`; scattering the mapping through them means the
#: set of icons the chrome actually uses cannot be read anywhere, and
#: `reload_icons` re-issues from this, so a call site that forgot to pass one
#: would simply never update on a theme change.
ACTION_ICONS = {
    "file-new": "file-new",
    "file-open": "file-open",
    "file-save": "file-save",
    "file-save-as": "file-save-as",
    "file-save-all": "file-save-all",
    "file-save-batch": "file-save-all",
    "file-close": "file-close",
    "edit-undo": "edit-undo",
    "edit-redo": "edit-redo",
    "edit-cut": "edit-cut",
    "edit-copy": "edit-copy",
    "edit-paste": "edit-paste",
    "edit-copy-selection": "selection-copy",
    "edit-paste-selection": "selection-paste",
    "edit-erase-selection": "selection-erase",
    "edit-select-all": "select-all",
    "edit-deselect": "select-none",
    "edit-feather-selection": "select-feather",
    "edit-commit": "edit-commit",
    "edit-preferences": "edit-preferences",
    "view-zoom-in": "view-zoom-in",
    "view-zoom-out": "view-zoom-out",
    "view-zoom-fit": "view-zoom-fit",
    "view-zoom-actual": "view-zoom-actual",
    "view-grid": "view-grid",
    "view-tiling": "view-tiling",
    "view-mirror-h": "view-mirror-h",
    "view-mirror-v": "view-mirror-v",
    "view-frames": "view-frames",
    "view-onion-skin": "frame-onion",
    "frame-play": "frame-play",
    "view-light-preview": "view-light-preview",
    "view-palette-cycle": "view-palette-cycle",
    "image-crop": "image-crop",
    "image-trim": "image-trim",
    "image-resize": "image-resize",
    "image-canvas-size": "image-canvas-size",
    "image-offset": "image-offset",
    "image-flip-h": "image-flip-h",
    "image-flip-v": "image-flip-v",
    "image-rotate-cw": "image-rotate-cw",
    "image-rotate-ccw": "image-rotate-ccw",
    "image-rotate-180": "image-rotate-180",
    "image-offsets": "image-sprite-offsets",
    "image-animation-properties": "image-animation",
    "palette-to-rgba": "palette-to-rgba",
    "palette-to-indexed": "palette-to-indexed",
    "palette-load": "palette-load",
    "palette-save": "palette-save",
    "palette-recolour-many": "tool-recolour",
    "palette-sort-hue": "palette-sort",
    "palette-sort-luminance": "palette-sort",
    "palette-sort-saturation": "palette-sort",
    "palette-sort-view": "palette-sort",
    "layer-add": "layer-add",
    "layer-delete": "layer-remove",
    "layer-duplicate": "layer-duplicate",
    "layer-merge": "layer-merge-down",
    "layer-merge-selected": "layer-merge-down",
    "layer-raise": "layer-raise",
    "layer-lower": "layer-lower",
    "layer-visibility": "layer-visibility",
    "layer-lock": "layer-lock",
    "layer-rename": "layer-rename",
    # The Image menu's glyph for the same motion; the menu says which scope.
    "layer-flip-h": "image-flip-h",
    "layer-flip-v": "image-flip-v",
    "layer-rotate-cw": "image-rotate-cw",
    "layer-rotate-ccw": "image-rotate-ccw",
    "layer-rotate-180": "image-rotate-180",
    "layer-offset": "image-offset",
    "layer-import": "layer-import",
    "help-contents": "help-contents",
    "help-shortcuts": "help-shortcuts",
}

#: Toolbar button styles, keyed by the stored label mode. "auto" is resolved
#: against whether an icon set is installed, which is why it is not in here.
_BUTTON_STYLES = {
    "text-only": Qt.ToolButtonTextOnly,
    "text-beside-icon": Qt.ToolButtonTextBesideIcon,
    "icons-only": Qt.ToolButtonIconOnly,
}

#: Label-mode names as they appear in the View menu.
LABEL_MODE_LABELS = (
    ("auto", "&Automatic"),
    ("text-only", "&Text Only"),
    ("text-beside-icon", "Text &Beside Icons"),
    ("icons-only", "&Icons Only"),
)

#: Readout-mode names as they appear on the status bar button and in the View
#: menu. The modes themselves are the settings layer's list, imported above, so
#: the two cannot drift.
COLOUR_READOUT_LABELS = {"rgb": "RGB", "hsv": "HSV"}

#: View > Ruler Steps' items, keyed by `RULER_STEP_MODES` in the same order.
RULER_STEP_LABELS = {
    "decimal": "&Decimal (1, 2, 5, 10)",
    "binary": "&Powers of Two (2, 4, 8, 16)",
}
RULER_STEP_TIPS = {
    "decimal": "Number the rulers in steps of 1, 2, 5, 10.",
    "binary": "Number the rulers in powers of two, matching texture and flat sizes.",
}


class MainWindow(QMainWindow):
    """The application window."""

    #: Emitted when `_operation_running` goes from True to False.
    operation_finished = pyqtSignal()

    #: The operation whose preview is showing, naming its `perf preview` line.
    _perf_preview_label: str | None = None

    @property
    def _operation_running(self) -> bool:
        return self._operation_running_flag

    @_operation_running.setter
    def _operation_running(self, running: bool) -> None:
        was_running = self._operation_running_flag
        self._operation_running_flag = running
        # No edit may land on an operation's instance mid-apply, and no
        # preview build may read a layer the run is writing.
        if (brush_window := getattr(self, "_effect_brush_window", None)) is not None:
            brush_window.setEnabled(not running)
            if running:
                brush_window.suspend_preview()
        # A nested save/restore puts True back over True, which ends nothing.
        if was_running and not running:
            self.operation_finished.emit()

    def __init__(self, parent=None, *, settings=None) -> None:
        """`settings` is injected, and `None` means persist nothing.

        The test suite builds and closes this window dozens of times. If it
        constructed its own QSettings, one test's floated dock would leak into
        the next through a shared file: order-dependent flakiness that
        surfaces weeks later, in whichever test happens to run second. `None`
        is also the honest default for a window nobody asked to persist.
        """
        super().__init__(parent)
        self.setWindowTitle("daubED")
        self.resize(*DEFAULT_WINDOW_SIZE)

        self._docset = DocumentSet()
        self._settings = settings
        #: Copy Sprite Offsets' slot, session-only and never the system
        #: clipboard, which would lose an image the user had copied there.
        self._copied_offsets: Point | None = None
        #: `shift_resize_aspect` for a window with no store, which still applies.
        self._unsaved_shift_resize_aspect = SHIFT_ASPECT_OPTION.default
        # Per axis, whether the edges wrapped when last looked at: tiling
        # starts at None, so both do (`_note_edge_wrap`).
        self._edge_wraps = (True, True)
        #: `show_tile_copies` and `tile_no_overpaint` for a window with no store.
        self._unsaved_show_tile_copies = DEFAULT_SHOW_TILE_COPIES
        self._unsaved_tile_no_overpaint = DEFAULT_TILE_NO_OVERPAINT
        self._unsaved_dialog_tile_copies = DEFAULT_DIALOG_TILE_COPIES
        #: Live always, whether or not a store is injected: `None` means
        #: persist nothing, not "there is no model to mutate", the same
        #: split `_docset` itself keeps. Loaded once here rather than read
        #: fresh on every access, because a group is mutated in place
        #: (`DocumentGroups.assign` and friends) and a property that
        #: re-decoded JSON on every read would hand back a different object
        #: each time, breaking identity for anything that holds onto one.
        #: **Groups persist but nothing auto-opens at launch**: restoring the
        #: open set is session restore, a different feature, so every group
        #: starts closed on a fresh run regardless of what its path list
        #: remembers.
        self._document_groups = (
            DocumentGroups.from_json_ready(settings.document_groups)
            if settings is not None
            else DocumentGroups()
        )
        #: Same live-always split as the groups. Frozen, so every change goes
        #: through `_set_favourites`, which is also the only persisting path.
        #: **Presence, not emptiness, decides first use**: a stored `[]` is a
        #: Clear the user chose, and a damaged blob is still not a first run.
        #: The starter set is written once, so a later build changing it
        #: reaches nobody who already has a collection. With Keep off a launch
        #: shows the starters without writing them, so the stored set survives.
        if settings is None:
            self._favourites = FavouriteColours.starter()
        elif not settings.keep_favourites:
            self._favourites = FavouriteColours.starter()
        elif settings.has_favourite_colours:
            self._favourites = FavouriteColours.from_json_ready(
                settings.favourite_colours
            )
        else:
            self._favourites = FavouriteColours.starter()
            settings.favourite_colours = self._favourites.to_json_ready()
        #: Changed colours accepted from a picker or settled on in the Colour
        #: Wheel dock, newest first. Session
        #: only, like Paste from History: no settings key, never written.
        self._recent_colours = RecentColours()
        #: The live row preference, kept here so a window with no store
        #: still honours a change for the rest of its run.
        self._favourite_rows = (
            settings.favourite_rows if settings is not None else DEFAULT_FAVOURITE_ROWS
        )
        self._favourite_columns = (
            settings.favourite_columns
            if settings is not None
            else DEFAULT_FAVOURITE_COLUMNS
        )

        # Imported here rather than at module scope to keep the import graph
        # acyclic and the module cheap to import: canvas_widget pulls in the
        # whole render/ stack.
        from daubed.ui.canvas_widget import CanvasWidget

        self.canvas = CanvasWidget(self)
        self.setCentralWidget(self.canvas)
        # One pair of handlers on the window covers every part of it: the
        # canvas turns its own drop acceptance off, and an ordinary
        # non-accepting child propagates a drag up to here anyway.
        self.setAcceptDrops(True)
        self.canvas.cursor_position_changed.connect(self._on_cursor_moved)
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        self.canvas.pixel_aspect_changed.connect(self._on_pixel_aspect_changed)

        self._actions: dict[str, QAction] = {}
        #: Each command's own status tip and tooltip, for telling a reason from them.
        self._command_tips: dict[str, str] = {}
        self._command_tooltips: dict[str, str] = {}
        self._command_palette = None
        #: Find Command's recents for a window with no store.
        self._unsaved_recent_commands: list[str] = []
        #: Every command's current sequence: the shipped defaults with the
        #: user's overrides merged over them. Resolved once here rather than
        #: read per action, so a stored binding for a command that no longer
        #: exists is dropped in one place.
        # Before `resolve`, so a previous window's addon, macro and script rows
        # are not resolved: a stored key kept for a stale row would skip the
        # clash check when this window's own row for it is merged.
        command_registry.set_addon_rows(())
        command_registry.set_macro_rows(())
        command_registry.set_recipe_rows(())
        command_registry.set_script_rows(())
        self._keybinds, suppressed = command_registry.resolve(
            settings.keybinds if settings is not None else {},
            settings.secondary_keybinds if settings is not None else {},
        )
        self._key_suppression_notices = []
        for cid, slot, sequence, holder, holder_slot in suppressed:
            self._report_key_suppression(cid, slot, sequence, holder, holder_slot)
        #: `(command_id, slot) -> sequence` for each shipped default left off
        #: the live table, so it can come back once its key is free again.
        self._displaced_defaults: dict[tuple[str, int], str] = {}
        overrides = (
            (settings.keybinds, settings.secondary_keybinds) if settings is not None else ({}, {})
        )
        for cid, pair in command_registry.defaults().items():
            for slot, sequence in enumerate(pair):
                if sequence and cid not in overrides[slot] and not self._keybinds[cid][slot]:
                    self._displaced_defaults[(cid, slot)] = sequence
        # Before any action exists: `_apply_keybind_to` refreshes it on every rebinding.
        self._key_tips = KeyTips(lambda cid: self._keybinds.get(cid, ("", "")), self)
        # Addon window hooks (`ui/addon_host.py`). The feed exists before any
        # menu is built, since building them reaches `_update_history_actions`.
        from daubed.ui.addon_host import ChangeFeed

        self._addon_failures: list[str] = []
        self._diagnostics_stale = False
        self.addon_feed = ChangeFeed(self._record_addon_failure)
        self._addon_feed_holds = 0
        self._addon_menu: QMenu | None = None
        self._addon_rows: list[tuple[str, str]] = []
        self._addon_hosts: list = []
        self._addon_hooks_ran = False
        #: One instance per tool name, kept for the life of the window so a
        #: tool's options survive being switched away from and back.
        self._tools: dict[str, object] = {}
        #: The tool active before the current one, for the Picker's "Switch
        #: to previous tool". None until a second tool has been chosen.
        self._previous_tool_name: str | None = None
        #: One instance per operation name, mirroring `_tools`: kept for the
        #: life of the window so a reopened parameter dialog starts from
        #: whatever was last typed rather than the schema default.
        self._operations: dict[str, object] = {}
        self._last_effect: tuple[str, dict] | None = None
        #: The accepted editor state includes unticked steps; the runnable recipe does not.
        self._recolour_wizard_draft = None
        self._recipes = {}
        self._recipe_row_actions: dict[str, QAction] = {}
        #: Color Lookup's Recent paths, most recent first. Paths only, never
        #: tables, and never read until chosen. Not persisted.
        self._color_lookup_recent: list[str] = []
        #: Apply Colormap's Recent files, the same way.
        self._colormap_recent: list[str] = []
        #: What Style Transfer's dialog last ran with, for its next opening.
        self._style_transfer_settings = None
        #: Likewise for Displace by Map, plus a weak reference to the image
        #: or layer its map was read from: the next opening reads it afresh.
        self._displace_settings = None
        self._displace_source = None
        #: Likewise for Synthesise Texture.
        self._texture_synthesis_settings = None
        #: Its preview worker, made at first use and kept: each executor owns a thread for life.
        self._texture_synthesis_executor = None
        #: True while `run_operation` is on the stack. A long-running operation
        #: pumps events from inside its progress dialog, so a delivered event
        #: could otherwise start a second operation on the same document
        #: halfway through the first one's working copy. A property, so every
        #: exit, each `finally` included, passes the setter that announces it.
        self._operation_running_flag = False
        #: The Effect Brush's open settings window, or None (`_sync_effect_brush_settings`).
        self._effect_brush_window = None
        #: The context it was built for, and the objects pinned so their ids stay unique.
        self._effect_brush_window_key = None
        self._effect_brush_window_pins = ()
        #: None, or inside `_one_effect_brush_sync` whether a sync was asked for.
        self._effect_brush_sync_pending = None
        #: Where the user left it, for the rest of the session.
        self._effect_brush_window_position = None
        #: Above 0 while a caller activates entries only to put the original
        #: back (`_with_entry_active`, Save All): those activations must not
        #: collapse the strip's multi-selection the way a real switch does.
        self._entry_sandwich_depth = 0
        #: Runs the active tool's `rerun_last` after an options-strip edit,
        #: restarted on every edit so a slider drag coalesces. Built before
        #: `_install_tool` connects the strip to it.
        self._rerun_timer = QTimer(self)
        self._rerun_timer.setSingleShot(True)
        self._rerun_timer.timeout.connect(self._rerun_last_gesture)
        #: `_after_stroke`'s cost after the last re-run that changed anything,
        #: paced on alongside the tool's own `rerun_cost_ms`.
        self._rerun_refresh_ms = 0.0
        #: Select by Colour's, Select Palette Range's and Feather Selection's
        #: last values, for this session only.
        self._region_values: dict[str, dict] = {}
        #: The last accepted answer of each dialog `dialog_memory` keys, for
        #: this session only. Undo never touches it.
        self._dialog_memory = DialogMemory()
        #: Told about every operation `_apply_operation` runs; keeps them only
        #: while a macro is recording.
        self._macro_recorder = MacroRecorder()
        #: Which history items the session log has already listed, per uid.
        self._edit_logger = EditLogger()
        #: Set while `rewind_to` loops, so it logs one line, not one per step.
        self._rewinding = False
        #: Which undo items each run over several images left, keyed by
        #: entry uid, for Undo and Redo Across Images.
        self._across = AcrossLedger()
        # A run's last refresh can happen while it still holds the flag.
        self.operation_finished.connect(self._update_across_actions)
        #: The `warnings` entries already logged, per uid. References, not a
        #: count: a save rewrites the list in place, so its length means nothing.
        self._warnings_logged: dict[int, list[str]] = {}
        #: What the macros directory held when last read, and the files in it
        #: that did not load. Reread by `reload_macros`.
        self._macros: list = []
        self._macro_failures: list = []
        #: The Macros menu's one-row-per-macro actions, rebuilt with the list.
        self._macro_row_actions: dict[str, QAction] = {}
        #: `(stem, title)` per macro as last read, to tell a menu reopen that
        #: changed nothing from one the open keybind views must follow.
        self._macro_rows: tuple[tuple[str, str], ...] = ()
        #: `(kind, stem, key)` per macro or script row already reported as
        #: clashing this session, and the reports still waiting for the status
        #: bar to exist.
        self._macro_clashes_reported: set[tuple[str, str, str]] = set()
        self._macro_clash_notices: list[str] = []
        #: The per-document lines from the last macro run, for the manager.
        self.last_macro_summary: list[str] = []
        #: The scripts folder as last read, and the Scripts submenu's
        #: one-row-per-script actions, kept in step by `reload_scripts` the
        #: way the macro rows are by `reload_macros`.
        self._scripts: list = []
        self._script_row_actions: dict[str, QAction] = {}
        self._script_rows: tuple[tuple[str, str], ...] = ()
        #: Script consent for a window with no settings store: this session only.
        self._session_confirmed_scripts: set[tuple[str, str]] = set()
        #: Set by `app.main` from the addon report; see `addons_disabled`.
        self._addons_disabled = False
        #: The open Python Console, or None; see `show_console`.
        self._console_window = None
        #: Operation name to its menu action, keyed by the bare name rather
        #: than the prefixed command id: `run_operation` and the availability
        #: sweep both look an operation up by the name `OPERATIONS` uses. The
        #: same action also joins `_actions` under its command id, so it is
        #: reachable both ways.
        self._operation_actions: dict[str, QAction] = {}
        #: Tool name to its checkable action. Declared empty here because the
        #: panels install the starting tool while they are built, which is
        #: before the actions exist, so `select_tool` has to be safe then, and
        #: `_build_tool_actions` ticks whatever is already selected once it
        #: catches up.
        self._tool_actions: dict[str, QAction] = {}
        #: Group index to the actions carrying that cycle group's key, filled
        #: by `_build_tool_actions`. Declared empty here for the same reason as
        #: `_tool_actions`: the panels can drive an update before it has run.
        self._cycle_actions: dict[int, list[QAction]] = {}
        #: Command id to the two tool size actions, filled by
        #: `_build_tool_size_actions`. Declared empty for the same reason as
        #: `_tool_actions`: a tool is installed before the actions exist.
        self._tool_size_actions: dict[str, QAction] = {}
        #: Sort mode to its checkable View-menu action, filled by
        #: `_add_view_menu_toggles`. Declared empty here so
        #: `set_default_palette_sort_mode` can run safely before that menu
        #: exists, the same reason `_tool_actions` is declared early.
        self._palette_order_actions: dict[str, QAction] = {}
        #: Cut and Copy's native store. Per window rather than a module global
        #: so it holds a `PixelBlock` in whatever the document actually
        #: contains: an indexed copy keeps its indices, and a copy and paste
        #: inside one image never touches a colour.
        #:
        #: **Deliberately outlives the document**, so copying from one image,
        #: closing it and pasting into another works. That is the useful
        #: behaviour and it is safe rather than merely convenient: the block
        #: carries its source palette, and `adapt` converts through the same
        #: exact-match-or-refuse path a whole-document conversion uses. A
        #: clipboard cleared on close would make the obvious workflow fail for
        #: no gain.
        self._clipboard = clipboard.Clipboard()
        #: The token last written onto the system clipboard beside our RGBA
        #: copy, or None if nothing of ours is out there. Paired with
        #: `_clipboard`: together they say "the native block describes what
        #: the system clipboard is currently showing".
        self._clipboard_token: bytes | None = None
        #: The image last offered when its token could not be read back, so
        #: Clear can still recognise our copy by its pixels. None otherwise.
        self._clipboard_tokenless_image: QImage | None = None
        self._clipboard_serial = 0
        #: History-row icons by entry serial, pruned to live entries on rebuild.
        self._clip_thumbnails: dict[int, QIcon] = {}
        self._build_palette_actions()
        self._menu_icon_actions: dict[QMenu, dict[QAction, str]] = {}
        self._build_menus()
        # After the menus, which is where every action in `ACTION_ICONS` is
        # built, and before the toolbar, which shares those same QAction
        # objects rather than making its own.
        self._register_command_menu_icons()
        self._apply_action_icons()
        self._build_toolbar()
        self._refresh_finish_tip()
        self._build_panels()
        # After the panels: the tool keys are shown in the Tools panel's
        # tooltips, so the panel has to exist before they are built.
        self._build_tool_actions()
        self._build_tool_size_actions()
        self._build_status_bar()
        # After the toolbar, the docks and the status bar, whose buttons it binds.
        self._bind_key_tips()
        self._show_macro_clash_notices()
        self._add_view_menu_toggles()
        # After every action exists, and over all of them rather than per call
        # site: seven places build a QAction and only one is `_add_action`.
        self._apply_menu_roles()
        # After the last construction-time menu (the View menu's Panels submenu).
        self._hook_menu_bar_row_tips()
        for widget in (*self._menu_icon_actions, *self._toolbar_button_actions):
            widget.installEventFilter(self)
        # Before the first availability sweep, while tips are still descriptive.
        self._capture_command_tips()
        self._update_readouts()
        self._update_document_actions()

        # **Last, and deliberately so.** `restoreState` matches saved entries
        # against the window's children by object name, so running it before
        # every dock and toolbar exists restores nothing at all: silently,
        # with no error and a window that looks merely un-persisted.
        if self._settings is not None:
            # Settle default dock sizes first, or their pending layout distorts the saved split.
            self.layout().activate()
        # Taken before the saved layout lands: this is what Reset Panel Layout returns to.
        self._default_layout = self.saveState(STATE_VERSION)
        self._restored_state = False
        if self._settings is not None:
            self._settings.restore_geometry(self)
            self._restored_state = self._settings.restore_state(self)
        # A restored layout may have shown or hidden the Reference panel.
        self.reference_dock.refresh_canvas()
        # A restored state is the user's split; only a default one is re-split.
        self._resplit_pending = not self._restored_state
        if self._restored_state:
            # Only alongside the blob they were saved with, which `dock_heights` checks.
            records = self._settings.dock_heights()
            for name, keeper in self._height_keepers().items():
                if name in records:
                    keeper.seed(records[name])

        # **The very last statement, after the line above that already claims
        # to be last.** A crash dialog is parented to this window, so a crash
        # during construction must not find one: it would queue a dialog into
        # an event loop that never starts, and the next-launch sweep covers
        # that case instead. Imported here rather than at module scope: the
        # entry point imports this module, so a top-level import back would
        # close the loop.
        from daubed import app

        app.register_crash_host(self)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_menus(self) -> None:
        self._build_file_menu()
        self._build_edit_menu()
        self._build_view_menu()
        self._build_image_menu()
        self._build_layers_menu()
        self._build_window_menu()
        self._build_adjustments_menu()
        self._build_effects_menu()
        self._build_macros_menu()
        self._build_help_menu()

    def _build_file_menu(self) -> None:
        menu = self.menuBar().addMenu("&File")
        self._add_action(
            menu, "&New...", "file-new", self._new_file_command,
            "Create a new blank image.",
        )
        menu.addSeparator()
        self._add_action(
            menu, "&Open...", "file-open", self._open_file_command,
            "Open an image file.",
        )
        self._recent_menu = _add_submenu(
            menu, "Open &Recent", "Reopen a recently opened image."
        )
        # Parented to the window, not the menu, so a rebuild's `clear()`
        # detaches it rather than deleting it.
        self._clear_recent_action = QAction("&Clear Recent Files", self)
        clear_recent = self._clear_recent_action
        self._apply_keybind_to(clear_recent, "file-clear-recent")
        clear_recent.setStatusTip(CLEAR_RECENT_FILES_TIP)
        clear_recent.triggered.connect(self.clear_recent_files)
        self._actions["file-clear-recent"] = clear_recent
        self._recent_menu.aboutToShow.connect(self._rebuild_recent_menu)
        self._rebuild_recent_menu()
        menu.addSeparator()
        self._add_action(
            menu, "&Save", "file-save", self.save_file,
            "Write the image back to the file it came from.",
        )
        self._add_action(
            menu, "Save &As...", "file-save-as", self.save_file_as,
            "Write the image to a new file.",
        )
        self._add_action(
            menu, "Save A&ll", "file-save-all", self.save_all,
            "Write every changed image back to its file, after asking.",
        )
        self._add_action(
            menu, "Save &Batch As...", "file-save-batch", self.save_batch_as,
            "Write several open images at once, named from a pattern.",
        )
        menu.addSeparator()
        self._add_action(
            menu, "&Close", "file-close", self._close_file_command,
            "Close the open image.",
        )
        self._add_action(
            menu, "Close Selected &Images", "file-close-selected",
            self.close_selected_images,
            "Close every image selected in the strip, asking once about unsaved changes.",
        )
        self._add_action(
            menu, "N&ext Image", "file-next-document", self._next_document_command,
            "Switch to the next open image.",
        )
        self._add_action(
            menu, "&Previous Image", "file-previous-document",
            self._previous_document_command,
            "Switch to the previous open image.",
        )
        self._add_action(
            menu, "&First Image", "file-first-document", self._first_document_command,
            "Switch to the first image in the document strip.",
        )
        self._add_action(
            menu, "Las&t Image", "file-last-document", self._last_document_command,
            "Switch to the last image in the document strip.",
        )
        self._add_action(menu, "E&xit", "file-exit", self.close, "Quit daubED.")

    def _build_edit_menu(self) -> None:
        menu = self.menuBar().addMenu("&Edit")
        self._add_action(
            menu, "&Undo", "edit-undo", self.undo, "Take back the last edit."
        )
        self._add_action(menu, "&Redo", "edit-redo", self.redo, REDO_TIP)
        self._add_action(
            menu, UNDO_ACROSS_TEXT, "edit-undo-across", self.undo_across, UNDO_ACROSS_TIP
        )
        self._add_action(
            menu, REDO_ACROSS_TEXT, "edit-redo-across", self.redo_across, REDO_ACROSS_TIP
        )
        menu.addSeparator()
        self._add_action(menu, "Cu&t", "edit-cut", self.cut, CUT_TIP)
        self._add_action(menu, "&Copy", "edit-copy", self.copy, COPY_TIP)
        self._add_action(menu, "&Paste", "edit-paste", self.paste, PASTE_TIP)
        self._build_clipboard_history_menu(menu)
        menu.addSeparator()
        self._add_action(
            menu, "Copy &Selection", "edit-copy-selection", self.copy_selection,
            COPY_SELECTION_TIP,
        )
        self._add_action(
            menu, "P&aste Selection", "edit-paste-selection", self.paste_selection,
            PASTE_SELECTION_TIP,
        )
        menu.addSeparator()
        self._add_action(
            menu, "&Erase Selection", "edit-erase-selection", self.erase_selection,
            ERASE_SELECTION_TIP,
        )
        menu.addSeparator()
        # Through their own slots, not `select_all`/`deselect`, so that only
        # these two commands record into a macro, never Escape or Commit.
        self._add_action(
            menu, "Select &All", "edit-select-all", self._select_all_command,
            "Select the whole image.",
        )
        self._add_action(
            menu, "&Deselect", "edit-deselect", self._deselect_command,
            "Clear the selection, so edits apply to the whole layer again.",
        )
        self._add_action(
            menu, "&Invert Selection", "edit-invert-selection",
            self._invert_selection_command, INVERT_SELECTION_TIP,
        )
        self._add_action(
            menu, "Select by &Colour...", "edit-select-colour",
            self._select_colour_command, SELECT_COLOUR_TIP,
        )
        self._add_action(
            menu, "Select Palette &Range...", "edit-select-palette-range",
            self._select_palette_range_command, SELECT_PALETTE_RANGE_TIP,
        )
        self._add_action(
            menu, "&Feather Selection...", "edit-feather-selection",
            self.feather_selection, FEATHER_SELECTION_TIP,
        )
        self._add_action(
            menu, "Co&mmit and Deselect", "edit-commit", self.commit_or_deselect,
            "Land the active tool's content, then clear the selection unless "
            "the tool says drawing inside one is not finished with it.",
        )
        self._add_action(
            menu, "Place Te&xt", "edit-place-text", self.place_text, PLACE_TEXT_TIP,
        )
        menu.addSeparator()
        self._add_action(
            menu, "&Preferences...", "edit-preferences", self.show_preferences,
            "Change new-image, canvas and tool defaults, the window's look, and key bindings.",
        )

    def _build_view_menu(self) -> None:
        menu = self.menuBar().addMenu("&View")
        self._add_action(
            menu, "Zoom &In", "view-zoom-in", self.canvas.zoom_in,
            "Zoom in one step.",
        )
        self._add_action(
            menu, "Zoom &Out", "view-zoom-out", self.canvas.zoom_out,
            "Zoom out one step.",
        )
        self._add_action(
            menu, "&Actual Size", "view-zoom-actual", self.canvas.zoom_actual,
            "Show the image at one image pixel per screen pixel.",
        )
        self._add_action(
            menu, "&Fit to Window", "view-zoom-fit", self.canvas.zoom_fit,
            "Zoom so the whole image is visible.",
        )
        self._add_action(
            menu, "&Zoom To...", "view-zoom-to", self.zoom_to_dialog,
            "Type or pick an exact zoom level.",
        )
        self._add_action(
            menu, "C&entre Image", "view-centre", self.canvas.center_on_image,
            "Centre the image in the canvas without changing the zoom.",
        )
        menu.addSeparator()

        # Built by hand rather than through `_add_action` because it is
        # checkable and carries the canvas's state, but it still takes its
        # binding from the registry like everything else.
        grid_action = QAction("Pixel &Grid", self, checkable=True)
        grid_action.setChecked(self.canvas.grid_enabled)
        grid_action.setStatusTip(
            "Rule a grid between image pixels when zoomed in far enough."
        )
        grid_action.toggled.connect(self.canvas.set_grid_enabled)
        menu.addAction(grid_action)
        self._grid_action = grid_action
        self._actions["view-grid"] = grid_action
        self._apply_keybind_to(grid_action, "view-grid")

        # Hand-built like Pixel Grid, text-only since it is not on the toolbar.
        # Persisted, unlike the grid: rulers are a layout choice.
        rulers_action = QAction("&Rulers", self, checkable=True)
        rulers_action.setStatusTip(
            "Show image-pixel rulers along the top and left of the canvas."
        )
        rulers_action.setChecked(self.show_rulers)
        self.canvas.set_rulers_enabled(self.show_rulers)
        rulers_action.toggled.connect(self.set_show_rulers)
        menu.addAction(rulers_action)
        self._rulers_action = rulers_action
        self._actions["view-rulers"] = rulers_action
        self._apply_keybind_to(rulers_action, "view-rulers")

        # No registry row or shortcut, like Colour Readout. The same actions
        # are the rulers' right-click menu, so the two cannot disagree.
        steps_menu = _add_submenu(
            menu, "Ruler &Steps", "Which numbers the rulers count in."
        )
        steps_group = QActionGroup(self)
        steps_group.setExclusive(True)
        stored_steps = (
            DEFAULT_RULER_STEPS if self._settings is None else self._settings.ruler_steps
        )
        self._ruler_step_actions: dict[str, QAction] = {}
        for mode in RULER_STEP_MODES:
            action = QAction(RULER_STEP_LABELS[mode], self, checkable=True)
            action.setStatusTip(RULER_STEP_TIPS[mode])
            action.setChecked(mode == stored_steps)
            action.triggered.connect(
                lambda _checked=False, target=mode: self.set_ruler_steps(target)
            )
            steps_group.addAction(action)
            steps_menu.addAction(action)
            self._ruler_step_actions[mode] = action
        self._ruler_steps_menu = steps_menu
        self.canvas.set_ruler_steps(stored_steps)
        self.canvas.add_ruler_actions(self._ruler_step_actions.values())

        # Hand-built like Rulers and persisted like it: someone drawing for a
        # 320x200 game wants it on every day. The zoom readout says so.
        # The shape lives here rather than in the store, which a window built
        # without one (the test fixture's) still needs.
        self._pixel_aspect_choice = (
            PIXEL_ASPECT_TALL if self._settings is None else self._settings.pixel_aspect_fraction
        )
        aspect_action = QAction("Aspect-Corrected &View", self, checkable=True)
        aspect_action.setStatusTip(
            "Show pixels at the shape picked under Pixel Aspect, as an old game's screen does."
        )
        aspect_action.setChecked(self.aspect_corrected_view)
        self.canvas.set_pixel_aspect(self._pixel_aspect_for(self.aspect_corrected_view))
        aspect_action.toggled.connect(self.set_aspect_corrected_view)
        menu.addAction(aspect_action)
        self._aspect_action = aspect_action
        self._actions["view-pixel-aspect"] = aspect_action
        self._apply_keybind_to(aspect_action, "view-pixel-aspect")
        self._build_pixel_aspect_menu(menu)

        # The grouping submenus are never disabled, even with every item greyed:
        # staying open is what lets each greyed item's status tip say why.
        mirror_menu = _add_submenu(
            menu, "&Mirror", "Repeat what you paint across mirror lines."
        )
        self._mirror_menu = mirror_menu
        tiling_menu = _add_submenu(
            menu,
            "&Tiling",
            "Preview the image as a tile, and make painting wrap at its edges.",
        )
        self._tiling_menu = tiling_menu
        animation_menu = _add_submenu(
            menu,
            "A&nimation",
            "Show one layer as an animation frame, step through frames and play them.",
        )
        self._animation_menu = animation_menu
        palette_display_menu = _add_submenu(
            menu,
            "Palette &Display",
            "Preview palette lighting and cycling, and set the default palette order.",
        )
        self._palette_display_menu = palette_display_menu

        # Window-level like Pixel Grid, off at every launch and never
        # persisted. The canvas holds the state; the tool context reads it.
        for key, label, field, tip in (
            (
                "view-mirror-h",
                "Mirror &Horizontally",
                "horizontal",
                "Repeat what you paint across the vertical mirror line "
                "(the image's centre unless moved).",
            ),
            (
                "view-mirror-v",
                "Mirror V&ertically",
                "vertical",
                "Repeat what you paint across the horizontal mirror line "
                "(the image's centre unless moved).",
            ),
        ):
            self._add_symmetry_action(mirror_menu, key, label, field, tip)
        mirror_menu.addSeparator()
        # Beside the toggles it serves, enabled with any image open: a no-op
        # while centred, rather than a state to keep in sync.
        self._add_action(
            mirror_menu,
            "Centre &Mirror Lines",
            "view-mirror-centre",
            self.centre_mirror_lines,
            "Put both mirror lines back on the image's centre.",
        )

        # One exclusive choice over `Symmetry`'s two tile flags, which stay
        # the model. Text-only: Fusion draws an icon in place of a radio mark.
        # Window-level and never persisted, so every launch starts at None.
        mode_group = QActionGroup(self)
        mode_group.setExclusive(True)
        self._tile_mode_actions: dict[tuple[bool, bool], QAction] = {}
        for key, label, axes, tip in TILE_MODES:
            mode_action = QAction(label, self, checkable=True)
            mode_action.setStatusTip(tip)
            mode_action.setChecked(axes == self._tile_mode())
            mode_action.toggled.connect(
                lambda on, axes=axes: on and self.set_tile_mode(*axes)
            )
            mode_group.addAction(mode_action)
            tiling_menu.addAction(mode_action)
            self._tile_mode_actions[axes] = mode_action
            self._actions[key] = mode_action
            self._apply_keybind_to(mode_action, key)
        tiling_menu.addSeparator()
        # Persisted, default on: the mode turns the copies on, so this only
        # hides them, and a hide meant for good should survive a launch.
        tiling_action = QAction("Show Tile &Copies", self, checkable=True)
        tiling_action.setChecked(self.show_tile_copies)
        self.canvas.set_tiling_enabled(self.show_tile_copies)
        tiling_action.setStatusTip(
            "Show copies of the image beside it along the tiled edges, so a "
            "seam is visible. Painting still wraps with them hidden."
        )
        tiling_action.toggled.connect(self.set_show_tile_copies)
        tiling_menu.addAction(tiling_action)
        self._tiling_action = tiling_action
        self._actions["view-tiling"] = tiling_action
        self._apply_keybind_to(tiling_action, "view-tiling")
        no_overpaint_action = QAction("No &Overpainting", self, checkable=True)
        no_overpaint_action.setChecked(self.tile_no_overpaint)
        self.canvas.set_lattice_enabled(not self.tile_no_overpaint)
        no_overpaint_action.setStatusTip(
            "Tile copies are for viewing only: painting stays on the image and "
            "does not wrap."
        )
        no_overpaint_action.toggled.connect(self.set_tile_no_overpaint)
        tiling_menu.addAction(no_overpaint_action)
        self._no_overpaint_action = no_overpaint_action
        self._actions["view-tile-no-overpaint"] = no_overpaint_action
        self._apply_keybind_to(no_overpaint_action, "view-tile-no-overpaint")
        tiling_menu.addSeparator()
        self._add_action(
            tiling_menu,
            "Tiling &Settings...",
            "view-tile-settings",
            self._tiling_settings_command,
            "Set how far apart tiled copies repeat, how many there are, where they "
            "anchor, and shift each row like brickwork.",
        )

        # Window-level like the toggles above, and not persisted either;
        # opening an animation turns it on.
        frame_view_action = QAction("Frame &View", self, checkable=True)
        frame_view_action.setChecked(self.canvas.frame_view_enabled)
        frame_view_action.setStatusTip(
            "Show the selected layer on its own, as one animation frame."
        )
        frame_view_action.toggled.connect(self._set_frame_view)
        animation_menu.addAction(frame_view_action)
        self._frame_view_action = frame_view_action
        self._actions["view-frames"] = frame_view_action
        self._apply_keybind_to(frame_view_action, "view-frames")

        # The toggle is not persisted, like the grid; the counts, opacity,
        # tint and wrap are, in Preferences. Wears the frame row's onion icon.
        onion_action = QAction("Onion S&kin", self, checkable=True)
        onion_action.setChecked(self.canvas.onion_skin.enabled)
        onion_action.setStatusTip(
            "In Frame View, show the neighbouring frames faintly under this one."
        )
        onion_action.toggled.connect(self._set_onion_enabled)
        animation_menu.addAction(onion_action)
        self._onion_action = onion_action
        self._actions["view-onion-skin"] = onion_action
        self._apply_keybind_to(onion_action, "view-onion-skin")
        animation_menu.addSeparator()

        # The window-level `,` and `.` still reach these inside a submenu.
        self._add_action(
            animation_menu, "&First Frame", "frame-first",
            lambda: self.select_end_frame(last=False),
            "In Frame View, show the first visible frame.",
        )
        self._add_action(
            animation_menu, "P&revious Frame", "frame-prev",
            lambda: self.step_frame(-1),
            "In Frame View, show the frame before this one, wrapping at the start.",
        )
        self._add_action(
            animation_menu, "&Next Frame", "frame-next", lambda: self.step_frame(+1),
            "In Frame View, show the frame after this one, wrapping at the end.",
        )
        self._add_action(
            animation_menu, "&Last Frame", "frame-last",
            lambda: self.select_end_frame(last=True),
            "In Frame View, show the last visible frame.",
        )
        # Wears the frame row's Play icon. `&y` is kept from when this sat in
        # the flat View menu, where P and l were taken.
        play_action = QAction("Pla&y Animation", self, checkable=True)
        play_action.setStatusTip(
            "In Frame View, play the frames in a loop. Click the canvas or "
            "press Escape to stop."
        )
        play_action.toggled.connect(self._set_playing)
        animation_menu.addAction(play_action)
        self._play_action = play_action
        self._actions["frame-play"] = play_action
        self._apply_keybind_to(play_action, "frame-play")
        # Single-shot and re-armed per frame, since each frame has its own delay.
        self._playback_timer = QTimer(self)
        self._playback_timer.setSingleShot(True)
        self._playback_timer.timeout.connect(self._advance_playback)
        #: What the history and document looked like when playback started.
        self._playback_mark: tuple | None = None

        # The Palette Preview dock's two views. Built here, before the dock
        # exists, and handed to it in `_build_panels`, so each menu item and
        # its dock checkbox are one state. The dock enables them; its
        # checkboxes carry no icon.
        from daubed.ui.palette_preview_dock import make_mode_actions

        self._light_preview_action, self._palette_cycle_action = make_mode_actions(self)
        for key, action in (
            ("view-light-preview", self._light_preview_action),
            ("view-palette-cycle", self._palette_cycle_action),
        ):
            action.setEnabled(False)
            palette_display_menu.addAction(action)
            self._actions[key] = action
            self._apply_keybind_to(action, key)
        # Default Palette Order lands after this, in `_add_view_menu_toggles`.
        palette_display_menu.addSeparator()

        # The Panels submenu and the display-mode submenus are appended here
        # once those widgets exist. See `_add_view_menu_toggles`.
        menu.addSeparator()
        self._view_menu = menu

    def _add_symmetry_action(
        self, menu, key: str, label: str, field: str, tip: str
    ) -> None:
        symmetry_action = QAction(label, self, checkable=True)
        symmetry_action.setChecked(getattr(self.canvas.symmetry, field))
        symmetry_action.setStatusTip(tip)
        symmetry_action.toggled.connect(
            lambda on, field=field: self._set_symmetry_flag(field, on)
        )
        menu.addAction(symmetry_action)
        self._actions[key] = symmetry_action
        self._apply_keybind_to(symmetry_action, key)

    def _build_image_menu(self) -> None:
        """Whole-image geometry, and the two colour-kind conversions.

        **The conversions were homeless by design and are now homed here**
        (user's call after testing 5a). They belong with whole-image
        operations, and they are not something you reach for while drawing,
        which is what the panel is for. They are the same `QAction` objects
        that were in the panel, so nothing about the commands changed.
        """
        menu = self.menuBar().addMenu("&Image")
        self._add_action(
            menu, "&Crop to Selection", "image-crop", self.crop_to_selection,
            "Cut the image down to the selected rectangle.",
        )
        self._add_action(
            menu, "&Auto-Crop", "image-trim", self.trim_to_content,
            "Cut the image down to its own non-transparent pixels.",
        )
        self._add_action(
            menu, "&Resize Image...", "image-resize", self._resize_image_command,
            "Resample every layer to a new size.",
        )
        self._add_action(
            menu, "Canvas &Size...", "image-canvas-size", self._canvas_size_command,
            "Change the canvas extent, keeping existing content in place.",
        )
        self._add_action(
            menu, "Offs&et...", "image-offset", self._offset_image_command,
            "Slide the image, wrapping what falls off the edge.",
        )
        menu.addSeparator()
        self._add_action(
            menu, "Flip &Horizontal", "image-flip-h", self.flip_horizontal,
            "Mirror the image left to right.",
        )
        self._add_action(
            menu, "Flip &Vertical", "image-flip-v", self.flip_vertical,
            "Mirror the image top to bottom.",
        )
        menu.addSeparator()
        self._add_action(
            menu, "Rotate 90 Clockwise", "image-rotate-cw", self.rotate_clockwise,
            "Turn the image a quarter turn clockwise.",
        )
        self._add_action(
            menu, "Rotate 90 Anticlockwise", "image-rotate-ccw",
            self.rotate_anticlockwise, "Turn the image a quarter turn anticlockwise.",
        )
        self._add_action(
            menu, "Rotate 180", "image-rotate-180", self.rotate_180,
            "Turn the image upside down.",
        )
        menu.addSeparator()
        self._add_action(
            menu, "Sprite &Offsets...", "image-offsets", self.show_offsets_editor,
            "Set the sprite's origin: the pixel a Doom engine hangs it from.",
        )
        self._add_action(
            menu, "Copy Sprite Offsets", "image-offsets-copy", self.copy_offsets,
            COPY_OFFSETS_TIP,
        )
        self._add_action(
            menu, "Apply Sprite Offsets", "image-offsets-apply",
            self.apply_copied_offsets, APPLY_OFFSETS_TIP,
        )
        self._add_action(
            menu, "A&nimation Properties...", "image-animation-properties",
            self.show_animation_properties, ANIMATION_PROPERTIES_TIP,
        )
        self._add_action(
            menu, "S&lice into Layers...", "image-slice-sheet",
            self.slice_into_layers, SLICE_SHEET_TIP,
        )
        self._add_action(
            menu, "Pac&k into Sheet...", "image-pack-sheet",
            self.pack_into_sheet, PACK_SHEET_TIP,
        )
        self._add_action(
            menu, "Make &Brightmap...", "image-make-brightmap", self.make_brightmap,
            "Make a separate greyscale GZDoom brightmap from indices, brightness or a selection.",
        )
        self._add_action(
            menu, "Image S&tatistics...", "image-statistics",
            self.show_image_statistics, IMAGE_STATISTICS_TIP,
        )
        # No mnemonic: every letter of its name is taken in this menu.
        self._add_action(
            menu, "Sprite Check...", "image-sprite-check",
            self.show_sprite_check, SPRITE_CHECK_TIP,
        )
        self._add_action(
            menu, "Color Prof&ile...", "image-color-profile",
            self.show_color_profile, COLOR_PROFILE_TIP,
        )
        menu.addSeparator()
        self._add_action(
            menu, "&Flatten Image", "image-flatten", self.flatten_image,
            "Merge every layer into one, exactly as the image looks now. "
            "Hidden layers are dropped.",
        )
        menu.addSeparator()
        for key in IMAGE_MENU_PALETTE_ACTIONS:
            menu.addAction(self._actions[key])
        # Hand-built like `view-grid` because it is checkable, but connected
        # to `triggered`, not `toggled`: the tick is re-synced from the model
        # on every document switch, and `toggled` fires on a programmatic
        # `setChecked` too, so a sync would call the handler. `triggered(bool)`
        # on a checkable action carries the new state and fires only for the
        # user, which needs no reentrancy guard. No mnemonic, matching the two
        # conversions immediately above it.
        writeback_action = QAction("Save Back as Indexed", self, checkable=True)
        writeback_action.setStatusTip(
            "Write this truecolour view of an indexed file back into its own "
            "palette when it is saved."
        )
        writeback_action.triggered.connect(self.set_save_back_as_indexed)
        menu.addAction(writeback_action)
        self._actions["palette-save-as-indexed"] = writeback_action
        self._apply_keybind_to(writeback_action, "palette-save-as-indexed")
        # `_add_action` directly, not `PALETTE_ACTIONS`: that tuple and its
        # host lists are a re-homing seam for commands whose home was still
        # undecided, and this one just was. Adding to it would buy mobility
        # nothing here needs, at the cost of a fourth host tuple and an edit
        # to `test_every_palette_command_has_exactly_one_host`.
        palette_menu = _add_submenu(
            menu, "&Palette",
            "Load, save, recolour or reorder this image's palette.",
        )
        self._add_action(
            palette_menu, "&Load Palette...", "palette-load", self.load_palette,
            "Load a palette from a file: attach it, keeping every index, or "
            "remap every pixel to its nearest colour.",
        )
        self._add_action(
            palette_menu, "Save Palette &As...", "palette-save",
            self.save_palette_as,
            "Export this image's palette to a palette file. The image is "
            "unchanged.",
        )
        self._add_action(
            palette_menu, "&Recolour Entries...", "palette-recolour-many",
            self.recolour_palette_entries,
            "Change the colour of every marked palette entry at once.",
        )
        palette_menu.addSeparator()
        # Flat items rather than a nested `Sort Palette >`: the registry label
        # and the action's own text are pinned equal, so a nested item would
        # carry "By Hue" into the keybind editor with nothing saying what it
        # sorts.
        self._add_action(
            palette_menu, "Sort by &Hue", "palette-sort-hue",
            self.sort_palette_by_hue,
            "Reorder the palette by hue and renumber every pixel to match. "
            "The image is unchanged; the file's index order is not.",
        )
        self._add_action(
            palette_menu, "Sort by Lu&minance", "palette-sort-luminance",
            self.sort_palette_by_luminance,
            "Reorder the palette by brightness and renumber every pixel to "
            "match. The image is unchanged; the file's index order is not.",
        )
        self._add_action(
            palette_menu, "Sort by &Saturation", "palette-sort-saturation",
            self.sort_palette_by_saturation,
            "Reorder the palette by saturation and renumber every pixel to "
            "match. The image is unchanged; the file's index order is not.",
        )
        self._add_action(
            palette_menu, "Sort by &Current View Order", "palette-sort-view",
            self.sort_palette_by_view_order,
            "Make the order the Palette panel is showing the file's real "
            "order, renumbering every pixel to match. The image is unchanged; "
            "the file's index order is not.",
        )

    def _build_layers_menu(self) -> None:
        from daubed.ui.layers_panel import (
            DELETE_TIP,
            GROUP_TIP,
            MERGE_SELECTED_ONE_TIP,
            MERGE_TIP,
            UNGROUP_TIP,
        )

        menu = self.menuBar().addMenu("&Layers")
        self._add_action(
            menu, "Toggle Layer &Visibility", "layer-visibility",
            self.toggle_layer_visibility, "Show or hide the selected layers.",
        )
        self._add_action(
            menu, "Toggle Layer &Lock", "layer-lock", self.toggle_layer_lock,
            "Stop tools from changing the selected layers, or allow it again.",
        )
        self._add_action(
            menu, "&Rename Layer...", "layer-rename", self.rename_layer,
            "Give the active layer or layer group a new name.",
        )
        menu.addSeparator()
        self._add_action(
            menu, "Raise Layer", "layer-raise", self.raise_layer,
            "Move the selected layers one place up the stack.",
        )
        self._add_action(
            menu, "Lower Layer", "layer-lower", self.lower_layer,
            "Move the selected layers one place down the stack.",
        )
        self._add_action(
            menu, "Move Layer to Top", "layer-move-top", self.move_layer_to_top,
            "Move the selected layers to the top of the stack.",
        )
        self._add_action(
            menu, "Move Layer to Bottom", "layer-move-bottom",
            self.move_layer_to_bottom,
            "Move the selected layers to the bottom of the stack.",
        )
        menu.addSeparator()
        for command_id, label, which, tip in (
            ("layer-select-above", "Select Layer Above", "above",
             "Make the layer above the selected one active, stopping at the top."),
            ("layer-select-below", "Select Layer Below", "below",
             "Make the layer below the selected one active, stopping at the bottom."),
            ("layer-select-top", "Select Top Layer", "top",
             "Make the top layer of the stack active."),
            ("layer-select-bottom", "Select Bottom Layer", "bottom",
             "Make the bottom layer of the stack active."),
        ):
            self._add_action(
                menu, label, command_id,
                lambda _checked=False, which=which: self.select_layer_command(which),
                tip,
            )
        menu.addSeparator()
        self._add_action(
            menu, "&Add Layer", "layer-add", self.add_layer, ADD_LAYER_TIP
        )
        self._add_action(
            menu, "Du&plicate Layer", "layer-duplicate", self.duplicate_layer,
            "Copy each selected layer, contents and all, directly above itself.",
        )
        self._add_action(
            menu, "&Delete Layer", "layer-delete", self.delete_layer,
            DELETE_TIP,
        )
        self._add_action(menu, "&Group Layers", "layer-group",
                         lambda: self.layers_panel.group_selected(), GROUP_TIP)
        self._add_action(menu, "&Ungroup Layers", "layer-ungroup",
                         lambda: self.layers_panel.ungroup_active(), UNGROUP_TIP)
        menu.addSeparator()
        self._add_action(
            menu, "&Merge Layer Down", "layer-merge", self.merge_layer_down,
            MERGE_TIP,
        )
        self._add_action(
            menu, "Merge Selec&ted Layers", "layer-merge-selected",
            self.merge_selected_layers, MERGE_SELECTED_ONE_TIP,
        )
        self._add_action(
            menu, "Alpha from Layer...", "layer-alpha-from-layer",
            self.alpha_from_layer, ALPHA_FROM_LAYER_TIP,
        )
        menu.addSeparator()
        tips = LAYER_GEOMETRY_TIPS
        self._add_action(
            menu, "Flip Layer &Horizontal", "layer-flip-h",
            self.flip_layer_horizontal, tips["layer-flip-h"],
        )
        self._add_action(
            menu, "Flip Layer V&ertical", "layer-flip-v",
            self.flip_layer_vertical, tips["layer-flip-v"],
        )
        menu.addSeparator()
        self._add_action(
            menu, "Rotate Layer 90 Clockwise", "layer-rotate-cw",
            self.rotate_layer_clockwise, tips["layer-rotate-cw"],
        )
        self._add_action(
            menu, "Rotate Layer 90 Anticlockwise", "layer-rotate-ccw",
            self.rotate_layer_anticlockwise, tips["layer-rotate-ccw"],
        )
        self._add_action(
            menu, "Rotate Layer 180", "layer-rotate-180",
            self.rotate_layer_180, tips["layer-rotate-180"],
        )
        self._add_action(
            menu, "&Offset Layer...", "layer-offset",
            self._offset_layer_command, tips["layer-offset"],
        )
        menu.addSeparator()
        self._add_action(
            menu, "&Import from File...", "layer-import", self.import_layers,
            IMPORT_LAYERS_TIP,
        )
        self._add_action(
            menu, "Import &Sprite Sheet...", "layer-import-sheet",
            self.import_sprite_sheet, IMPORT_SHEET_TIP,
        )
        for text in UNBUILT_LAYER_ACTIONS:
            self._add_unbuilt(menu, text, UNBUILT_LAYER_REASON)

    def _build_window_menu(self) -> None:
        """Named document groups: build them, manage them, and open or close
        one as a unit.

        This menu manages named groups, which are separate from the File
        menu's commands over the current selection or all open images.

        **Add Image to Group carries no registry row of its own**, the same
        as Open Recent: every group name is a menu item generated on
        `aboutToShow`, plus a trailing "New Group..." entry that reaches the
        same command `window-group-new` does. A dynamic list of group names
        cannot be a fixed set of keybind rows.
        """
        menu = self.menuBar().addMenu("&Window")
        self._add_action(
            menu, "New &Group...", "window-group-new", self._new_group_command,
            "Start a new named group containing the selected images.",
        )
        menu.addSeparator()
        self._add_group_menu = _add_submenu(
            menu, "&Add Image to Group",
            "Put the selected images in an existing group, or start a new one.",
        )
        self._add_group_menu.aboutToShow.connect(self._rebuild_add_group_menu)
        self._rebuild_add_group_menu()
        self._add_action(
            menu, "&Remove Image from Group", "window-group-remove-image",
            self._remove_from_group_command,
            "Take the selected images out of their groups, without closing them.",
        )
        menu.addSeparator()
        self._add_action(
            menu, "Re&name Group...", "window-group-rename",
            self._rename_group_command, "Give the open image's group a new name.",
        )
        self._add_action(
            menu, "&Delete Group", "window-group-delete", self._delete_group_command,
            "Forget the grouping. Does not close or delete any file.",
        )
        menu.addSeparator()
        self._open_group_menu = _add_submenu(
            menu, "&Open Group", "Open every closed member of a group at once."
        )
        self._open_group_menu.aboutToShow.connect(self._rebuild_open_group_menu)
        self._rebuild_open_group_menu()
        self._add_action(
            menu, "&Close Group", "window-group-close", self._close_group_command,
            "Close every open image in the open image's group, asking once "
            "if any of them have unsaved changes.",
        )
        self._add_action(
            menu, "Co&llapse Group", "window-group-collapse",
            self._collapse_group_command,
            "Hide the open image's group behind one chip in the strip, or show "
            "it again. Its members stay open; this only changes what the strip shows.",
        )
        menu.addSeparator()
        self._add_action(
            menu, "Deselect Other &Images", "window-deselect-images",
            self._collapse_image_selection,
            "Keep only the active image selected in the strip.",
        )
        self._window_menu = menu

    def _rebuild_add_group_menu(self) -> None:
        """Repopulate from the live model, mirroring `_rebuild_recent_menu`.

        Rebuilt on every open of the submenu rather than kept in sync by
        hand: a group can be renamed, deleted or gain a member from another
        window action between two opens of this one.
        """
        self._fill_add_group_menu(self._add_group_menu, self._window_group_paths())

    def _fill_add_group_menu(
        self, menu, paths: list[Path | None], subject: str = "the open image"
    ) -> None:
        """Offer groups that can take at least one of the targeted paths."""
        menu.clear()
        titled = self._titled_group_paths(paths)
        if not titled:
            empty = menu.addAction("No open image to add")
            empty.setEnabled(False)
            empty.setStatusTip(
                "Open or save the image first: an image with no path has "
                "nothing for a group to remember."
            )
            return
        if len(paths) > 1:
            subject = f"the {len(paths)} selected images"
        for name in self.document_groups.names():
            action = menu.addAction(name)
            action.setMenuRole(QAction.NoRole)
            if all(path in self.document_groups[name].paths for path in titled):
                action.setEnabled(False)
                action.setStatusTip(
                    f'All named targets are already in "{name}".' if len(paths) > 1
                    else f'{subject.capitalize()} is already in "{name}".'
                )
            else:
                action.setStatusTip(f'Put {subject} in "{name}".')
                action.triggered.connect(
                    lambda _checked=False, target=name: self._add_to_group(
                        target, paths
                    )
                )
        if self.document_groups.names():
            menu.addSeparator()
        new_group_action = menu.addAction(
            f"New Group from {len(paths)} Selected Images..." if len(paths) > 1 else "New Group..."
        )
        new_group_action.setMenuRole(QAction.NoRole)
        new_group_action.setStatusTip(f"Start a new group containing {subject}.")
        new_group_action.triggered.connect(
            lambda _checked=False: self._new_group(paths)
        )

    def _prompt_for_group_name(self, title: str, label: str, initial: str = "") -> str | None:
        """A name from `QInputDialog`, trimmed, or `None` on Cancel or blank.

        Shared by New Group and Rename Group so the two cannot disagree
        about what counts as a usable name.
        """
        name, ok = QInputDialog.getText(self, title, label, text=initial)
        name = name.strip()
        if not ok or not name:
            return None
        return name

    # ------------------------------------------------------------------
    # Window commands target the selection; a thumbnail menu supplies its
    # own explicit targets so right-click never has to activate the image.
    # ------------------------------------------------------------------

    def _window_group_paths(self) -> list[Path | None]:
        return [entry.path for entry in self._docset.selection()]

    @staticmethod
    def _titled_group_paths(paths: list[Path | None]) -> list[Path]:
        # Membership follows the file, so two open copies contribute one path.
        return list(dict.fromkeys(path.resolve() for path in paths if path is not None))

    def _new_group_command(self) -> None:
        self._new_group(self._window_group_paths())

    def _new_group(self, paths: list[Path | None]) -> None:
        titled = self._titled_group_paths(paths)
        if not titled:
            return
        name = self._prompt_for_group_name("New Group", "Group name:")
        if name is None:
            return
        if self.document_groups[name] is not None:
            QMessageBox.warning(
                self, "Name already used", f'A group named "{name}" already exists.'
            )
            return
        self.document_groups.add(name)
        self._assign_group_paths(name, titled)
        message = f'Created group "{name}"'
        if len(paths) > 1:
            message += f" with {_plural(len(titled), 'image')}"
        self._report_group_paths(message, paths)

    def _add_to_group_command(self, name: str) -> None:
        self._add_to_group(name, self._window_group_paths())

    def _add_to_group(self, name: str, paths: list[Path | None]) -> None:
        group = self.document_groups[name]
        if group is None:
            return
        titled = [path for path in self._titled_group_paths(paths) if path not in group.paths]
        if not titled:
            return
        self._assign_group_paths(name, titled)
        what = f" {_plural(len(titled), 'image')}" if len(paths) > 1 else ""
        self._report_group_paths(f'Added{what} to group "{name}"', paths)

    def _assign_group_paths(self, name: str, paths: list[Path]) -> None:
        for path in paths:
            self.document_groups.assign(name, path)
        self._reorder_group_contiguous(name)

    def _report_group_paths(self, message: str, paths: list[Path | None]) -> None:
        self._save_document_groups()
        self._refresh_document_strip()
        self._update_document_actions()
        if skipped := paths.count(None):
            message += f"; {_plural(skipped, 'untitled image')} skipped"
        self._show_status_message(message, 4000)

    def _remove_from_group_command(self) -> None:
        self._remove_from_group(self._window_group_paths())

    def _remove_from_group(self, paths: list[Path | None]) -> None:
        members = [
            (path, group) for path in self._titled_group_paths(paths)
            if (group := self._group_for(path)) is not None
        ]
        if not members:
            return
        for path, _ in members:
            self.document_groups.unassign(path)
        message = (
            f"Removed {_plural(len(members), 'image')} from groups" if len(paths) > 1
            else f'Removed from group "{members[0][1].name}"'
        )
        self._report_group_paths(message, paths)

    def _rename_group_command(self) -> None:
        self._rename_group(self._path)

    def _rename_group(self, path: Path | None) -> None:
        group = self._group_for(path)
        if group is not None:
            self.rename_group(group.name)

    def rename_group(self, name: str) -> None:
        """Rename group `name`, asking for the new one. The one funnel.

        Name-taking rather than path-taking because a chip's right-click menu
        has no entry behind it at all: a fully-closed group is reachable from
        nowhere else in the strip, and its name is the only thing it stands
        for.
        """
        group = self.document_groups[name]
        if group is None:
            return
        new_name = self._prompt_for_group_name(
            "Rename Group", "New name:", initial=group.name
        )
        if new_name is None or new_name == group.name:
            return
        if self.document_groups[new_name] is not None:
            QMessageBox.warning(
                self, "Name already used",
                f'A group named "{new_name}" already exists.',
            )
            return
        self.document_groups.rename(group.name, new_name)
        self._save_document_groups()
        self._refresh_document_strip()
        self._update_document_actions()
        self._show_status_message(f'Renamed to "{new_name}"', 4000)

    def _delete_group_command(self) -> None:
        self._delete_group(self._path)

    def _delete_group(self, path: Path | None) -> None:
        group = self._group_for(path)
        if group is not None:
            self.delete_group(group.name)

    def delete_group(self, name: str) -> None:
        """Forget the grouping. Closes and deletes nothing. The one funnel,
        name-taking for the same reason `rename_group` is."""
        if self.document_groups[name] is None:
            return
        self.document_groups.remove(name)
        self._save_document_groups()
        self._refresh_document_strip()
        self._update_document_actions()
        self._show_status_message(f'Deleted group "{name}"', 4000)

    def _group_for(self, path: Path | None) -> DocumentGroup | None:
        """The group `path` belongs to, with `None` for an untitled entry.

        Untitled and ungrouped answer the same way here deliberately: every
        caller does the same thing with both, and a path-less entry cannot be
        in a group to begin with.
        """
        if path is None:
            return None
        return self.document_groups.group_for_path(path)

    def _group_state(self, path: Path | None) -> tuple[bool, bool]:
        """`(can_group, in_group)` for `path`: may it join a group at all, and
        is it already in one.

        The two predicates the strip menu's enablement is built from, and they
        are **not** the same one: Add Image to Group is enabled precisely when
        the entry is *not* in a group, the opposite of the other five group
        items. Getting them backwards greys the item a user in that state
        actually reaches for.
        """
        can_group = path is not None
        in_group = can_group and self._group_for(path) is not None
        return can_group, in_group

    def _reorder_group_contiguous(self, name: str) -> None:
        """Pull every currently-open member of group `name` into one
        contiguous run in `self._docset`, so the strip can bracket the group
        with one pair of dividers.

        Uses `DocumentSet.move` (already shipped and tested headless) rather
        than rebuilding the set. **Indices are re-read from `uid` before every
        move**, never captured once up front: `move` shifts every index
        between the source and destination by one, so a list of indices
        gathered before the loop starts is stale by the second iteration.

        Closed members contribute nothing: only an open entry has an index
        to move at all, so a partially-open group is pulled together exactly
        as far as its open members allow.
        """
        group = self.document_groups[name]
        if group is None:
            return
        member_paths = set(group.paths)
        member_uids = [
            entry.uid
            for entry in self._docset
            if entry.path is not None and Path(entry.path).resolve() in member_paths
        ]
        if len(member_uids) < 2:
            return
        target = min(
            index
            for index, entry in enumerate(self._docset)
            if entry.uid in member_uids
        )
        for uid in member_uids:
            current_index = next(
                index for index, entry in enumerate(self._docset) if entry.uid == uid
            )
            if current_index != target:
                self._docset.move(current_index, target)
            target += 1

    def _update_window_group_actions(self) -> None:
        """Membership commands follow the selection; named-group commands do not."""
        paths = self._window_group_paths()
        count = len(paths)
        if action := self._actions.get("window-group-new"):
            self._gate(
                "window-group-new",
                any(path is not None for path in paths),
                "Save the selected images first: a group lists saved files."
                if count > 1
                else "Save the image first: a group lists saved files.",
            )
            action.setText(
                f"New &Group from {count} Selected Images..." if count > 1 else "New &Group..."
            )
        self._add_group_menu.setTitle(
            f"&Add {count} Selected Images to Group" if count > 1 else "&Add Image to Group"
        )
        if action := self._actions.get("window-group-remove-image"):
            self._gate(
                "window-group-remove-image",
                any(self._group_for(path) is not None for path in paths),
                "No selected image is in a group.",
            )
            action.setText(
                f"&Remove {count} Selected Images from Groups" if count > 1
                else "&Remove Image from Group"
            )
        in_group = self._group_for(self._path) is not None
        for key in (
            "window-group-rename",
            "window-group-delete",
            "window-group-close",
            "window-group-collapse",
        ):
            self._gate(key, in_group, NOT_IN_GROUP)

    def _rebuild_open_group_menu(self) -> None:
        """Repopulate from the live model, mirroring `_rebuild_add_group_menu`.

        **Lists any group with at least one unopened member**, not only
        fully-closed ones, with the count of what would open in the item
        text ("Imps (2)"). Listing only fully-closed groups would make a
        group whose last two thumbnails were closed with the strip's own
        close-x permanently unreachable from here, which is exactly the
        property the derived-membership model in `core/document_groups.py`
        was chosen to give.
        """
        self._open_group_menu.clear()
        any_listed = False
        for group in self.document_groups:
            unopened = self._unopened_members(group)
            if not unopened:
                continue
            any_listed = True
            action = self._open_group_menu.addAction(f"{group.name} ({len(unopened)})")
            action.setStatusTip(
                f'Open the {len(unopened)} closed image(s) in "{group.name}".'
            )
            action.triggered.connect(
                lambda _checked=False, target=group.name: self.open_group(target)
            )
        if not any_listed:
            empty = self._open_group_menu.addAction("No groups to open")
            empty.setEnabled(False)
            empty.setStatusTip(
                "Every group is already fully open, or no group exists yet."
            )

    def _unopened_members(self, group: DocumentGroup) -> list[Path]:
        """The group's members with no open entry behind them.

        The one predicate deciding both what the Open Group submenu lists and
        whether a chip's own Open Group item is enabled. A chip also appears
        for a collapsed group that is *fully* open, where an ungated Open
        Group would be a live item that does nothing.
        """
        open_paths = {
            Path(entry.path).resolve()
            for entry in self._docset
            if entry.path is not None
        }
        return [path for path in group.paths if path not in open_paths]

    def _close_group_command(self) -> None:
        self._close_group_of(self._path)

    def _close_group_of(self, path: Path | None) -> None:
        # Named `_close_group_of` rather than `_close_group`: an underscore
        # would be the only thing separating it from the public
        # `close_group(name)` while the two take different things entirely.
        group = self._group_for(path)
        if group is not None:
            self.close_group(group.name)

    def _collapse_group_command(self) -> None:
        self._collapse_group(self._path)

    def _collapse_group(self, path: Path | None) -> None:
        group = self._group_for(path)
        if group is not None:
            self.toggle_group_collapsed(group.name)

    # ------------------------------------------------------------------
    # The strip's right-click menus
    #
    # Built fresh per popup, with fresh `QAction`s, rather than reusing the
    # window's own `self._actions`: those are bound to the *active* document,
    # which is the one thing these menus must not be about. Two consequences
    # follow from building actions late, and both are easy to miss.
    #
    # **`QAction.NoRole` is set explicitly.** The window's own role sweep is a
    # one-shot pass at build time, so an action created afterwards would keep
    # Qt's text-matching default and could start relocating itself into the
    # macOS application menu on the strength of its label alone.
    #
    # **No keybind-registry rows, and therefore no shortcuts.** The same
    # exemption Add Image to Group and Open Recent already take: an item
    # aimed at *the entry under the cursor* has no meaning outside the
    # gesture that produced it, so it cannot be a fixed keybind row. The
    # declare-shortcuts-in-the-registry rule is about `_add_action`, which
    # none of this goes through.
    #
    # Building is kept separate from popping so a test can obtain the menu
    # without showing it: an unshown menu is inert, while an `exec_` under a
    # headless platform is not something a test can answer.
    # ------------------------------------------------------------------

    def _menu_action(
        self, menu: QMenu, text: str, slot, status_tip: str, enabled: bool = True
    ) -> QAction:
        action = QAction(text, menu)
        action.setMenuRole(QAction.NoRole)
        action.setStatusTip(status_tip)
        action.setEnabled(enabled)
        action.triggered.connect(lambda _checked=False: slot())
        menu.addAction(action)
        return action

    def _entry_for_uid(self, uid: int) -> OpenDocument:
        """The open entry carrying `uid`.

        Every strip menu addresses its entry this way rather than by index,
        and re-resolves at the moment an item fires rather than when the menu
        was built: the group commands reorder the set, so an index captured at
        popup time can name a different document by the time it is used.
        """
        return next(entry for entry in self._docset if entry.uid == uid)

    def _show_document_menu(self, uid: int, global_pos) -> None:
        menu = self._build_document_menu(uid)
        menu.exec_(global_pos)
        menu.deleteLater()

    def _build_document_menu(self, uid: int) -> QMenu:
        """The menu for a right click on a thumbnail.

        Right-clicking does not activate. Only the counted commands target
        the selection, and only if it includes the clicked image.
        """
        entry = self._entry_for_uid(uid)
        path = entry.path
        can_group, in_group = self._group_state(path)
        selection = self._docset.selection()
        multi = len(selection) > 1 and any(item.uid == uid for item in selection)
        count = len(selection)
        paths = [item.path for item in selection] if multi else [path]
        menu = QMenu(self)

        self._menu_action(
            menu, "Save", lambda: self._save_entry(uid),
            "Write this image back to the file it came from.",
        )
        self._menu_action(
            menu, "Save As...", lambda: self._save_entry_as(uid),
            "Write this image to a name you pick.",
        )
        menu.addSeparator()

        add_menu = _add_submenu(
            menu, f"Add {count} Selected Images to Group" if multi else "Add Image to Group",
            "Put the selected images in an existing group, or start a new one." if multi
            else "Put this image in an existing group, or start a new one.",
        )
        # `can_group`, not `in_group` like the five below it: an entry already
        # in a group can still be moved to another, and the submenu greys that
        # one group rather than the whole list.
        add_menu.setEnabled(any(target is not None for target in paths))
        self._fill_add_group_menu(add_menu, paths, subject="this image")
        self._menu_action(
            menu,
            f"Remove {count} Selected Images from Groups" if multi else "Remove Image from Group",
            lambda: self._remove_from_group(paths),
            "Take selected images out of their groups, without closing them."
            if multi
            else "Take this image out of its group, without closing it.",
            enabled=any(self._group_for(target) is not None for target in paths),
        )
        self._menu_action(
            menu, "Rename Group...", lambda: self._rename_group(path),
            "Give this image's group a new name.", enabled=in_group,
        )
        self._menu_action(
            menu, "Delete Group", lambda: self._delete_group(path),
            "Forget the grouping. Does not close or delete any file.",
            enabled=in_group,
        )
        self._menu_action(
            menu, "Close Group", lambda: self._close_group_of(path),
            "Close every open image in this image's group.", enabled=in_group,
        )
        self._menu_action(
            menu, "Collapse Group", lambda: self._collapse_group(path),
            "Hide this image's group behind one chip in the strip.",
            enabled=in_group,
        )
        menu.addSeparator()

        self._menu_action(
            menu, "Copy Path", lambda: self._copy_entry_path(uid),
            "Put this image's full path on the clipboard.", enabled=can_group,
        )
        self._menu_action(
            menu, "Open Containing Folder",
            lambda: self._open_containing_folder(uid),
            "Show this image's folder in the desktop's file manager.",
            enabled=can_group,
        )
        menu.addSeparator()

        self._menu_action(
            menu, "Close", lambda: self._close_entry(uid),
            "Close this image, asking first if it has unsaved changes.",
        )
        if multi:
            uids = {item.uid for item in selection}
            self._menu_action(
                menu, f"Close {len(selection)} Selected Images",
                lambda: self._close_selected_entries(uids),
                "Close the selected images, asking once about unsaved changes.",
            )
        return menu

    def _show_group_menu(self, name: str, global_pos) -> None:
        menu = self._build_group_menu(name)
        menu.exec_(global_pos)
        menu.deleteLater()

    def _build_group_menu(self, name: str) -> QMenu:
        """The menu for a right click on a group chip.

        The group's name is all a chip stands for: a fully-closed group has no
        loaded document behind it at all, which is also why this is the only
        place such a group is reachable from in the strip.
        """
        group = self.document_groups[name]
        menu = QMenu(self)

        self._menu_action(
            menu, "Open Group", lambda: self.open_group(name),
            f'Open every closed image in "{name}".',
            # A chip also appears for a collapsed group that is fully open,
            # where an ungated Open Group would be live and do nothing.
            enabled=bool(self._unopened_members(group)),
        )
        expanded = "Expand Group" if group.collapsed else "Collapse Group"
        self._menu_action(
            menu, expanded, lambda: self.toggle_group_collapsed(name),
            "Change whether the strip shows this group's members or one chip.",
        )
        menu.addSeparator()
        self._menu_action(
            menu, "Rename Group...", lambda: self.rename_group(name),
            "Give this group a new name.",
        )
        self._menu_action(
            menu, "Delete Group", lambda: self.delete_group(name),
            "Forget the grouping. Does not close or delete any file.",
        )
        menu.addSeparator()
        self._menu_action(
            menu, "Close Group", lambda: self.close_group(name),
            "Close every open image in this group.",
        )
        return menu

    def _close_entry(self, uid: int) -> None:
        self.close_document(self._docset.index_of(self._entry_for_uid(uid)))

    def _save_entry(self, uid: int) -> bool:
        return self._with_entry_active(self._entry_for_uid(uid), self.save_file)

    def _save_entry_as(self, uid: int) -> bool:
        return self._with_entry_active(self._entry_for_uid(uid), self.save_file_as)

    @_holds_addon_feed
    def _with_entry_active(self, entry: OpenDocument, fn):
        """Run `fn` with `entry` active, then put the original entry back.

        Saving reads `self._document` and `self._path`, both properties over
        the *active* entry, so saving a non-active one means switching to it
        first. Reusing that sandwich rather than building an index-taking save
        path is what stops a second save path drifting from the first: the loss
        prompts, the atomic write and the format option dialogs all come along
        unchanged.

        **The commit is inside the sandwich, not assumed to have happened
        upstream.** `save_file` has no commit reach of its own, and the
        activation above is a no-op exactly when the clicked entry is already
        the active one, which is the only entry a tool can be live on. So the
        one case that can hold a floating Move or Paste piece is precisely the
        case the activation does nothing for.

        The original is held as an `OpenDocument`, never as an index: an index
        would be renumbered by anything that removed an entry. There is no
        membership guard because nothing on the Save or Save As path removes
        one; **a later caller that can must add the guard and a test that
        reaches it**, since `index_of` raises rather than returning -1.
        """
        original = self._docset.active
        with self._entry_sandwich():
            self.activate_document(self._docset.index_of(entry))
            self.canvas.commit_tool()
            result = fn()
            self.activate_document(self._docset.index_of(original))
        return result

    @contextlib.contextmanager
    def _entry_sandwich(self):
        """Suspend `activate_document`'s selection clear for a caller that
        switches away only to come back, so saving an unselected image from
        its strip menu does not drop the strip's multi-selection."""
        self._entry_sandwich_depth += 1
        try:
            yield
        finally:
            self._entry_sandwich_depth -= 1

    def _copy_entry_path(self, uid: int) -> None:
        path = self._entry_for_uid(uid).path
        QApplication.clipboard().setText(str(path))
        self._show_status_message(f"Copied {path}", 4000)

    def _open_containing_folder(self, uid: int) -> None:
        """Open the *folder*, never the file itself.

        Opening the file hands it to whatever the desktop has registered for
        the extension, which for an image is very often a different editor.
        """
        folder = Path(self._entry_for_uid(uid).path).parent
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        self._show_status_message(f"Opened {folder}", 4000)

    def toggle_group_collapsed(self, name: str) -> None:
        """Flip whether the strip shows group `name` expanded or as one chip.

        A pure view flag: no document opens or closes, so this is a strip
        refresh plus a persisted bool, not a document-lifecycle method.
        """
        group = self.document_groups[name]
        if group is None:
            return
        self.document_groups.set_collapsed(name, not group.collapsed)
        self._save_document_groups()
        self._refresh_document_strip()
        # The refresh pruned any newly hidden members, so the run count moved.
        self._update_macro_actions()
        self._update_flatten_action()
        self._update_strip_selection_actions()

    def _refresh_document_strip(self) -> None:
        """Repaint the strip after a group or order change. Brackets are drawn
        from the live groups, so nothing moves on screen until this runs."""
        self._refresh_strip()

    def _hidden_entry_uids(self) -> set[int]:
        """The uids of open images behind a collapsed group's chip."""
        if not any(group.collapsed for group in self.document_groups):
            return set()
        return {
            entry.uid
            for entry in self._docset
            if (group := self._group_for(entry.path)) is not None and group.collapsed
        }

    def _refresh_strip(self, *, deferred: bool = False) -> None:
        """Every strip refresh, so each one hands over the selected uids.

        Hidden collapsed-group members are pruned from the selection first:
        nothing behind a chip is ever a batch target. The active image stays
        on the canvas and falls back to a selection of itself.
        """
        hidden = self._hidden_entry_uids()
        if hidden:
            self._docset.prune_selection(
                entry.uid for entry in self._docset if entry.uid not in hidden
            )
        self.document_strip.refresh(
            self._docset,
            self.canvas.compositor,
            self.canvas.tool_is_live,
            groups=self.document_groups,
            selected_uids=[entry.uid for entry in self._docset.selection()],
            deferred=deferred,
        )

    def _update_strip_selection_actions(self) -> None:
        count = len(self._docset.selection())
        several = "Select more than one image in the open-images strip first."
        self._gate("window-deselect-images", count > 1, several)
        if "file-close-selected" in self._actions:
            action = self._actions["file-close-selected"]
            self._gate("file-close-selected", count > 1, several)
            action.setText(
                f"Close {count} Selected &Images" if count > 1 else "Close Selected &Images"
            )
        self._update_window_group_actions()
        self._update_palette_actions()

    def _refresh_image_selection(self) -> None:
        self._refresh_strip()
        self._update_operation_actions()
        self._update_macro_actions()
        self._update_flatten_action()
        self._update_strip_selection_actions()

    def _selection_changed(self, before: int = 0) -> None:
        """Repaint and re-tip after the strip's selection changed.

        `before` is the visible selection's size ahead of the change, read by
        the caller: a stored count would go stale across an activation onto a
        non-member, which shrinks the visible selection without coming here.
        """
        self._refresh_image_selection()
        count = len(self._docset.selection())
        if count > 1:
            self._show_status_message(f"{count} images selected", 4000)
        elif count == 1 and before > 1:
            self._show_status_message("1 image selected", 3000)

    def _collapse_image_selection(self) -> bool:
        """Keep only the active image selected in the strip. True if there
        were others to drop. Not a document edit, so nothing is recorded."""
        before = len(self._docset.selection())
        if before < 2:
            return False
        self._docset.select_only(self._docset.active.uid)
        self._selection_changed(before)
        return True

    def _ask_selection_run(self, title: str, count: int, **extra):
        """`prompts.ask_selection_run`, collapsing the strip's selection on
        "one" before the caller opens its own dialog.

        Collapsed at the answer, so cancelling that dialog does not bring the
        group back: the user has said which image they mean. Cancel on the
        question itself keeps the selection, since nothing happened.
        """
        answer = prompts.ask_selection_run(self, title, count, **extra)
        if answer == "one":
            self._collapse_image_selection()
        return answer

    def _on_strip_document_clicked(self, index: int) -> None:
        """A plain click that did not become a drag selects just that image.

        On release, never press, so dragging a selected thumbnail keeps the
        selection; and here rather than in `activate_document`, which returns
        early for the active entry and so could not collapse onto it.
        """
        if not 0 <= index < len(self._docset):
            return
        before = len(self._docset.selection())
        self._docset.select_only(self._docset[index].uid)
        self._selection_changed(before)

    def _on_strip_select_requested(self, uids: list, mode: str) -> None:
        """Ctrl toggles one image, Shift selects a visible range, Ctrl+Shift
        adds one. None of them changes which image is active."""
        before = len(self._docset.selection())
        if mode == "toggle":
            for uid in uids:
                self._docset.toggle_selected(uid)
        elif mode in ("range", "range-add"):
            self._docset.select_range(uids, add=mode == "range-add")
        else:
            return
        self._selection_changed(before)

    def reorder_documents(self, uids: list[int], before_uid: int | None) -> None:
        """Rearrange the open-document strip, from a completed reorder drag.

        A pure view operation, shaped after `toggle_group_collapsed` rather
        than routed through the document lifecycle: nothing opens, closes or
        is edited, no group membership changes, and no title goes stale, so
        there is nothing to persist and nothing to record for undo.
        """
        self._docset.reorder(uids, before_uid)
        self._refresh_document_strip()

    @_holds_addon_feed
    def close_group(self, name: str) -> None:
        """Close every open member of group `name` as one unit.

        The headline document-groups feature: ask once, not once per file,
        then tear every open member down through `_close_entries_unasked` in
        one call. `close_document`'s own per-entry prompt is exactly the
        behaviour the user rejected for this, which is why this does not
        route through it.
        """
        group = self.document_groups[name]
        if group is None:
            return
        member_paths = set(group.paths)
        open_entries = [
            entry
            for entry in self._docset
            if entry.path is not None and Path(entry.path).resolve() in member_paths
        ]
        if not open_entries:
            # "Closed" is derived from membership, not stored, so there is
            # nothing to mutate: the group already reads as closed.
            self._show_status_message(f'"{name}" is already closed', 4000)
            return

        open_uids = {entry.uid for entry in open_entries}
        if not self._settle_bulk_close(open_entries, subject="group"):
            return
        self._close_entries_unasked(open_uids)
        self.document_groups.set_collapsed(name, False)
        self._save_document_groups()
        self._update_document_actions()
        self._show_status_message(f'Closed "{name}"', 4000)

    def close_selected_images(self) -> None:
        self._close_selected_entries({entry.uid for entry in self._docset.selection()})

    @_holds_addon_feed
    def _close_selected_entries(self, uids: set[int]) -> None:
        # A thumbnail menu carries the IDs it counted, even across a file open.
        entries = [entry for entry in self._docset if entry.uid in uids]
        if len(entries) < 2 or self._operation_running:
            return
        if not self._settle_bulk_close(entries, subject="selected"):
            return
        count = len(entries)
        session_log.log(f"Closed {count} selected images")
        self._close_entries_unasked({entry.uid for entry in entries})
        self._update_document_actions()
        self._show_status_message(f"Closed {count} images", 4000)

    def _settle_bulk_close(self, entries: list[OpenDocument], *, subject: str) -> bool:
        """Ask about unsaved work once, without removing any entries."""
        active = self._docset.active
        closing_active = active is not None and any(entry.uid == active.uid for entry in entries)
        if closing_active:
            self._flush_pending_rerun()
            self._commit_pending_delay()
        if not self.confirm_discard:
            # Don't land a live piece on an active image that is staying open.
            if closing_active:
                self.canvas.commit_tool()
            return True
        dirty = [entry for entry in entries if self._entry_is_dirty(entry)]
        if not dirty:
            return True
        names = [self._docset.display_name(entry) for entry in dirty]
        decision = prompts.confirm_discard_many(self, names, subject=subject)
        if decision is prompts.Decision.CANCEL:
            return False
        if decision is prompts.Decision.SAVE:
            # Two dirty copies of one file cannot both be saved in place.
            destinations: set[Path] = set()
            for entry in dirty:
                if entry.path is not None and formats.is_writable(entry.path):
                    destination = entry.path.resolve()
                    if destination in destinations:
                        self._refuse_bulk_close_overwrite(destination)
                        return False
                    destinations.add(destination)
            for entry in dirty:
                self.activate_document(self._docset.index_of(entry))
                self.canvas.commit_tool()
                if entry.path is None or not formats.is_writable(entry.path):
                    avoid_paths = {
                        other.path.resolve() for other in self._docset
                        if other is not entry and other.path is not None
                    }
                    saved = self.save_file_as(avoid_paths=avoid_paths)
                else:
                    saved = self.save_file()
                if not saved:
                    # Keep every tab and any saves that already succeeded.
                    return False
        # Discard leaves the live piece for teardown to cancel.
        return True

    def _refuse_bulk_close_overwrite(self, path: Path) -> None:
        text = (
            f'Another open image uses "{path.name}". '
            "Use Save As to give the images separate names before closing them."
        )
        prompts.show_save_refusal(self, "Cannot close images", text)

    def open_group(self, name: str) -> None:
        """Open every currently-closed member of group `name`.

        **Only the closed members**, never a blind `load_path` over the
        whole list: `load_path` deliberately opens a fresh copy of an
        already-open file, so running it over every member of a
        partially-open group would duplicate every member that was already
        there.

        **Missing files are reported, never pruned** from the group's own
        path list, unlike `recent_files`, which prunes on read. Silently
        deleting membership because a file was temporarily on an unmounted
        drive would lose the user's own grouping; this only says what it
        could not open and leaves the list alone.
        """
        group = self.document_groups[name]
        if group is None:
            return
        open_paths = {
            Path(entry.path).resolve()
            for entry in self._docset
            if entry.path is not None
        }
        to_open = [path for path in group.paths if path not in open_paths]
        if not to_open:
            self._show_status_message(f'"{name}" is already fully open', 4000)
            return

        # `report_errors=False` unconditionally: a group is a batch however
        # few members it has, so the aggregated status message below is the
        # report, never a modal per bad file.
        opened, failed, skipped = self._load_each(to_open, report_errors=False)

        self._reorder_group_contiguous(name)
        self._refresh_document_strip()
        self._update_document_actions()

        if failed:
            shown = ", ".join(path.name for path in failed[:5])
            if len(failed) > 5:
                shown += f", and {len(failed) - 5} more"
            self._show_status_message(
                f'Opened {opened} of {len(to_open)} in "{name}"; '
                f"could not open: {shown}",
                8000,
            )
        else:
            # A cancelled load-options prompt is a skip, not a failure; the same
            # "N of M" form the drop report uses.
            count = f"{opened} of {len(to_open)}" if skipped else f"{opened}"
            self._show_status_message(f'Opened {count} in "{name}"', 4000)

    def _build_adjustments_menu(self) -> None:
        """Kept separate from Effects, and for daubED's own reason rather than
        an inherited one.

        **Adjustments are per-pixel colour functions; Effects are spatial or
        generative.** An adjustment (Brightness/Contrast, Invert,
        Hue/Saturation) answers one pixel's new colour from that pixel alone:
        usually in palette space on an indexed image, one per pixel on a
        truecolour one. Threshold and Colour to Transparency can instead write
        indices directly; they are still pointwise. An effect like Blur reads
        a neighbourhood, or like Clouds generates from no input pixels at all.
        The distinction is not "uses the palette versus needs truecolour":
        each menu has operations that work on indexed images.

        **Built operations come from the registry, grouped into submenus by
        `Operation.category`.** `Operation.menu` is what routes an entry here
        rather than to Effects, so a later addition (an addon's, or a new
        builtin) needs no edit here at all. No greyed placeholder is left
        waiting here or in Effects, so neither menu has a separator to end on.
        """
        from daubed.ops import CATEGORY_COLOUR, MENU_ADJUSTMENTS

        menu = self.menuBar().addMenu("&Adjustments")
        self._add_action(
            menu, "Color Lookup...", "adjustments-color-lookup",
            self.color_lookup, COLOR_LOOKUP_TIP,
        )
        menu.addSeparator()
        self._add_operations_for(menu, MENU_ADJUSTMENTS, {CATEGORY_COLOUR: self._add_recipe_menu})

    def _add_recipe_menu(self, colour) -> None:
        colour.menuAction().setStatusTip("Recolour with a recipe or a colour adjustment.")
        self._add_action(
            colour, "Recolour &Wizard...", "adjustments-recolour-wizard",
            self.open_recolour_wizard, RECOLOUR_WIZARD_TIP,
        )
        self._recipes_menu = _add_submenu(
            colour, "Apply Recolour &Recipe",
            "Apply a saved recolour recipe to the selected images.",
        )
        self._recipes_menu.aboutToShow.connect(self.reload_recipes)
        self.reload_recipes()
        colour.addSeparator()

    def reload_recipes(self, *, deleted_name: str | None = None) -> None:
        """Refresh the Apply submenu; forget a key only for an explicit in-app deletion."""
        from daubed import recipe_store

        folder_error = None
        try:
            recipes, failures = recipe_store.load_all(recipe_store.recipe_root())
        except OSError as error:
            recipes, failures = [], []
            folder_error = str(error)
        if deleted_name is not None:
            self._forget_row_keybinds(command_registry.recipe_command_id(deleted_name))
        previous = tuple((r.name, r.title) for r in self._recipes.values())
        self._recipes = {r.name: r for r in recipes}
        menu = self._recipes_menu
        # The actions for stems belong to the window, not to the menu, so they survive clear().
        menu.clear()
        for name in self._recipe_row_actions.keys() - self._recipes.keys():
            del self._actions[command_registry.recipe_command_id(name)]
            self._recipe_row_actions.pop(name).deleteLater()
        for recipe in recipes:
            name = recipe.name
            if name not in self._recipe_row_actions:
                action = QAction(self)
                action.setMenuRole(QAction.NoRole)
                action.triggered.connect(
                    lambda _checked=False, stem=name: self._run_recipe_row(stem)
                )
                self._recipe_row_actions[name] = action
                self._actions[command_registry.recipe_command_id(name)] = action
            action = self._recipe_row_actions[name]
            action.setText(recipe.title.replace("&", "&&"))
            menu.addAction(action)
        for failure in failures:
            row = menu.addAction(f"{failure.name}.json (not loaded)".replace("&", "&&"))
            row.setEnabled(False)
            row.setStatusTip(failure.reason)
        if not recipes and not failures:
            unreadable = folder_error is not None
            row = menu.addAction("Cannot read recipes folder" if unreadable else "No recipes saved")
            row.setEnabled(False)
            row.setStatusTip(
                folder_error if unreadable else "Save a recipe in the Recolour Wizard first."
            )
        rows = tuple((r.name, r.title) for r in recipes)
        command_registry.set_recipe_rows(rows)
        self._merge_row_keybinds(
            "Recipe", command_registry.RECIPE_RUN_PREFIX,
            command_registry.recipe_command_id, rows, self._recipe_row_actions,
        )
        self._update_recipe_actions()
        if rows != previous:
            self._refresh_keybind_views()

    def _build_effects_menu(self) -> None:
        from daubed.ops import CATEGORY_DISTORT, CATEGORY_STYLIZE, CATEGORY_TEXTURE, MENU_EFFECTS

        # Mnemonic 'c', not 'E': Edit already has that one.
        menu = self.menuBar().addMenu("Effe&cts")
        for command, (reopen, tip) in zip(
            command_registry.EFFECTS_COMMANDS, _REPEAT_EFFECT_ACTIONS
        ):
            self._add_action(
                menu, command.label, command.id,
                functools.partial(self.repeat_last_effect, reopen=reopen), tip,
            )
        menu.addSeparator()
        # Only the repeat rows apply to every effect, so the other dialogs lead
        # the submenu they belong to, above its operations.
        self._add_operations_for(menu, MENU_EFFECTS, {
            CATEGORY_DISTORT: functools.partial(
                self._add_leading_effect, "Bend, warp or shift pixels, or move them by a map.",
                "Displace by Map...", "effects-displace-by-map",
                self.displace_by_map, DISPLACE_TIP,
            ),
            CATEGORY_STYLIZE: functools.partial(
                self._add_leading_effect,
                "Change the look: dither, pixelate, emboss, or copy another image's texture.",
                "Style Transfer...", "effects-style-transfer",
                self.style_transfer, STYLE_TRANSFER_TIP,
            ),
            CATEGORY_TEXTURE: functools.partial(
                self._add_leading_effect,
                "Tile, repair or relight a texture, make a normal map, or grow a new one.",
                "Synthesise Texture...", "effects-synthesise-texture",
                self.synthesise_texture, SYNTHESISE_TEXTURE_TIP,
            ),
        })
        # A tool's setting, not an effect: on the window, so its key works, and
        # shown only as the Effect Brush's strip button.
        settings = self._add_action(
            self, "Effect Brush Settings...", "effects-brush-settings",
            self.effect_brush_settings, EFFECT_BRUSH_SETTINGS_TIP,
        )
        # The button's short text; keybind views keep the full name.
        settings.setIconText(EFFECT_BRUSH_SETTINGS_SHORT)
        menu.aboutToShow.connect(self._update_repeat_effect_actions)
        # Whether a source exists depends on other images opening and closing,
        # which no per-document sweep sees, so the row is settled as it shows.
        menu.aboutToShow.connect(self._update_style_transfer_action)
        menu.aboutToShow.connect(self._update_displace_action)
        menu.aboutToShow.connect(self._update_synthesise_texture_action)

    def _add_leading_effect(self, submenu_tip, label, command_id, slot, tip, submenu) -> None:
        # A submenu holding a non-operation row needs its own tip, as Colour has.
        submenu.menuAction().setStatusTip(submenu_tip)
        self._add_action(submenu, label, command_id, slot, tip)
        submenu.addSeparator()

    def _build_macros_menu(self) -> None:
        """Record Macro, the manager, one row per saved macro, then the
        Scripts submenu.

        The rows are reread from disk every time the menu opens, the way
        Open Recent is, so a macro saved or deleted anywhere shows up without
        a restart. Each row is also a command-registry row and a keybind, both
        kept in step by `reload_macros`. The rows are inserted before a fixed
        separator rather than appended, so the Scripts submenu stays last
        however often the menu opens.
        """
        menu = self.menuBar().addMenu("&Macros")
        self._macros_menu = menu
        record = self._add_action(
            menu, "&Record Macro", "macro-record", self._toggle_macro_recording,
            RECORD_MACRO_TIP,
        )
        record.setCheckable(True)
        self._add_action(
            menu, "&Transfer Steps from History...", "macro-transfer",
            self.show_transfer_steps, TRANSFER_STEPS_TIP,
        )
        self._add_action(
            menu, "&Macros...", "macro-manage", self.show_macro_manager,
            "Run, edit, rename or delete saved macros.",
        )
        self._macros_separator = menu.addSeparator()
        self._scripts_separator = menu.addSeparator()
        self._build_scripts_menu(menu)
        menu.aboutToShow.connect(self.reload_macros)
        self.reload_macros()

    def _build_scripts_menu(self, parent) -> None:
        """One row per script in the scripts folder, then Open Scripts Folder.

        Read here as well as on every open: a script's key is an action
        shortcut, and without this pass no script key would work after a
        restart until someone happened to open the submenu.
        """
        menu = _add_submenu(
            parent, "&Scripts",
            "Run a Python script from the scripts folder on the open images.",
        )
        self._scripts_menu = menu
        self._scripts_folder_separator = menu.addSeparator()
        self._add_action(
            menu, "Open Scripts &Folder", "script-folder", self.open_scripts_folder,
            "Open the folder scripts are listed from, creating it if it does not exist.",
        )
        self._add_action(
            menu, "Python &Console...", "script-console", self.show_console, CONSOLE_TIP,
        )
        menu.aboutToShow.connect(self.reload_scripts)
        self.reload_scripts()

    def reload_macros(self) -> None:
        """Reread the macros directory and bring the menu's macro rows, their
        registry rows and their keybinds into step with it.

        **Actions are reused by file stem, not rebuilt.** This runs on every
        menu open, and each row is in `_actions` under its command id, so
        recreating them would churn that table and the keybind editor with it
        each time. A vanished macro's action goes; a new one's is made.
        """
        from daubed import macro_store

        self._macros, self._macro_failures = macro_store.load_all(macro_store.macro_root())
        menu = self._macros_menu
        anchor = self._scripts_separator
        old = self._macro_row_actions
        for action in old.values():
            menu.removeAction(action)
        self._macro_row_actions = {}
        if not self._macros:
            empty = old.pop("", None)
            if empty is None:
                empty = QAction("No macros recorded", self)
                empty.setEnabled(False)
                empty.setStatusTip(NO_MACROS_TIP)
                empty.setMenuRole(QAction.NoRole)
            menu.insertAction(anchor, empty)
            # Not in `_actions`: it has no registry row, so nothing can bind it.
            self._macro_row_actions[""] = empty
        for macro in self._macros:
            action = old.pop(macro.name, None)
            if action is None:
                action = QAction(self)
                action.setMenuRole(QAction.NoRole)
                action.triggered.connect(
                    lambda _checked=False, name=macro.name: self._run_macro_row(name)
                )
            # A title is the user's own text, so an ampersand in it is literal.
            action.setText(macro.title.replace("&", "&&"))
            menu.insertAction(anchor, action)
            self._macro_row_actions[macro.name] = action
            self._actions[command_registry.macro_command_id(macro.name)] = action
        for name, action in old.items():
            if name:
                self._actions.pop(command_registry.macro_command_id(name), None)
            action.deleteLater()
        rows = tuple((macro.name, macro.title) for macro in self._macros)
        changed = rows != self._macro_rows
        self._macro_rows = rows
        command_registry.set_macro_rows(rows)
        self._merge_macro_keybinds()
        self._update_macro_actions()
        if changed:
            # Only on a real change: this runs on every menu open.
            self._refresh_keybind_views()

    def _refresh_keybind_views(self) -> None:
        """Bring open Preferences and Shortcuts windows into step with a
        command table that gained or lost rows."""
        preferences = getattr(self, "_settings_dialog", None)
        if preferences is not None:
            preferences.rebuild_keybinds_tab()
        shortcuts = getattr(self, "_shortcuts_dialog", None)
        if shortcuts is not None:
            shortcuts.refresh(self._keybinds)

    def _merge_macro_keybinds(self) -> None:
        """Give each macro's action its binding, dropping vanished macros'.

        A macro new to this session takes its stored override, since the
        startup `resolve` ran before any macro row existed and dropped it. One
        already live keeps what it has, so a rebind with no settings store
        survives the next menu open.

        A stored key displaces a shipped default, but not another override.
        Between two user settings the live one wins (a file deleted outside
        the program, its key reused, then the file put back). Suppression
        leaves storage unchanged, since the setting may become usable later.
        """
        self._merge_row_keybinds(
            "Macro",
            command_registry.MACRO_RUN_PREFIX,
            command_registry.macro_command_id,
            [(macro.name, macro.title) for macro in self._macros],
            self._macro_row_actions,
        )

    def _merge_script_keybinds(self) -> None:
        """`_merge_macro_keybinds` for the script rows, for the same reasons."""
        self._merge_row_keybinds(
            "Script",
            command_registry.SCRIPT_RUN_PREFIX,
            command_registry.script_command_id,
            [(entry.name, entry.title) for entry in self._scripts],
            self._script_row_actions,
        )

    def _merge_row_keybinds(self, kind: str, prefix: str, id_of, rows, actions) -> None:
        """The shared body of the macro and script keybind merges. `rows` is
        `(stem, title)` per live row, `actions` its actions by stem."""
        live = {id_of(name) for name, _title in rows}
        gone = [cid for cid in self._keybinds if cid.startswith(prefix) and cid not in live]
        for command_id in gone:
            del self._keybinds[command_id]
        for name, title in rows:
            command_id = id_of(name)
            if command_id not in self._keybinds:
                self._merge_stored_keybinds(command_id, kind, name, title)
            self._apply_keybind_to(actions[name], command_id)
        # After the merge, so a row new in this pass keeps a key it shares.
        if gone:
            self._readmit_displaced_defaults()

    def _merge_stored_keybinds(self, command_id, kind, name, title) -> None:
        """Admit each stored slot, displacing defaults but never user overrides."""
        self._keybinds[command_id] = ("", "")
        blobs = ({}, {}) if self._settings is None else (
            self._settings.keybinds, self._settings.secondary_keybinds
        )
        for slot, blob in enumerate(blobs):
            sequence = blob.get(command_id, "")
            pair = list(self._keybinds[command_id])
            pair[slot] = sequence
            holder = command_registry.conflicts_with(command_id, tuple(pair), self._keybinds)
            if holder is not None and holder[0] != command_id:
                holders = [
                    (cid, index) for cid, keys in self._keybinds.items()
                    if cid != command_id
                    for index, key in enumerate(keys)
                    if key and command_registry._same_sequence(key, sequence)
                ]
                shipped = command_registry.defaults()
                if all(cid not in blobs[index] and cid in shipped
                       and command_registry._same_sequence(
                           self._keybinds[cid][index], shipped[cid][index]
                       ) for cid, index in holders):
                    for cid, index in holders:
                        keys = list(self._keybinds[cid])
                        keys[index] = ""
                        self._keybinds[cid] = tuple(keys)
                        self._displaced_defaults[(cid, index)] = shipped[cid][index]
                        self.apply_keybind(cid)
                        self._report_key_suppression(cid, index, sequence, command_id, slot,
                                                     holder_label=title)
                    holder = None
            if holder is not None:
                if holder[0] == command_id:
                    self._report_key_suppression(command_id, slot, sequence, command_id,
                                                 1 - slot, holder_label=title)
                else:
                    self._report_row_key_clash(kind, name, title, sequence, holder[0])
                continue
            self._keybinds[command_id] = tuple(pair)

    def _report_key_suppression(
        self, cid, slot, sequence, holder, holder_slot, *, holder_label=None
    ) -> None:
        labels = command_registry.by_id()
        label = labels[cid].listed_label if cid in labels else holder_label
        other = holder_label or labels[holder].listed_label
        slot_name = ("primary", "secondary")[slot]
        other_slot = ("primary", "secondary")[holder_slot]
        notice = (f'{label}: {slot_name} key {sequence} was left off: '
                  f'{other} already uses it as its {other_slot} key')
        session_log.warning(notice)
        self._key_suppression_notices.append(notice)
        if hasattr(self, "_status_readouts") and self.isVisible():
            self._show_status_message(notice, 10000)
            self._key_suppression_notices = []

    def _readmit_displaced_defaults(self) -> list[str]:
        """Give each displaced shipped default its key back once nothing live
        holds it, live only: the store keeps no entry for a default. Returns
        the command ids that changed; bringing open keybind views up to date
        is the caller's, since a row merge rebuilds them anyway.

        An entry whose slot has since been bound, stored or had its default
        changed is forgotten instead, since the default no longer speaks for it.
        """
        shipped = command_registry.defaults()
        blobs = ({}, {}) if self._settings is None else (
            self._settings.keybinds, self._settings.secondary_keybinds
        )
        readmitted = []
        for (cid, slot), sequence in list(self._displaced_defaults.items()):
            live = self._keybinds.get(cid)
            if (
                live is None
                or live[slot]
                or cid in blobs[slot]
                or shipped.get(cid, ("", ""))[slot] != sequence
            ):
                del self._displaced_defaults[(cid, slot)]
                continue
            pair = list(live)
            pair[slot] = sequence
            if command_registry.conflicts_with(cid, tuple(pair), self._keybinds) is not None:
                continue
            del self._displaced_defaults[(cid, slot)]
            self._keybinds[cid] = tuple(pair)
            self.apply_keybind(cid)
            readmitted.append(cid)
            self._report_key_readmission(cid, slot, sequence)
        return readmitted

    def _report_key_readmission(self, cid, slot, sequence) -> None:
        """`_report_key_suppression`'s counterpart, through the same channels."""
        label = command_registry.by_id()[cid].listed_label
        slot_name = ("primary", "secondary")[slot]
        notice = f"{label}: {slot_name} key {sequence} is back, now that nothing else uses it"
        session_log.log(notice)
        self._key_suppression_notices.append(notice)
        if hasattr(self, "_status_readouts") and self.isVisible():
            self._show_status_message(notice, 10000)
            self._key_suppression_notices = []

    def _drop_duplicate_default(self, command_id: str, edited: int) -> None:
        """Leave a shipped default off the live table when the row's other
        slot now holds the same key, as `command_registry.resolve` does at
        startup: the key already works, so nothing is reported."""
        pair = list(self._keybinds[command_id])
        if not pair[0] or not command_registry._same_sequence(*pair):
            return
        shipped = command_registry.defaults().get(command_id, ("", ""))
        blobs = ({}, {}) if self._settings is None else (
            self._settings.keybinds, self._settings.secondary_keybinds
        )
        for slot in (1 - edited, edited):
            if (
                command_id not in blobs[slot]
                and shipped[slot]
                and command_registry._same_sequence(pair[slot], shipped[slot])
            ):
                pair[slot] = ""
                self._keybinds[command_id] = tuple(pair)
                self._displaced_defaults[(command_id, slot)] = shipped[slot]
                return

    def _report_row_key_clash(
        self, kind: str, name: str, title: str, sequence: str, holder: str
    ) -> None:
        """Say, once per session per row and key, that a stored macro or
        script key was left off because `holder` has it."""
        key = (kind, name, sequence)
        if key in self._macro_clashes_reported:
            return
        self._macro_clashes_reported.add(key)
        other = command_registry.by_id()[holder].listed_label
        notice = (f'{kind} "{title}" was left without its key {sequence}: '
                  f"{other} already uses it")
        session_log.warning(notice)
        self._macro_clash_notices.append(notice)
        self._show_macro_clash_notices()

    def _show_macro_clash_notices(self) -> None:
        """Show any pending macro key clash, once the status bar exists: the
        first menu read runs while the window is still being built."""
        if not hasattr(self, "_status_readouts"):
            return
        notices = (
            (self._key_suppression_notices if self.isVisible() else [])
            + self._macro_clash_notices
        )
        if not notices:
            return
        self._show_status_message("; ".join(notices), 10000)
        if self.isVisible():
            self._key_suppression_notices = []
        self._macro_clash_notices = []

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._show_macro_clash_notices()
        if self._resplit_pending:
            self._resplit_pending = False
            # After Qt's show-time layout, once the pre-show minimums are current.
            QTimer.singleShot(0, self._resplit_left_column)

    @property
    def macros(self) -> list:
        """The macros last read from disk, in file-name order."""
        return list(self._macros)

    @property
    def macro_load_failures(self) -> list:
        return list(self._macro_failures)

    def _macro(self, name: str):
        for macro in self._macros:
            if macro.name == name:
                return macro
        return None

    def _macro_refusal(self, macro) -> str:
        """Why `macro` cannot run on the active document now, or ""."""
        if self._macro_recorder.is_recording:
            return STOP_RECORDING_FIRST
        if self._document is None:
            return "Open an image to run a macro."
        from daubed.ops.macro import check

        return check(macro, self._document)

    def _update_macro_actions(self) -> None:
        """Enable Record Macro and every macro row, with the reason on the
        status tip when refused.

        Each row asks `check` with fresh operation instances rather than the
        window's own: an operation's `availability` may read its options
        (Smart Fill reads its patch size), so it must see the step's values.
        """
        # The script rows grey on a subset of the same facts (an open image,
        # a recording), so every caller of this sweep wants them too.
        self._update_script_actions()
        record = self._actions.get("macro-record")
        self._update_recipe_actions()
        if record is None:
            return
        recording = self._macro_recorder.is_recording
        self._update_alpha_from_layer_action()
        self._update_color_lookup_action()
        self._update_style_transfer_action()
        self._update_displace_action()
        self._update_synthesise_texture_action()
        record.setChecked(recording)
        # Kept enabled while recording even with nothing open, or closing the
        # last image would leave a recording nothing can stop.
        record.setEnabled(recording or self._document is not None)
        if recording:
            record.setStatusTip("Stop recording, and name and save what was recorded.")
        elif self._document is None:
            record.setStatusTip("Open an image to record a macro.")
        else:
            record.setStatusTip(RECORD_MACRO_TIP)
        transfer = self._actions.get("macro-transfer")
        if transfer is not None:
            if recording:
                reason = STOP_RECORDING_FIRST
            elif self._document is None:
                reason = "Open an image to transfer steps from its history."
            else:
                reason = ""
            transfer.setEnabled(not reason)
            transfer.setStatusTip(reason or TRANSFER_STEPS_TIP)
        selected = len(self._docset.selection())
        target = (
            f"the {selected} selected images" if selected > 1 else "the current image"
        )
        for macro in self._macros:
            action = self._macro_row_actions.get(macro.name)
            if action is None:
                continue
            refusal = self._macro_refusal(macro)
            action.setEnabled(not refusal)
            count = len(macro.steps)
            steps = "1 step" if count == 1 else f"{count} steps"
            action.setStatusTip(refusal or f"Run this macro on {target} ({steps}).")

    def _toggle_macro_recording(self, _checked: bool = False) -> None:
        """Record Macro's handler. Reads the recorder rather than `checked`,
        so the tick can never disagree with what is actually happening."""
        if self._macro_recorder.is_recording:
            self.stop_macro_recording()
        else:
            self.start_macro_recording()

    def _macro_targets(self, scope: str, target=None, *, exclude=None):
        """`(entries, members, not_open)` for a run over `scope`: the open
        documents to run on and, for a group, its size and how many of its
        members are closed. `members` is None for any other scope.

        `target` is the group's name for `MACRO_SCOPE_GROUP` and the entry's
        uid for `MACRO_SCOPE_ENTRY`. `exclude`, an entry, is never run on
        whatever the scope, and a group it belongs to counts it out of its
        size: a transfer's source is never one of its own targets.
        """
        if scope == MACRO_SCOPE_GROUP:
            found = self.document_groups[target] if target else None
            if found is None:
                return [], 0, 0
            member_paths = set(found.paths)
            members = len(found.paths)
            entries = []
            for entry in self._docset:
                if entry.path is None or Path(entry.path).resolve() not in member_paths:
                    continue
                if entry is exclude:
                    members -= 1
                    continue
                entries.append(entry)
            return entries, members, members - len(entries)
        if scope == MACRO_SCOPE_ALL:
            entries = list(self._docset)
        elif scope == MACRO_SCOPE_OTHERS:
            active = self._docset.active
            entries = [entry for entry in self._docset if entry is not active]
        elif scope == MACRO_SCOPE_ENTRY:
            entries = [entry for entry in self._docset if entry.uid == target]
        elif scope == MACRO_SCOPE_SELECTED:
            entries = self._docset.selection()
        else:
            active = self._docset.active
            entries = [active] if active is not None else []
        return [entry for entry in entries if entry is not exclude], None, 0

    def run_macro(
        self, name: str, scope: str = "active", group: str | None = None
    ) -> list | None:
        """Replay the macro `name` on the active document, every open one, or
        the open members of `group`. Returns `(entry, outcome)` per document
        run on, or None when nothing ran at all.

        Each document rolls back on its own, since each owns its own history,
        and a cancel stops the run there, keeping what finished. The summary
        goes to the status bar and `last_macro_summary`, never a modal.
        """
        macro = self._macro(name)
        if macro is None or self._operation_running:
            return None
        if self._macro_recorder.is_recording:
            self._show_status_message(STOP_RECORDING_FIRST, 5000)
            return None
        entries, members, not_open = self._macro_targets(scope, group)
        if not entries and members is None:
            self._show_status_message("Open an image to run a macro.", 5000)
            return None
        return self._run_macro_on(macro, entries, members, not_open)

    def _run_macro_row(self, name: str) -> list | None:
        """A Macros menu row (or its key): the selected images, after asking
        when there are several. The Macros dialog names its own target and
        calls `run_macro` directly, so it is never asked."""
        macro = self._macro(name)
        if macro is None or self._operation_running:
            return None
        if self._macro_recorder.is_recording:
            # Before the question, so nobody is asked about a run that refuses.
            self._show_status_message(STOP_RECORDING_FIRST, 5000)
            return None
        scope = MACRO_SCOPE_SELECTED
        count = len(self._docset.selection())
        if count > 1:
            answer = self._ask_selection_run(macro.title, count)
            if answer is None:
                return None
            if answer == "one":
                scope = MACRO_SCOPE_ACTIVE
        return self.run_macro(name, scope)

    def _run_macro_on(
        self,
        macro,
        entries,
        members,
        not_open,
        description: str | None = None,
        *,
        fold: bool = True,
        progress_title: str | None = None,
    ) -> list:
        """The body of `run_macro`, for a macro that need not be saved:
        replay `macro` on each of `entries`, folding each document's steps
        into one undo entry named `description` (or after the macro), then
        refresh once and summarise, headed by `description` when given. The
        caller has already refused a recording or a running operation."""
        self._operation_running = True
        try:
            results = self._replay_over(
                macro, entries, description, fold=fold, progress_title=progress_title
            )
        finally:
            self._operation_running = False
        return self._summarise_replay(macro, results, members, not_open, description)

    def _replay_over(
        self,
        macro,
        entries,
        description: str | None = None,
        *,
        fold: bool = True,
        progress_title: str | None = None,
    ) -> list:
        """`(entry, outcome)` for each of `entries` replayed, stopping at a
        cancel. Leaves `_operation_running` alone: `_run_macro_on` holds it
        around this, and an operation run over the selection already holds it
        from `run_operation`, which a nested set and clear would drop."""
        return self._run_over_entries(
            entries, description or macro.title,
            lambda: self._replay_on_active(
                macro, description, fold=fold, progress_title=progress_title
            ),
        )

    def _run_over_entries(self, entries, description, run_on_active) -> list:
        """Run on each active target, tracking only this run's edits for Undo Across Images."""
        results = []
        marks = []

        def marked():
            # Mark after the activation's tool commit: that edit belongs to the user.
            marks.append((self._docset.active, _undo_top(self._document)))
            return run_on_active()

        for entry in entries:
            outcome = self._with_entry_active(entry, marked)
            results.append((entry, outcome))
            if outcome.cancelled:
                break
        self._record_across(description, marks)
        return results

    def _summarise_replay(self, macro, results, members, not_open, description) -> list:
        """Refresh once after a replay, then put its summary in the status bar."""
        from daubed.ops.macro import summarise_run

        self._after_history_change()
        short, lines = summarise_run(
            macro.title,
            [(self._docset.display_name(entry), outcome) for entry, outcome in results],
            members=members,
            not_open=not_open,
            heading=description,
        )
        self.last_macro_summary = lines
        stopped = any(not o.completed and not o.cancelled for _, o in results)
        (session_log.warning if stopped else session_log.log)(short)
        self._show_status_message(short, 8000)
        return results

    def _replay_on_active(
        self,
        macro,
        description: str | None = None,
        *,
        fold: bool = True,
        progress_title: str | None = None,
    ):
        """Replay `macro` on the active document, through a progress dialog
        titled `progress_title` (else after the macro) when a step is
        long-running, as `_apply_operation` runs one."""
        from daubed.ops.macro import is_long_running, replay

        document = self._document
        if any(is_long_running(step) for step in macro.steps):
            title = progress_title or f"Macro: {macro.title}"
            with progress.open_progress(self, title) as reporter:
                return replay(
                    macro, document, progress=reporter, description=description, fold=fold
                )
        return replay(macro, document, description=description, fold=fold)

    def transfer_steps(
        self, steps, scope: str = MACRO_SCOPE_OTHERS, target=None, source=None
    ):
        """Run `steps` (`MacroStep`s read from `source`'s history, the active
        entry if None) on the documents `scope` names, never on `source`.
        Returns `(entry, outcome)` per document run on, or None when nothing
        ran at all, with the reason in the status bar.

        Each target gains one undo entry, `Transfer from "<source>"`. The
        source is only read: its steps were read before this was called, and
        it is excluded from every scope, a group it belongs to included.
        """
        source = source if source is not None else self._docset.active
        if source is None or not steps:
            return None
        if self._operation_running:
            self._show_status_message(TRANSFER_BUSY, 5000)
            return None
        if self._macro_recorder.is_recording:
            self._show_status_message(STOP_RECORDING_FIRST, 5000)
            return None
        entries, members, not_open = self._macro_targets(scope, target, exclude=source)
        if not entries and members is None:
            self._show_status_message(TRANSFER_NEEDS_ANOTHER_IMAGE, 5000)
            return None
        from daubed.ops.macro import Macro

        name = self._docset.display_name(source)
        macro = Macro(name="transfer", title=f"Steps from {name}", steps=tuple(steps))
        return self._run_macro_on(
            macro, entries, members, not_open, description=f'Transfer from "{name}"'
        )

    def rename_macro(self, name: str, title: str, parent=None) -> bool:
        """Give the macro `name` a new title, keeping its file. False when it
        could not be saved, with the reason in the status bar, or when
        another macro already has the title (trimmed, any case), which a box
        over `parent` says."""
        from daubed import macro_store
        from daubed.ops.macro import Macro

        macro = self._macro(name)
        title = title.strip()
        if macro is None or not title:
            return False
        existing, _failures = macro_store.load_all(macro_store.macro_root())
        if macro_store.find_by_title(title, existing, exclude=name) is not None:
            prompts.show_macro_title_taken(parent if parent is not None else self, title)
            self._show_status_message(
                f'Macro "{macro.title}" not renamed: another macro is called "{title}"', 6000
            )
            return False
        try:
            macro_store.save(
                Macro(name=macro.name, title=title, steps=macro.steps),
                macro_store.macro_root(),
            )
        except OSError as error:
            self._show_status_message(f'Could not rename macro "{macro.title}": {error}', 8000)
            return False
        self.reload_macros()
        self._show_status_message(f'Renamed macro "{macro.title}" to "{title}"', 4000)
        return True

    def save_macro_steps(self, name: str, steps) -> bool:
        """Save `steps` over the macro `name`, keeping its title and file
        stem, and so its keybinds. False when it could not be saved, with the
        reason in the status bar."""
        from daubed import macro_store
        from daubed.ops.macro import Macro, MacroError

        macro = self._macro(name)
        if macro is None:
            self._show_status_message(
                f'Macro "{name}" is no longer in the macros folder, so it was not saved', 8000
            )
            return False
        try:
            edited = Macro(name=macro.name, title=macro.title, steps=tuple(steps))
            macro_store.save(edited, macro_store.macro_root())
        except (OSError, MacroError) as error:
            self._show_status_message(f'Could not save macro "{macro.title}": {error}', 8000)
            return False
        self.reload_macros()
        self._show_status_message(f'Saved macro "{macro.title}"', 4000)
        return True

    def delete_macro(self, name: str) -> bool:
        """Delete the macro `name`'s file. No prompt here: the manager asks."""
        from daubed import macro_store

        macro = self._macro(name)
        if macro is None:
            return False
        try:
            macro_store.delete(name, macro_store.macro_root())
        except OSError as error:
            self._show_status_message(f'Could not delete macro "{macro.title}": {error}', 8000)
            return False
        self._forget_row_keybinds(command_registry.macro_command_id(name))
        self.reload_macros()
        self._show_status_message(f'Deleted macro "{macro.title}"', 4000)
        return True

    def _forget_row_keybinds(self, command_id: str) -> None:
        # A later file with the same stem must not inherit a deliberately deleted file's key.
        if self._settings is not None:
            for slot, prop in enumerate(("keybinds", "secondary_keybinds")):
                stored = getattr(self._settings, prop)
                stored.pop(command_id, None)
                setattr(self._settings, prop, command_registry.prune_to_overrides(stored, slot))

    def show_macro_manager(self) -> QDialog:
        """Open the macro manager, built fresh so it lists what is on disk."""
        from daubed.ui.macro_dialog import MacroDialog

        self.reload_macros()
        dialog = MacroDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def show_transfer_steps(self) -> QDialog | None:
        """Open Transfer Steps over the active image's history, or None with
        the reason in the status bar while a recording or an operation runs.
        Modal, like the manager, so the source cannot change behind it."""
        if self._document is None or self._operation_running:
            return None
        if self._macro_recorder.is_recording:
            self._show_status_message(STOP_RECORDING_FIRST, 5000)
            return None
        from daubed.ui.transfer_steps_dialog import TransferStepsDialog

        # A live tool's floating content would otherwise land after the
        # history was read, and be missing from the list.
        self.canvas.commit_tool()
        dialog = TransferStepsDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def reload_scripts(self) -> None:
        """Reread the scripts folder and bring the Scripts submenu's rows,
        their registry rows and their keybinds into step with it.

        `reload_macros`' arrangement: actions are reused by file stem, rows
        go in before a fixed separator so Open Scripts Folder stays last, and
        the open keybind views are rebuilt only when the rows really changed.
        """
        from daubed import scripting

        self._scripts = scripting.discover_scripts(scripting.script_root())
        menu = self._scripts_menu
        anchor = self._scripts_folder_separator
        old = self._script_row_actions
        for action in old.values():
            menu.removeAction(action)
        self._script_row_actions = {}
        if not self._scripts:
            empty = old.pop("", None)
            if empty is None:
                empty = QAction("No scripts found", self)
                empty.setEnabled(False)
                empty.setStatusTip(NO_SCRIPTS_TIP)
                empty.setMenuRole(QAction.NoRole)
            menu.insertAction(anchor, empty)
            # Not in `_actions`: it has no registry row, so nothing can bind it.
            self._script_row_actions[""] = empty
        for entry in self._scripts:
            action = old.pop(entry.name, None)
            if action is None:
                action = QAction(self)
                action.setMenuRole(QAction.NoRole)
                action.triggered.connect(
                    lambda _checked=False, name=entry.name: self.run_script(name)
                )
            # A file name is the user's own text, so an ampersand in it is literal.
            action.setText(entry.title.replace("&", "&&"))
            menu.insertAction(anchor, action)
            self._script_row_actions[entry.name] = action
            self._actions[command_registry.script_command_id(entry.name)] = action
        for name, action in old.items():
            if name:
                self._actions.pop(command_registry.script_command_id(name), None)
            action.deleteLater()
        rows = tuple((entry.name, entry.title) for entry in self._scripts)
        changed = rows != self._script_rows
        self._script_rows = rows
        command_registry.set_script_rows(rows)
        self._merge_script_keybinds()
        self._update_script_actions()
        if changed:
            self._refresh_keybind_views()

    @property
    def scripts(self) -> list:
        """The scripts last read from the folder, in file-name order."""
        return list(self._scripts)

    @property
    def addons_disabled(self) -> bool:
        """Whether this session runs no third-party code. `app.main` sets it
        from the addon report, since `--no-addons` and `DAUBED_NO_ADDONS`
        are that switch and a script is third-party code; it greys every
        script row. Read from here, never from the process-wide last report,
        which a test or a second window would see stale."""
        return self._addons_disabled

    @addons_disabled.setter
    def addons_disabled(self, disabled: bool) -> None:
        self._addons_disabled = bool(disabled)
        self._update_script_actions()

    def _script(self, name: str):
        for entry in self._scripts:
            if entry.name == name:
                return entry
        return None

    def _script_refusal(self) -> str:
        """Why no script can run now, or ""."""
        if self._addons_disabled:
            return SCRIPTS_DISABLED
        if self._macro_recorder.is_recording:
            return STOP_RECORDING_FOR_SCRIPT
        if self._document is None:
            return "Open an image to run a script."
        return ""

    def _update_script_actions(self) -> None:
        """Enable every script row, or grey it with the reason as its tip."""
        refusal = self._script_refusal()
        for entry in self._scripts:
            action = self._script_row_actions.get(entry.name)
            if action is None:
                continue
            action.setEnabled(not refusal)
            action.setStatusTip(refusal or f"Run {entry.path.name} on the open images.")
        # Only the session switch greys it: it opens with no image, and
        # recording refuses per statement, in the console's own pane.
        console = self._actions.get("script-console")
        if console is not None:
            console.setEnabled(not self._addons_disabled)
            console.setStatusTip(SCRIPTS_DISABLED if self._addons_disabled else CONSOLE_TIP)

    def _confirmed_scripts(self) -> set[tuple[str, str]]:
        if self._settings is None:
            return set(self._session_confirmed_scripts)
        return self._settings.confirmed_scripts

    def _remember_script_consent(self, pair: tuple[str, str]) -> None:
        if self._settings is None:
            self._session_confirmed_scripts.add(pair)
            return
        confirmed = self._settings.confirmed_scripts
        confirmed.add(pair)
        self._settings.confirmed_scripts = confirmed

    def run_script(self, name: str):
        """Run the script stemmed `name` once against the open images and
        return its `ScriptOutcome`, or None when it did not run.

        **The bytes are read once**, before the consent question, and those
        are the bytes that run: consent is keyed on their digest beside the
        resolved path, so a file edited while the question is up runs as it
        was shown, and asks again next time. Each changed image gets one
        `Script "<title>"` undo entry; a failure or a cancel rolls every one
        back, and a failure, or a rollback that could not finish, gets a box
        as well as the status bar.
        """
        import hashlib

        from daubed import scripting
        from daubed.ui.addon_host import ScriptOpener

        entry = self._script(name)
        if entry is None or self._operation_running:
            return None
        refusal = self._script_refusal()
        if refusal:
            self._show_status_message(refusal, 5000)
            return None
        try:
            source = entry.path.read_bytes()
            resolved = str(entry.path.resolve())
        except OSError as error:
            self._show_status_message(f'Could not read script "{entry.title}": {error}', 8000)
            return None
        pair = (resolved, hashlib.sha256(source).hexdigest())
        if pair not in self._confirmed_scripts():
            if not prompts.confirm_script(self, entry.path):
                self._show_status_message(f'Script "{entry.title}" was not run', 5000)
                return None
            self._remember_script_consent(pair)
        # Before the run marks each history: a floating piece landed now is
        # the user's own edit, not part of the script's undo entry.
        self.canvas.commit_tool()
        # `daub.progress` pumps events, so a playback tick could otherwise
        # walk a layer list `daub.commands` is removing layers from.
        self.stop_playback()
        documents = [open_entry.document for open_entry in self._docset]
        active = self._document
        self._operation_running = True
        try:
            with progress.open_progress(self, f"Script: {entry.title}") as reporter:
                context = scripting.ScriptContext(
                    documents, active, progress=reporter, opener=ScriptOpener(self, name)
                )
                outcome = scripting.run_script(entry, source, context)
        except BaseException:
            # A KeyboardInterrupt escapes after the runner rolled back: the
            # display must still follow the histories before it propagates.
            self._operation_running = False
            self._after_history_change()
            self._refresh_script_thumbnails(None)
            raise
        finally:
            self._operation_running = False
        self._record_script_across(outcome)
        self._after_history_change()
        self._refresh_script_thumbnails(outcome)
        self._report_script(outcome)
        return outcome

    def _refresh_script_thumbnails(self, outcome) -> None:
        """Re-render the strip thumbnail of every non-active image the run
        touched, or of every non-active image when `outcome` is None (a run
        that escaped without one). The strip only recomputes the active entry
        by itself."""
        touched = None if outcome is None else {
            id(document)
            for document in (*outcome.changed, *outcome.rolled_back, *outcome.bypassed)
        }
        active = self._docset.active
        for open_entry in self._docset:
            if open_entry is active:
                continue
            if touched is None or id(open_entry.document) in touched:
                self.document_strip.render_entry(open_entry.uid, open_entry.document)

    def _report_script(self, outcome) -> None:
        """The status bar line, the session log, and on a failure or an
        incomplete rollback the OK-only box."""
        from daubed import scripting

        names = {id(entry.document): self._docset.display_name(entry) for entry in self._docset}
        short, lines = scripting.summarise(
            outcome, lambda document: names.get(id(document), "a closed image")
        )
        session_log.at_level(outcome.log_level, short)
        for line in lines:
            session_log.log(line)
        if outcome.detail:
            session_log.log(outcome.detail.rstrip())
        output = outcome.output.rstrip()
        if len(output) > SCRIPT_OUTPUT_LOG_LIMIT:
            output = "(earlier output dropped)\n" + output[-SCRIPT_OUTPUT_LOG_LIMIT:]
        if output:
            session_log.log(f'Script "{outcome.title}" output:\n{output}')
        self._show_status_message(short, 8000)
        if outcome.error or outcome.incomplete:
            title = "Script failed" if outcome.error else "Script not fully rolled back"
            text = "\n\n".join([short, *lines])
            detail = "\n\n".join(part for part in (outcome.detail, output) if part)
            prompts.show_script_failure(self, title, text, detail)

    def show_console(self):
        """Open the Python Console, or raise the one already open, and
        return it. One per window; closing it ends its session."""
        from daubed.script_console import ConsoleSession
        from daubed.ui.addon_host import ScriptOpener
        from daubed.ui.console_window import ConsoleWindow

        console = self._console_window
        # A closed one lingers until its deferred delete; it has no session.
        if console is None or console.session is None:
            console = ConsoleWindow(self, ConsoleSession(opener=ScriptOpener(self, "console")))
            self._console_window = console
            console.destroyed.connect(lambda *_args, gone=console: self._forget_console(gone))
        console.show()
        console.raise_()
        console.activateWindow()
        return console

    def _forget_console(self, console) -> None:
        if self._console_window is console:
            self._console_window = None

    def _console_refusal(self) -> str:
        if self._addons_disabled:
            return SCRIPTS_DISABLED
        if self._operation_running:
            return CONSOLE_BUSY
        if self._macro_recorder.is_recording:
            return STOP_RECORDING_FOR_CONSOLE
        return ""

    def run_console_statement(self, source: str):
        """Run one console input against the open images and return its
        `ScriptOutcome`, or None when no console is open or it was refused.

        The console's single entry point, the window-side half of
        `run_script`: the same commit-then-stop preamble, progress dialog and
        refresh. What differs is reporting. Everything goes to the console's
        pane rather than a box, since a box per typo would make a console
        unusable; the status bar hears only of a change or a failure, and the
        session log only of what needs acting on (a rollback that could not
        finish, an edit made outside undo).
        """
        from daubed import scripting

        console = self._console_window
        session = None if console is None else console.session
        if session is None:
            return None
        console.echo_input(source)
        refusal = self._console_refusal()
        if refusal:
            console.write(refusal)
            return None
        # Before the statement marks each history: a floating piece landed
        # now is the user's own edit, not part of the statement's entry.
        self.canvas.commit_tool()
        # `daub.progress` pumps events, so a playback tick could otherwise
        # walk a layer list `daub.commands` is removing layers from.
        self.stop_playback()
        documents = [open_entry.document for open_entry in self._docset]
        active = self._document
        self._operation_running = True
        try:
            with progress.open_progress(self, "Console") as reporter:
                outcome = session.run(source, documents, active, reporter)
        except BaseException:
            self._operation_running = False
            self._after_history_change()
            self._refresh_script_thumbnails(None)
            raise
        finally:
            self._operation_running = False
        self._record_script_across(outcome)
        self._after_history_change()
        self._refresh_script_thumbnails(outcome)

        names = {id(entry.document): self._docset.display_name(entry) for entry in self._docset}
        short, lines = scripting.summarise(
            outcome, lambda document: names.get(id(document), "a closed image"), "statement"
        )
        if self._console_window is console:
            console.show_result(outcome, short, lines)
        if outcome.changed or not outcome.ok or outcome.incomplete or outcome.bypassed:
            self._show_status_message(short, 8000)
        if outcome.incomplete or outcome.bypassed:
            session_log.at_level(outcome.log_level, short)
            for line in lines:
                session_log.log(line)
        return outcome

    def open_scripts_folder(self) -> bool:
        """Create the scripts folder if it is missing, then show it in the
        system file manager. False, with the reason in the status bar, when
        either step failed."""
        from daubed import scripting

        root = scripting.script_root()
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self._show_status_message(f"Could not create {root}: {error}", 8000)
            return False
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(root))):
            self._show_status_message(f"Could not open {root}", 8000)
            return False
        return True

    def open_project_page(self) -> bool:
        """Open `PROJECT_PAGE_URL` in the system browser. False, with the
        reason in the status bar, when no browser took it."""
        if not QDesktopServices.openUrl(QUrl(PROJECT_PAGE_URL)):
            self._show_status_message(f"Could not open {PROJECT_PAGE_URL}", 8000)
            return False
        return True

    def _build_help_menu(self) -> None:
        menu = self.menuBar().addMenu("&Help")
        self._help_menu = menu
        self._add_action(
            menu, "&Help Contents...", "help-contents", self.show_help_contents,
            "How to use daubED, topic by topic.",
        )
        self._add_action(
            menu, "&Keyboard Shortcuts...", "help-shortcuts", self.show_shortcuts,
            "Every command and the key it is currently on.",
        )
        self._add_action(
            menu, "&Find Command...", "help-command-palette", self.show_command_palette,
            FIND_COMMAND_TIP,
        )
        menu.addSeparator()
        for text, reason in UNBUILT_HELP_ACTIONS:
            self._add_unbuilt(menu, text, reason)
        self._add_action(
            menu, "&Project Page", "help-project-page", self.open_project_page,
            "Open daubED's home page in your web browser.",
        )
        menu.addSeparator()
        self._add_action(
            menu, "View &Licence...", "help-licence", self.show_licence,
            "The full GNU General Public License v3.",
        )
        self._add_action(
            menu, "&Diagnostics...", "help-diagnostics", self.show_diagnostics,
            "System and version info, for a bug report.",
        )
        self._add_action(
            menu, "&Session Log...", "help-session-log", self.show_session_log,
            "What this session has done so far, for a bug report.",
        )
        self._add_action(
            menu, "Perf &Trace...", "help-perf-trace", self.show_perf_trace,
            "Time strokes, effects, repaints and freezes, to find what makes "
            "the program slow on this machine.",
        )
        self._add_action(
            menu, "&About daubED", "help-about", self.show_about,
            "Version and licence.",
        )

    def _apply_menu_roles(self) -> None:
        """Say, for every action, whether macOS may move it to the app menu.

        `QAction` defaults to `TextHeuristicRole`, which matches on the
        action's *text*. Left alone, a command later called "Options..." would
        start relocating with nobody deciding it, and one renamed away from
        the matched words would silently stop. Worst of the three: the greyed
        placeholder items standing in for unbuilt menus go through the
        heuristic too, so a placeholder could be promoted into the application
        menu as though it were real.

        Everything is pinned to `NoRole` and the three genuine relocations are
        then named. Inert off macOS, where Qt ignores the role entirely.
        """
        for action in self.findChildren(QAction):
            action.setMenuRole(QAction.NoRole)
        for command_id, role in MENU_ROLES.items():
            action = self._actions.get(command_id)
            if action is not None:
                action.setMenuRole(role)

    def _add_action(self, menu, text: str, command_id: str, slot, status_tip: str):
        """A menu item whose shortcut comes from the registry, never inline.

        **Every action gets an id**, including the ones that used to carry a
        key and no id: `E&xit` held `Ctrl+Q` and never reached this table, so
        anything enumerating the program's commands would have missed it. That
        is what makes `_actions` the complete table the keybind editor walks.

        The id is also what the toolbar and the panels look an action up by:
        they share the QAction object rather than making their own, so a menu
        item, a button and a shortcut can never disagree about state.
        """
        action = QAction(text, self)
        self._apply_keybind_to(action, command_id)
        action.setStatusTip(status_tip)
        # The descriptive tip, before any sweep can replace it with a reason.
        self._command_tips[command_id] = _TIP_BASELINES.get(command_id, status_tip)
        action.triggered.connect(slot)
        menu.addAction(action)
        self._actions[command_id] = action
        return action

    def _gate(
        self, command_id: str, enabled: bool, reason: str = "", *, without_document: bool = False
    ) -> None:
        """Enable a row, and put `reason` on its status tip while it is greyed.

        The baseline is recorded before the first tip written here, so a row
        greyed by its very first sweep keeps its own tip as the description.
        With nothing open the reason is dropped unless `without_document`, so
        the row shows the shared "open an image" reason instead.
        """
        action = self._actions.get(command_id)
        if action is None:
            return
        baseline = self._command_tips.setdefault(command_id, action.statusTip())
        action.setEnabled(enabled)
        if self._document is None and not without_document:
            reason = ""
        action.setStatusTip(reason if not enabled and reason else baseline)

    def _register_command_menu_icons(self) -> None:
        """Bind static commands to the menu that paints them; reject stale IDs."""
        for command_id, icon_name in ACTION_ICONS.items():
            action = self._actions.get(command_id)
            if action is None:
                raise KeyError(
                    f"ACTION_ICONS names {command_id!r}, which is not a "
                    "command this build has"
                )
            menu = next(
                widget for widget in action.associatedWidgets() if isinstance(widget, QMenu)
            )
            self._menu_icon_actions.setdefault(menu, {})[action] = icon_name

    def _apply_action_icons(self) -> None:
        """Re-ink named art on its menu face; addon art keeps its own colours."""
        from daubed.ui import icons

        for menu in self._menu_icon_actions:
            self._refresh_menu_icons(menu)
        for name, action in self._operation_actions.items():
            spec = self._operation(name).icon
            if spec.startswith(ADDON_ICON_PREFIX):
                action.setIcon(icons.operation_icon(spec))

    def _apply_keybind_to(self, action: QAction, command_id: str) -> None:
        """Put both resolved slots on an action, filtering empty ones.

        An empty sequence is a real state, not a missing one: a command may be
        deliberately unbound, and `QKeySequence()` is how that is said to Qt.
        """
        action.setShortcuts([QKeySequence(key) for key in self.keybinds_for(command_id)])
        self._key_tips.refresh(command_id)

    def keybinds_for(self, command_id: str) -> tuple[str, ...]:
        """The non-empty sequences `command_id` is bound to, primary first.

        For a widget outside the window that honours the user's key for one
        of the window's commands, as the curve editor's own Undo does.
        """
        return command_registry.bound_keys(self._keybinds.get(command_id, ("", "")))

    def apply_keybind(self, command_id: str) -> None:
        """Reapply one command's binding after it has been changed.

        The dialog calls this rather than touching a QAction itself, so there
        is one path from a stored binding to a live shortcut.
        """
        # Tool selection only, by membership rather than by the `tool-` prefix:
        # the size commands share the prefix but select nothing, so they take
        # the one-action path below.
        if command_id.startswith("tool-") and command_id[len("tool-") :] in self._tool_actions:
            # Deliberately not the one-action path: rebinding any one tool can
            # form or dissolve a cycle class, which moves the shortcut off or
            # onto actions other than the one being edited. This also refreshes
            # the Tools panel tooltips, and a tooltip naming a key the command
            # no longer has is worse than none.
            self._rebuild_tool_shortcuts()
            return
        action = self._actions.get(command_id)
        if action is not None:
            self._apply_keybind_to(action, command_id)
        # A macro row's merge can displace Commit's default while the menus are
        # still being built; the constructor words the tip once the strip exists.
        if command_id == "edit-commit" and hasattr(self, "options_strip"):
            self._refresh_finish_tip()

    def _refresh_finish_tip(self) -> None:
        """Word Finish's tooltip around `edit-commit`'s current key, if any."""
        action = self._actions.get("edit-commit")
        key = "" if action is None else command_registry.KEY_JOINER.join(
            key.toString(QKeySequence.NativeText) for key in action.shortcuts()
        )
        named = f" ({key})" if key else ""
        self.options_strip.set_finish_tip(
            f"Land what the tool is holding{named}. Escape discards it."
        )

    def set_keybind(self, command_id: str, slot: int, sequence: str) -> None:
        """Rebind a command, persist it, and apply it now.

        Persisted as **overrides only**: anything matching its shipped default
        is dropped rather than written, so a later build that changes a default
        reaches everyone who has not deliberately moved that key. Storing the
        full table would pin today's defaults into every existing config
        forever, and it would look like the change had simply not happened.

        **Read, mutate, prune, write, against the stored blob rather than
        against `self._keybinds`.** The two agree on every command this build
        has, and disagree on the ones it does not: the live table came out of
        `command_registry.resolve`, which drops a binding no command answers
        to because that table is what the conflict check searches. Pruning it
        would therefore write back a blob those entries had already left, and
        one unrelated rebind would erase every binding the user has for
        anything not loaded this session.

        The key this replaces may be one a displaced shipped default was
        waiting for, which then comes back (live only, never stored).
        """
        self._displaced_defaults.pop((command_id, slot), None)
        pair = list(self._keybinds[command_id])
        pair[slot] = sequence
        self._keybinds[command_id] = tuple(pair)
        self._store_keybind_slots(command_id, (slot,))
        self._drop_duplicate_default(command_id, slot)
        self.apply_keybind(command_id)
        self._show_readmitted(self._readmit_displaced_defaults())
        self._refresh_shortcuts_window()

    def set_keybinds(self, command_id: str, pair: tuple[str, str]) -> None:
        """Reset a whole row, including stored slots suppressed in the live table."""
        for slot in range(command_registry.SLOTS):
            self._displaced_defaults.pop((command_id, slot), None)
        self._keybinds[command_id] = pair
        self.apply_keybind(command_id)
        self._store_keybind_slots(command_id, range(command_registry.SLOTS))
        self._show_readmitted(self._readmit_displaced_defaults())
        self._refresh_shortcuts_window()

    def _show_readmitted(self, command_ids) -> None:
        """Put rows a returning default changed back in step in Preferences."""
        preferences = getattr(self, "_settings_dialog", None)
        if command_ids and preferences is not None:
            preferences.show_keybinds(command_ids)

    def _store_keybind_slots(self, command_id, slots) -> None:
        if self._settings is not None:
            for slot in slots:
                prop = ("keybinds", "secondary_keybinds")[slot]
                stored = getattr(self._settings, prop)
                stored[command_id] = self._keybinds[command_id][slot]
                setattr(self._settings, prop, command_registry.prune_to_overrides(stored, slot))

    def _refresh_shortcuts_window(self) -> None:
        dialog = getattr(self, "_shortcuts_dialog", None)
        if dialog is not None:
            # Preferences is modeless, so both windows can be open at once;
            # without this a rebind here would leave the shortcuts window
            # showing the key it replaced.
            dialog.refresh(self._keybinds)

    @contextlib.contextmanager
    def _tool_progress(self, title: str, cancellable: bool = False):
        """`ToolContext.open_progress`: a bar over a tool's slow render, with
        no Cancel unless the tool asks for one and can unwind from it.

        Holds `_operation_running` meanwhile, saving and restoring it as
        Remap Palette does, since the bar pumps events and an operation
        started from one would edit the document under the render. Playback
        stops first: its timer keeps firing inside the pumped events.
        """
        self.stop_playback()
        running_before = self._operation_running
        self._operation_running = True
        try:
            with progress.open_progress(self, title, cancellable=cancellable) as reporter:
                yield reporter
        finally:
            self._operation_running = running_before

    def _install_tool(self) -> None:
        """Give the canvas a tool and a way to build a context per event.

        A *factory* rather than a context: the colour, the active layer and
        the document itself can all change between one press and the next, so
        anything captured once would be a stale copy of the state the tool is
        meant to act on.
        """
        from daubed.tools.base import ToolContext

        def context():
            if self._document is None:
                return None
            return ToolContext(
                document=self._document,
                invalidate=self.canvas.invalidate,
                palette_index=self.palette_panel.selected_index,
                primary_color=self.colours_panel.primary_color,
                secondary_index=self.palette_panel.secondary_index,
                secondary_color=self.colours_panel.secondary_color,
                show_selection_preview=self._on_selection_preview,
                show_floating_preview=self.canvas.set_floating_block,
                show_offset_preview=self.canvas.set_offset_preview,
                show_transform_frame=self._on_transform_frame,
                show_pixels_in_hand=self.canvas.set_pixels_in_hand,
                show_clone_source=self.canvas.set_clone_source,
                show_handles=self.canvas.set_handles,
                pick_value=self._picked_value,
                return_to_previous_tool=self._request_previous_tool,
                show_text_caret=self.canvas.set_text_caret,
                copy_text=QApplication.clipboard().setText,
                show_status=lambda text: self._show_status_message(text, 5000),
                show_hint=self._set_tool_hint,
                open_progress=self._tool_progress,
                scale=self.canvas.scale,
                symmetry=self._tool_symmetry(),
                ring_axes=self.canvas.ring_axes,
                shift_aspect=self.shift_resize_aspect,
                operation_values=self._tool_operation_values,
            )

        self.canvas.set_context_factory(context)
        # First, so the menu refresh it triggers finds the preview already down.
        self.canvas.stroke_started.connect(self._effect_brush_stroke_started)
        self.canvas.stroke_started.connect(self._update_channel_actions)
        self.canvas.stroke_finished.connect(self._after_stroke)
        # After `_after_stroke`, so its work is on the trace's drag line.
        self.canvas.reconnect_perf_drag_end()
        self.canvas.deselect_requested.connect(self._on_canvas_escape)
        self.canvas.mirror_axes_moved.connect(self._on_mirror_axes_moved)
        self.canvas.preview_rendering_changed.connect(self._on_preview_rendering)
        self.options_strip.finish_requested.connect(self.canvas.commit_tool)
        self.options_strip.field_settled.connect(self._return_focus_to_typing)
        # An option-strip edit and a colour change are the same event for a
        # live tool (both can be what its preview should recompute from), so
        # both funnel into the one seam rather than each getting their own.
        self.options_strip.option_changed.connect(self._tool_options_changed)
        # A strip edit or a colour change re-runs the last gesture; see
        # `_tool_options_changed`.
        self.options_strip.option_changed.connect(self._schedule_rerun)
        self.colours_panel.primary_changed.connect(self._tool_options_changed)
        self.colours_panel.secondary_changed.connect(self._tool_options_changed)
        self.palette_panel.strip.selected.connect(self._tool_options_changed)
        self.palette_panel.strip.secondary.connect(self._tool_options_changed)
        self.colours_panel.primary_changed.connect(self._schedule_rerun)
        self.colours_panel.secondary_changed.connect(self._schedule_rerun)
        self.palette_panel.strip.selected.connect(self._schedule_rerun)
        self.palette_panel.strip.secondary.connect(self._schedule_rerun)
        # Paste's enabled state can now be true because of the *system*
        # clipboard alone (`system_clipboard_has_image`), and that can change
        # from outside this program entirely: another application copying
        # something while daubED sits unfocused. Every other path that
        # refreshes clipboard gating is triggered by something happening
        # inside this window; without this connection an external copy would
        # leave Paste stale until some unrelated action happened to refresh
        # it, which is not "wired up", it is "usually seems to work".
        QApplication.clipboard().dataChanged.connect(self._update_clipboard_actions)
        # The shared combine mode first: it is a class attribute rather than
        # anything an instance holds, so putting it in place before the tool
        # is chosen means a selection tool opening as the startup tool shows
        # the right mode on its first paint rather than after a refresh.
        self._apply_default_selection_mode()
        self.tools_panel.set_view_tools_visible(self.show_view_tools)
        self.select_tool(self.startup_tool)
        self._restore_tool_defaults()
        self._apply_selection_shade()
        self._apply_zoom_interpolation()
        self._apply_onion_preferences()
        self._apply_tiling_lattice()
        self._apply_wheel_bindings()
        self._apply_constrain_modifier()
        self.canvas.set_tool_size_handler(self.adjust_tool_size)
        self.canvas.set_footprint_preview(self.brush_outline)
        self.canvas.set_tool_icon_cursor(self.tool_icon_cursor)
        self._apply_default_colours()
        self._apply_tool_icon_size(
            self._settings.tool_icon_size if self._settings is not None
            else DEFAULT_TOOL_ICON_SIZE
        )
        from daubed.ui import themes

        # Resolved, not raw: an imported theme's file may have gone, which must
        # not stop the window building. The stored name stays, so the theme
        # comes back with its file.
        self._apply_window_theme(
            themes.by_name(self._settings.window_theme).name
            if self._settings is not None
            else "system"
        )

    def _return_focus_to_typing(self, field) -> None:
        """An option-strip edit ended while the Text tool types: give the
        canvas its focus back. Clicking a strip field takes the focus (a spin
        box needs it to be typed into), and without this the next letter
        would reach the window's shortcuts: "type, tick Bold, type p" would
        pick the Pencil and land the text. A spin box gets it back only once
        its own typing is finished, never per keystroke.

        Only while the focus is still on `field` (or nowhere): a spin box
        also finishes on focus-out, so a click from Size into Line spacing
        settles Size after the focus has moved, and taking it then would type
        the digits meant for Line spacing into the text. A field no longer in
        the strip is one a rebuild is destroying, never asked anything."""
        if not self.canvas.tool_wants_text_input:
            return
        if not any(field is shown for shown in self.options_strip.fields.values()):
            return
        self._return_focus_to_canvas(field)

    def _return_focus_to_canvas(self, field) -> None:
        """Refocus the canvas after `field` finished an edit, only while the
        focus is still on it (or nowhere): a field also finishes on focus-out,
        and taking the focus then would steal it from where the user clicked."""
        focus = QApplication.focusWidget()
        if focus is None or focus is field or field.isAncestorOf(focus):
            self.canvas.setFocus(Qt.OtherFocusReason)

    def _tool_options_changed(self, *_args) -> None:
        """An option-strip edit or a colour change reached the active tool.

        Safe to call with nothing live: `Tool.options_changed`'s own contract
        makes this a no-op then, so the guard on it below is an early exit for
        the common case, not correctness. `*_args` absorbs whichever signal
        fired it (the Colours panel's `primary_changed`/`secondary_changed`
        (tuple), the palette strip's `selected`/`secondary(int)`, or the
        strip's own argument-free `option_changed`), so one slot serves all
        of them.

        **`refresh()` runs unconditionally, live tool or not.** A value can
        reach the active tool by a route other than the strip's own field (a
        Settings default edit through `set_tool_option_default`), and the
        strip must then show it.

        **The re-run of the last gesture is a separate connection**
        (`_schedule_rerun`), made for the strip and the four colour signals
        but not for Settings defaults (`set_tool_option_default`), which this
        slot also hears: a default is for later gestures. A colour change
        re-colours the last fill; the Wand compares its inputs, finds them
        unchanged and declines.
        """
        self.options_strip.refresh()
        # Before the live-tool exit: a size edit on the (never live) Brush
        # must still resize the footprint outline.
        self.canvas.refresh_tool_footprint()
        # Before it too: defensive, the size keys follow the strip's enabled state.
        self._update_tool_size_actions()
        # The Effect combo may have moved to an effect with no settings to open.
        self._update_effect_brush_settings_action()
        if not self.canvas.tool_is_live:
            return
        context = self.canvas.tool_context()
        if context is None:
            return
        tool = self.canvas.tool
        if tool is not None:
            tool.options_changed(context)
            if not tool.is_live:
                # The edit landed what the tool held (Liquify's Sampling or Edge), so
                # Undo, Finish and the History panel follow as after a stroke.
                self.canvas.stroke_finished.emit()

    def is_busy(self) -> bool:
        """Whether an operation is running or a modal dialog is up: a state
        whose nested event loop can deliver events that must not act on the
        document yet.

        One test for every caller (the file-open relay's hold and release, a
        deferred re-run) so they cannot disagree about what "busy" means.
        """
        return self._operation_running or QApplication.activeModalWidget() is not None

    def _schedule_rerun(self, *_args) -> None:
        """An options-strip edit or a drawing-colour change: restart the timer
        that re-runs the active tool's last gesture. `*_args` absorbs the
        colour signals' value, as `_tool_options_changed`'s does.

        At once while the expected cost (the tool's own `rerun_cost_ms` plus
        this window's refresh after the last re-run) fits
        `RERUN_SYNC_BUDGET_MS`, otherwise after `RERUN_SETTLE_MS` with no
        further edit, so a slider dragged across a large image floods when it
        stops rather than once per tick. Both figures are measured as the
        program runs, on the user's own machine. The refresh figure carries
        over between documents and corrects itself after one re-run.
        """
        tool = self.canvas.tool
        if tool is None:
            return
        expected = tool.rerun_cost_ms + self._rerun_refresh_ms
        self._rerun_timer.start(
            0 if expected <= RERUN_SYNC_BUDGET_MS else RERUN_SETTLE_MS
        )

    def _rerun_last_gesture(self) -> None:
        """The re-run timer's slot: `Tool.rerun_last`, then the refresh a
        tool-driven selection change needs.

        **Never inside another edit.** While `is_busy` it re-arms and returns,
        and polls because a modal closing emits nothing. Without that the
        timer fires inside any pumped loop, a macro's progress among them, and
        a macro takes the Wand's click item as its identity mark: replacing
        that item would leave the mark unfindable, so the macro's entry would
        fold the whole undo list and its rollback would undo everything.
        Everything else that ends the window (a press, an Undo, a tool switch,
        a document swap) the tool checks again itself when this fires.
        """
        if self.is_busy():
            self._rerun_timer.start(RERUN_SETTLE_MS)
            return
        tool = self.canvas.tool
        if self._document is None or tool is None or self.canvas.tool_is_live:
            return
        context = self.canvas.tool_context()
        if context is None or not tool.rerun_last(context):
            return
        started = time.perf_counter()
        self._after_stroke()
        self._rerun_refresh_ms = (time.perf_counter() - started) * 1000.0

    def _flush_pending_rerun(self) -> None:
        """Run a re-run still waiting on its timer now, for a save about to
        write, a close about to ask whether anything is dirty, or a tool or
        document switch about to end the re-tune window.

        `_commit_pending_delay`'s arrangement, and called beside it: `.daub`
        keeps the selection, so a save inside the settle delay would write the
        one from before the edit and the document would go dirty a moment
        later, when the timer landed the re-run on top of the saved item. A
        switch would otherwise drop the edit with nothing said.

        **Commands do not flush.** One run inside the delay acts on the
        selection still drawn, which is what the user sees, and ends the
        window as any recorded edit does.
        """
        if self._rerun_timer.isActive():
            self._rerun_timer.stop()
            self._rerun_last_gesture()

    def commit_or_deselect(self) -> None:
        """Enter: land whatever the active tool holds, then decide whether
        that also means finishing with the selection.

        **Whether the tool declares `deselects_on_commit` is read before
        `commit_tool()` runs**, because committing is what makes
        `tool_is_live` false: reading it afterwards would always see a tool
        that no longer looks live, regardless of what it declared.

        Falls through to `deselect()` unchanged for every tool that has not
        opted out, so Ctrl+D and the canvas's own Escape-with-nothing-live
        path keep deselecting exactly as they always have; only Enter's own
        behaviour changes here.

        **Enter also ends the re-tune window**, as Finish does in
        Paint.NET: a pending re-run lands first, then the tool forgets
        its last gesture, so the next fill's colour can be picked without
        re-colouring the last fill. That is why the action is enabled while
        `Tool.has_rerun` holds, with nothing live and nothing selected.
        """
        self._flush_pending_rerun()
        tool = self.canvas.tool
        if tool is not None:
            tool.forget_rerun()
        keep_selection = (
            self.canvas.tool_is_live
            and tool is not None
            and not tool.deselects_on_commit
        )
        self.canvas.commit_tool()
        if not keep_selection:
            self.deselect()
        # Greys Enter once the window is gone, whichever way this went.
        self._update_selection_actions()

    def place_text(self) -> None:
        """Place Text (`edit-place-text`, Ctrl+Return): land the Text tool's text
        and leave the selection alone, which Enter does not (`commit_or_deselect`).

        Its own command because Return types a new line while typing; the
        canvas never claims it, so it stays rebindable and in the menu.
        Refuses quietly unless Text is the tool and live, the state the
        action is enabled for, in case a stale enabled state lets one through.
        """
        if not self._text_is_live():
            return
        self.canvas.commit_tool()
        self._update_selection_actions()

    def _text_is_live(self) -> bool:
        tool = self.canvas.tool
        return tool is not None and tool.name == "text" and self.canvas.tool_is_live

    def keyPressEvent(self, event) -> None:
        """An Escape no widget in the window wanted cancels a live tool or
        stops playback, as the canvas's own Escape does, but never deselects.

        **Only a declined key arrives here.** Qt offers a key to the focused
        widget and then to each parent while it stays unaccepted, so this
        sees an Escape only after every widget on the focus path passed on
        it: a button, a spin box, a closed combo, a docked panel's list. That
        is the "never steal it" property for free. A widget that uses Escape
        itself keeps it (the document strip's drag cancel, an item view's
        rename editor), and so does a popup (an open combo's list, a group
        menu), which is a separate window that takes the key and closes.

        **Not a shortcut and not an application event filter.** A shortcut is
        matched at `ShortcutOverride`, before any widget's own key handler, so
        it would pre-empt the canvas's Escape and the strip's drag cancel; an
        application filter sees the key before the focused widget, so it would
        take Escape from an open popup. So Escape has no command-registry row
        here either, the same as on the canvas.

        **Never a deselect.** With nothing to cancel the canvas's Escape means
        Deselect, a recorded edit, but a key a spin box merely declined must
        not edit the document: leaving the Size field inside a selection
        would lose the selection. A second Escape on the canvas still
        deselects. Stopping playback is not an edit, so it stays.

        **The strip alone also drops a multi-selection of images**, which
        edits no document. A thumbnail click moves focus into the strip's
        scroll area, which declines Escape, so without this the natural
        "Ctrl-click thumbnails, press Escape" would never collapse anything.
        Any other control stays cancel-only: an Escape in a spin box must not
        drop a group.

        **A floating dock or toolbar is its own window**, where Qt's key
        propagation stops, so an Escape there never reaches this. Covering it
        would need a hook per floating window, which should call this same
        `cancel_on_escape`.
        """
        if event.key() == Qt.Key_Escape:
            if self.canvas.cancel_on_escape():
                event.accept()
                return
            focus = QApplication.focusWidget()
            if (
                focus is not None
                and self.document_strip.isAncestorOf(focus)
                and self._collapse_image_selection()
            ):
                event.accept()
                return
        super().keyPressEvent(event)

    def _on_canvas_escape(self) -> None:
        """The canvas's Escape with nothing to cancel: one thing per press.
        A pixel selection is deselected first (recorded); with none, a
        multi-selection of images drops to the active one (not recorded)."""
        document = self._document
        if (
            document is not None
            and document.selection is None
            and self._collapse_image_selection()
        ):
            return
        self.deselect()

    def _apply_selection_shade(self) -> None:
        """Push the stored wash colour to the canvas.

        The canvas keeps a working default of its own, so a window built with
        `settings=None` (which is most of the test suite, and the honest
        state for a window nobody asked to persist) still shades. This only
        overrides it when there is a stored preference to override it with.
        """
        if self._settings is None:
            return
        self.canvas.set_shade_colour(self._settings.selection_shade_colour or None)

    def _apply_zoom_interpolation(self) -> None:
        """Push the stored interpolation mode to the canvas.

        The canvas keeps its own "auto" default, the same way it keeps a
        default wash colour, so a window built with `settings=None` still
        renders correctly; this only overrides it when there is a stored
        preference to override it with.
        """
        if self._settings is None:
            return
        self.canvas.set_zoom_interpolation(self._settings.zoom_interpolation)

    def _apply_wheel_bindings(self) -> None:
        """Push the stored wheel bindings to the canvas.

        The canvas starts on the shipped defaults, so a window built with
        `settings=None` wheels correctly without this.
        """
        if self._settings is None:
            return
        self.canvas.set_wheel_bindings(self._settings.wheel_bindings)

    def _apply_constrain_modifier(self) -> None:
        """Push the stored Constrain key to the canvas, which starts on Shift."""
        if self._settings is None:
            return
        self.canvas.set_constrain_modifier(self._settings.constrain_modifier)

    def _apply_default_colours(self) -> None:
        """Push the stored default colour pair to the Colours panel, and start
        the session on it.

        The panel keeps its own black/white default, so a window built with
        `settings=None` still resets to something sane. The identical
        reasoning `_apply_selection_shade` above uses.

        **Both halves, not just Reset's target.** Pushing only the target left
        every session drawing with the panel's built-in opaque black until
        Reset was pressed. The colour dialog opens on the stored default, so
        someone who only lowered its alpha saw no change at all and read it as
        the alpha being ignored.
        """
        if self._settings is None:
            return
        from daubed.ui.colours_panel import parse_hex_input

        self.colours_panel.set_default_primary(
            parse_hex_input(self._settings.default_primary_colour)
        )
        self.colours_panel.set_default_secondary(
            parse_hex_input(self._settings.default_secondary_colour)
        )
        self.colours_panel.reset_to_defaults()

    @property
    def selection_shade_colour(self) -> str:
        """The stored wash colour, or the canvas's own default with no store."""
        if self._settings is None:
            return DEFAULT_SELECTION_SHADE_COLOUR
        return self._settings.selection_shade_colour

    @property
    def document_thumbnail_size(self) -> int:
        """The stored thumbnail box, or the strip's own default with no store."""
        if self._settings is None:
            return DEFAULT_THUMBNAIL_BOX
        return self._settings.document_thumbnail_size

    def set_document_thumbnail_size(self, box: int) -> None:
        """Change the thumbnail size, persist it, and show it now.

        The dialog goes through here rather than writing the setting and
        poking the strip itself, so a window with no settings store still
        shows the change instead of silently ignoring it.
        """
        self.document_strip.set_thumbnail_box(box)
        if self._settings is not None:
            self._settings.document_thumbnail_size = box

    @property
    def layer_thumbnail_size(self) -> int:
        """The Layers panel's thumbnail box as it is showing, 0 for Off.

        Read from the panel, which is what a window with no store shows too.
        """
        return self.layers_panel.thumbnail_box

    def set_layer_thumbnail_size(self, box: int) -> None:
        """Change the Layers panel's thumbnail size (0 for Off), persist it,
        and show it now. Panel first, so a window with no store still shows
        the change."""
        self.layers_panel.set_thumbnail_box(box)
        if self._settings is not None:
            self._settings.layer_thumbnail_size = self.layers_panel.thumbnail_box

    @property
    def tool_icon_size(self) -> int:
        """The size the Tools dock is drawing at, read from the dock itself.

        Not from the settings store: a window with no store still has a size
        it is actually showing, and the dialog's combo has to open on that
        rather than on what a store it does not have would have said.
        """
        return self.tools_panel.icon_size()

    @property
    def window_theme(self) -> str:
        """The active theme's name, read from the application, not from a
        second copy of it this window would have to keep in step."""
        from daubed.ui import themes

        return themes.active_name()

    def set_selection_shade_colour(self, colour: str) -> None:
        """Change the wash colour, persist it, and show it now.

        The dialog goes through here rather than writing the setting and
        poking the canvas itself, so there is one path from the preference to
        the pixels, and so a window with no settings store still shows the
        change instead of silently ignoring it.
        """
        colour = colour or ""
        if self._settings is not None:
            self._settings.selection_shade_colour = colour
        self.canvas.set_shade_colour(colour or None)

    @property
    def zoom_interpolation(self) -> str:
        """The stored interpolation mode, or the default with no store."""
        if self._settings is None:
            return DEFAULT_ZOOM_INTERPOLATION
        return self._settings.zoom_interpolation

    def set_zoom_interpolation(self, mode: str) -> None:
        """Change the interpolation mode, persist it, and show it now.

        The dialog goes through here rather than writing the setting and
        poking the canvas itself, the same shape as
        `set_selection_shade_colour`, for the same reason.
        """
        if self._settings is not None:
            self._settings.zoom_interpolation = mode
        self.canvas.set_zoom_interpolation(mode)

    @property
    def levels_gamma_numbering(self) -> str:
        """How Levels' Gamma box is numbered, or the default with no store."""
        if self._settings is None:
            return DEFAULT_LEVELS_GAMMA_NUMBERING
        return self._settings.levels_gamma_numbering

    def set_levels_gamma_numbering(self, mode: str) -> None:
        """Change how the next Levels dialog numbers its Gamma box, and persist
        it. A modal one cannot be open; the Effect Brush's Levels window takes
        it when next activated."""
        if mode not in LEVELS_GAMMA_NUMBERINGS:
            raise ValueError(
                f"unknown Levels gamma numbering {mode!r}; expected one of "
                f"{', '.join(LEVELS_GAMMA_NUMBERINGS)}"
            )
        if self._settings is not None:
            self._settings.levels_gamma_numbering = mode

    # ------------------------------------------------------------------
    # Frame View
    # ------------------------------------------------------------------

    def _set_symmetry_flag(self, field: str, enabled: bool) -> None:
        """One of the mirror toggles. The next stroke's press reads it.

        Each also reaches a live tool through `symmetry_changed`, so a
        pending shape, curve, text or gradient updates at once. Not through
        `_tool_options_changed`, which would reach Move's `options_changed`
        and repeat its fallback message over a floating piece.
        """
        self.canvas.set_symmetry(
            replace(self.canvas.symmetry, **{field: bool(enabled)})
        )
        self._symmetry_reaches_live_tool()
        self._note_edge_wrap()

    def _tile_mode(self) -> tuple[bool, bool]:
        """The View > Tiling mode as `(horizontal, vertical)`."""
        symmetry = self.canvas.symmetry
        return (symmetry.tile_horizontal, symmetry.tile_vertical)

    def set_tile_mode(self, horizontal: bool, vertical: bool) -> None:
        """View > Tiling's None / Horizontal / Vertical / Both. Both flags in
        one `replace`, so the live tool and the edge-wrap note hear of it
        once; the ring follows through the canvas's own symmetry."""
        axes = (bool(horizontal), bool(vertical))
        action = self._tile_mode_actions.get(axes)
        if action is not None and not action.isChecked():
            action.setChecked(True)
        if axes == self._tile_mode():
            return
        self.canvas.set_symmetry(
            replace(self.canvas.symmetry, tile_horizontal=axes[0], tile_vertical=axes[1])
        )
        self._on_tiling_toggled(False)
        self._symmetry_reaches_live_tool()
        self._note_edge_wrap()

    def _tool_symmetry(self) -> Symmetry:
        """The symmetry tools paint with: the canvas's, minus tiling while
        No Overpainting is ticked. **The one seam for that option**: the
        canvas keeps the real mode, so its ring still shows, while nothing a
        tool paints wraps or repeats."""
        symmetry = self.canvas.symmetry
        if self.tile_no_overpaint and (symmetry.tile_horizontal or symmetry.tile_vertical):
            return replace(symmetry, tile_horizontal=False, tile_vertical=False)
        return symmetry

    @property
    def show_tile_copies(self) -> bool:
        """Whether View > Tiling shows the copies its mode lays out."""
        if self._settings is None:
            return self._unsaved_show_tile_copies
        return self._settings.show_tile_copies

    @property
    def dialog_tile_copies(self) -> bool:
        """Whether an effect dialog's Tiled box opens ticked."""
        if self._settings is None:
            return self._unsaved_dialog_tile_copies
        return self._settings.dialog_tile_copies

    def set_dialog_tile_copies(self, enabled: bool) -> None:
        """Persist whether the next effect dialog's Tiled box opens ticked."""
        if self._settings is None:
            self._unsaved_dialog_tile_copies = bool(enabled)
        else:
            self._settings.dialog_tile_copies = bool(enabled)

    def set_show_tile_copies(self, enabled: bool) -> None:
        """Persist, show or hide the copies, and tick the menu: a settings
        import calls this directly rather than through the menu."""
        enabled = bool(enabled)
        if self._settings is not None:
            self._settings.show_tile_copies = enabled
        else:
            self._unsaved_show_tile_copies = enabled
        self.canvas.set_tiling_enabled(enabled)
        action = getattr(self, "_tiling_action", None)
        if action is not None and action.isChecked() != enabled:
            action.setChecked(enabled)
        self._on_tiling_toggled(enabled)

    @property
    def tile_no_overpaint(self) -> bool:
        """Whether tile copies are view-only (`_tool_symmetry`)."""
        if self._settings is None:
            return self._unsaved_tile_no_overpaint
        return self._settings.tile_no_overpaint

    def set_tile_no_overpaint(self, enabled: bool) -> None:
        """Persist and apply No Overpainting, and tick the menu. Reaches a
        live tool the way a mode change does, since its copies come or go."""
        enabled = bool(enabled)
        if self._settings is not None:
            self._settings.tile_no_overpaint = enabled
        else:
            self._unsaved_tile_no_overpaint = enabled
        action = getattr(self, "_no_overpaint_action", None)
        if action is not None and action.isChecked() != enabled:
            action.setChecked(enabled)
        # The lattice lines mark repeats that painting no longer makes.
        self.canvas.set_lattice_enabled(not enabled)
        self._symmetry_reaches_live_tool()
        self.canvas.refresh_tool_footprint()
        self._note_edge_wrap()

    def _note_edge_wrap(self) -> None:
        """Say so when a tiled axis's edges go from wrapping to not wrapping,
        whatever moved them: a toggle, Tiling Settings, a document switch or a
        size change. Only on the change, so a deliberate non-dividing repeat
        is not repeated at every edit."""
        document = self._document
        size = document.size if document is not None else Size(0, 0)
        symmetry = self.canvas.symmetry
        if self.tile_no_overpaint:
            # Nothing wraps, so say nothing, and keep the last state shown so
            # unticking still names an axis that has stopped wrapping since.
            return
        now = edge_wraps(symmetry, size)
        went = tuple(was and not is_ for was, is_ in zip(self._edge_wraps, now))
        self._edge_wraps = now
        if any(went):
            self._show_status_message(
                edge_wrap_note(symmetry, size, went)
                + " Change it in View > Tiling > Tiling Settings.",
                5000,
            )

    def _symmetry_reaches_live_tool(self) -> None:
        """Tell a live tool the mirror or tiling setting changed, so a pending
        shape, curve, text or gradient redraws its copies now rather than at
        the next pointer move."""
        if not self.canvas.tool_is_live:
            return
        context = self.canvas.tool_context()
        tool = self.canvas.tool
        if context is not None and tool is not None:
            tool.symmetry_changed(context)

    def _on_mirror_axes_moved(self, axes: MirrorAxes, axis: str) -> None:
        """A knob drag moved a line: write it to the active entry at once and
        say where it is.

        **Written on every move, not saved off the canvas on switch-away** the
        way zoom and scroll are: `_adopt_document` never saves the outgoing
        entry's view state, so a line saved on leaving would be lost the
        moment a second file opened.
        """
        entry = self._docset.active
        if entry is not None:
            entry.mirror_axes = axes
        document = self._document
        if document is not None:
            size = document.size
            x2, y2 = axes.lines(size)
            name, letter, line2, extent = (
                ("Vertical", "x", x2, size.w) if axis == "x" else ("Horizontal", "y", y2, size.h)
            )
            centre = " (centre)" if line2 == extent else ""
            self._show_status_message(
                f"{name} mirror line at {letter} {line2 / 2:g}{centre}", 5000
            )
        self._symmetry_reaches_live_tool()

    def centre_mirror_lines(self) -> None:
        """View > Mirror > Centre Mirror Lines: both lines back on the image's centre,
        for this image. A no-op while they already are."""
        if self.canvas.symmetry.axes == CENTRED:
            return
        self.canvas.set_symmetry(replace(self.canvas.symmetry, axes=CENTRED))
        entry = self._docset.active
        if entry is not None:
            entry.mirror_axes = CENTRED
        self._show_status_message("Mirror lines centred.", 5000)
        self._symmetry_reaches_live_tool()

    def _tiling_settings_command(self) -> None:
        """Edit the tiling intervals, shift and anchor. OK stores the first
        three for the next launch and the anchor on this image only; the tiling
        mode is never stored."""
        from daubed.tools.fill import FillTool
        from daubed.tools.gradient import GradientTool
        from daubed.tools.line import LineTool
        from daubed.tools.shapes import ShapesTool
        from daubed.tools.stroke import StrokeTool
        from daubed.tools.text import TextTool
        from daubed.ui.tiling_dialog import LIMIT_DAB, LIMIT_FILL, NO_LIMIT, TilingDialog

        document = self._document
        size = document.size if document is not None else Size(0, 0)
        tool = self.canvas.tool
        reach = tool.reach() if isinstance(tool, StrokeTool) else None
        limit = LIMIT_DAB
        if isinstance(tool, FillTool):
            reach, limit = 0, LIMIT_FILL
        elif isinstance(tool, (ShapesTool, LineTool, TextTool, GradientTool)):
            reach, limit = 0, NO_LIMIT
        dialog = TilingDialog(
            self.canvas.symmetry, size, reach, self,
            limit=limit, no_overpaint=self.tile_no_overpaint,
        )
        if dialog.exec_() == QDialog.Accepted:
            result = dialog.result_symmetry()
            self.canvas.set_symmetry(result)
            entry = self._docset.active
            if entry is not None:
                entry.lattice_anchor = result.anchor
            if self._settings is not None:
                self._settings.tiling_lattice = TilingLattice(
                    result.interval_horizontal,
                    result.interval_vertical,
                    result.shift,
                    result.count_horizontal,
                    result.count_vertical,
                )
            self._symmetry_reaches_live_tool()
            self._note_edge_wrap()

    def _set_frame_view(self, enabled: bool) -> None:
        """The canvas shows one frame, and the Layers panel shows its frame
        row, together."""
        self.canvas.set_frame_view_enabled(enabled)
        self.layers_panel.set_frame_view(enabled)
        self._update_frame_actions()
        self._sync_image_stats_dialog()

    def _update_frame_actions(self) -> None:
        """Previous/Next Frame and Play need Frame View and two frames; Onion
        Skin needs Frame View, since that is the only place it shows."""
        can_step = self.layers_panel.can_step_frames
        # Frame View going off, or the frames dropping below two, ends playback.
        if not can_step:
            self.stop_playback()
        stepping = TOO_FEW_FRAMES_REASON if self.layers_panel.frame_view_enabled else FRAME_VIEW_OFF
        for key in ("frame-first", "frame-prev", "frame-next", "frame-last", "frame-play"):
            self._gate(key, can_step, stepping)
        self._gate(
            "view-onion-skin",
            self._document is not None and self.canvas.frame_view_enabled,
            FRAME_VIEW_OFF,
        )

    def step_frame(self, delta: int) -> None:
        """Select the frame `delta` away in the Layers panel, which repaints
        the canvas through `active_layer_changed`."""
        self.layers_panel.step_frame(delta)

    def select_end_frame(self, last: bool) -> None:
        """First/Last Frame: the ends of the visible frames, never wrapping,
        selected through the Layers panel the same way `step_frame` is."""
        if not self.layers_panel.can_step_frames:
            return
        frames = frame_sequence(self._document)
        self.layers_panel.select_layer(frames[-1] if last else frames[0])

    @property
    def is_playing(self) -> bool:
        return self._play_action.isChecked()

    def stop_playback(self) -> None:
        """Stop playback, if it is running, and show the active frame again."""
        if "frame-play" in self._actions:
            self._play_action.setChecked(False)

    def _set_playing(self, playing: bool) -> None:
        """Start or stop playback: a timer walking the canvas's displayed-layer
        override through the frames. The active layer and history never move.

        It loops forever whatever the document's loop count says: this is a
        preview of the frames, not of how many times a viewer repeats them.
        """
        self.layers_panel.set_play_checked(playing)
        if playing and self._effect_brush_window is not None:
            self._effect_brush_window.hide_preview()
        document = self._document
        if not playing or document is None or not self.layers_panel.can_step_frames:
            self._playback_timer.stop()
            self._playback_mark = None
            self.canvas.set_displayed_layer(None)
            if playing:
                self._play_action.setChecked(False)
            return
        self._playback_mark = self._playback_state()
        # The canvas takes focus so a floating dock that had it cannot keep Escape.
        self.canvas.setFocus()
        active = document.active_index
        first = (
            active
            if frame_position(document, active) is not None
            else frame_step(document, active, +1)
        )
        self._show_playback_frame(first)

    def _advance_playback(self) -> None:
        """One tick: show the frame after the one showing."""
        if not self.is_playing:
            return
        document = self._document
        shown = self.canvas.displayed_layer
        following = (
            None if document is None or shown is None else frame_step(document, shown, +1)
        )
        if following is None:
            self.stop_playback()
            return
        self._show_playback_frame(following)

    def _show_playback_frame(self, index: int) -> None:
        self.canvas.set_displayed_layer(index)
        self._playback_timer.start(playback_delay(self._document.layers[index]))

    def _playback_state(self) -> tuple:
        """The document and the ends of its history: any edit, undo or swap
        moves one of them. Lengths alone miss a push at the item cap. By
        identity, since a `Document` compares by value."""
        document = self._document
        if document is None:
            return (None,)
        undo = document.history.undo_items()
        redo = document.history.redo_items()
        return (
            id(document),
            len(undo),
            len(redo),
            id(undo[-1]) if undo else None,
            id(redo[-1]) if redo else None,
        )

    def _set_onion_enabled(self, enabled: bool) -> None:
        self.canvas.set_onion_skin(replace(self.canvas.onion_skin, enabled=bool(enabled)))
        self.layers_panel.set_onion_checked(enabled)

    def onion_preference(self, name: str) -> int | bool:
        """One of `ONION_PREFERENCES` as the canvas is using it, opacity in
        percent. Read from the canvas, so a window with no store answers too."""
        onion = self.canvas.onion_skin
        if name == "opacity":
            return round(onion.opacity * 100)
        if name not in ONION_PREFERENCES:
            raise ValueError(f"unknown onion preference {name!r}")
        return getattr(onion, name)

    def set_onion_preference(self, name: str, value: int | bool) -> None:
        """Change one onion setting, persist it, and show it now. Counts and
        opacity are clamped to their ranges."""
        if name in ("before", "after"):
            value = max(MIN_ONION_COUNT, min(MAX_ONION_COUNT, int(value)))
            shown = value
        elif name == "opacity":
            value = max(MIN_ONION_OPACITY, min(MAX_ONION_OPACITY, int(value)))
            shown = value / 100.0
        elif name in ("tint", "wrap"):
            value = shown = bool(value)
        else:
            raise ValueError(f"unknown onion preference {name!r}")
        if self._settings is not None:
            setattr(self._settings, f"onion_{name}", value)
        self.canvas.set_onion_skin(replace(self.canvas.onion_skin, **{name: shown}))

    def _apply_onion_preferences(self) -> None:
        """Push the stored onion settings to the canvas, keeping the toggle.
        With no store the canvas keeps `OnionSkin`'s own defaults."""
        if self._settings is None:
            return
        settings = self._settings
        self.canvas.set_onion_skin(
            replace(
                self.canvas.onion_skin,
                before=settings.onion_before,
                after=settings.onion_after,
                opacity=settings.onion_opacity / 100.0,
                tint=settings.onion_tint,
                wrap=settings.onion_wrap,
            )
        )

    def _apply_tiling_lattice(self) -> None:
        """Push the stored tiling intervals, shift and copy counts to the
        canvas, leaving the tiling mode at None. With no store the canvas keeps
        `NO_SYMMETRY`."""
        if self._settings is None:
            return
        lattice = self._settings.tiling_lattice
        self.canvas.set_symmetry(
            replace(
                self.canvas.symmetry,
                interval_horizontal=lattice.across,
                interval_vertical=lattice.down,
                shift=lattice.shift,
                count_horizontal=lattice.count_across,
                count_vertical=lattice.count_down,
            )
        )

    @property
    def wheel_bindings(self) -> dict[str, str]:
        """The stored wheel action per modifier slot, or the defaults with no
        store."""
        if self._settings is None:
            return dict(DEFAULT_WHEEL_BINDINGS)
        return self._settings.wheel_bindings

    def set_wheel_binding(self, slot: str, action: str) -> None:
        """Rebind one wheel slot, persist it, and apply it now.

        Persisted as **overrides only**, like `set_keybind`: an action equal to
        the slot's shipped default removes the stored key rather than writing
        it, so a later build that changes a default still reaches this user.
        The decision is made here because here is where the default is known;
        the store's own setter stays ignorant of defaults.
        """
        if slot not in DEFAULT_WHEEL_BINDINGS:
            raise ValueError(
                f"unknown wheel slot {slot!r}; expected one of "
                f"{', '.join(DEFAULT_WHEEL_BINDINGS)}"
            )
        if action not in WHEEL_ACTIONS:
            raise ValueError(
                f"unknown wheel action {action!r}; expected one of "
                f"{', '.join(WHEEL_ACTIONS)}"
            )
        if self._settings is None:
            slots = self.canvas.wheel_bindings
            slots[slot] = action
        else:
            if action == DEFAULT_WHEEL_BINDINGS[slot]:
                self._settings.clear_wheel_binding(slot)
            else:
                self._settings.set_wheel_binding(slot, action)
            slots = self._settings.wheel_bindings
        self.canvas.set_wheel_bindings(slots)

    @property
    def constrain_modifier(self) -> str:
        """The Constrain key's name: what the canvas holds, stored or not."""
        return self.canvas.constrain_modifier

    def set_constrain_modifier(self, name: str) -> None:
        """Rebind the Constrain key, persist it as an override only, and apply it now."""
        if name not in CONSTRAIN_MODIFIERS:
            raise ValueError(
                f"unknown constrain key {name!r}; expected one of "
                f"{', '.join(CONSTRAIN_MODIFIERS)}"
            )
        if self._settings is not None:
            if name == DEFAULT_CONSTRAIN_MODIFIER:
                self._settings.clear_constrain_modifier()
            else:
                self._settings.set_constrain_modifier(name)
        self.canvas.set_constrain_modifier(name)

    @property
    def open_zoom_mode(self) -> str:
        """The stored default zoom for a newly-opened document, or the
        default with no store."""
        if self._settings is None:
            return DEFAULT_OPEN_ZOOM_MODE
        return self._settings.open_zoom_mode

    def set_open_zoom_mode(self, mode: str) -> None:
        """Persist the preference. Nothing to apply now, the same reason
        `set_open_indexed_as_truecolour` states for itself: it is read at
        the next `New`, `Open` or `Open Recent`, not pushed anywhere now."""
        if self._settings is not None:
            self._settings.open_zoom_mode = mode

    @property
    def recent_limit(self) -> int:
        """How many recent files Open Recent shows, or the default with no store."""
        if self._settings is None:
            return DEFAULT_RECENT_LIMIT
        return self._settings.recent_limit

    def set_recent_limit(self, limit: int) -> None:
        """Persist the preference. Read at the next open of the submenu."""
        if self._settings is not None:
            self._settings.recent_limit = limit

    @property
    def open_indexed_as_truecolour(self) -> bool:
        """Whether an indexed file opens as a truecolour document."""
        if self._settings is None:
            return DEFAULT_OPEN_AS_TRUECOLOUR
        return self._settings.open_indexed_as_truecolour

    def set_open_indexed_as_truecolour(self, enabled: bool) -> None:
        """Persist the preference. Nothing to apply now: it is read at the next
        open, and re-reading the current document behind the user's back would
        discard whatever they have done to it since."""
        if self._settings is not None:
            self._settings.open_indexed_as_truecolour = bool(enabled)

    @property
    def open_indexed_native_as_truecolour(self) -> bool:
        """Whether the preference above also covers daubED's own documents."""
        if self._settings is None:
            return DEFAULT_OPEN_NATIVE_AS_TRUECOLOUR
        return self._settings.open_indexed_native_as_truecolour

    def set_open_indexed_native_as_truecolour(self, enabled: bool) -> None:
        """Persist the preference, the same shape as its parent above."""
        if self._settings is not None:
            self._settings.open_indexed_native_as_truecolour = bool(enabled)

    @property
    def open_tagged_profile(self) -> str:
        """What opening or importing an image tagged with a non-sRGB profile
        does, "keep" or "convert", or the default with no store."""
        if self._settings is None:
            return DEFAULT_OPEN_TAGGED_PROFILE
        return self._settings.open_tagged_profile

    def set_open_tagged_profile(self, mode: str) -> None:
        """Persist the preference. Nothing to apply now, for
        `set_open_indexed_as_truecolour`'s reason: it is read at the next open."""
        if self._settings is not None:
            self._settings.open_tagged_profile = mode

    @property
    def doom_picture_transparent_index(self) -> int:
        """The palette index a Doom picture's gaps open as, or the default
        with no store."""
        if self._settings is None:
            return DEFAULT_DOOM_PICTURE_TRANSPARENT_INDEX
        return self._settings.doom_picture_transparent_index

    def set_doom_picture_transparent_index(self, index: int) -> None:
        """Persist the preference. Nothing to apply now, the same reason
        `set_open_indexed_as_truecolour` states: it is read at the next open
        and never pushed at a document that is already open. Convert to
        Indexed's Nearest colour reads it too, at the moment it runs."""
        if self._settings is not None:
            self._settings.doom_picture_transparent_index = int(index)

    def _load_options_for(self, path, *, ask: bool) -> dict | None:
        """Per-codec load-time options, from preferences or from asking the
        user. Empty for every codec that declares none, so `load_any` keeps
        its plain one-argument call. **None means the user cancelled**: the
        caller skips this path quietly, neither opened nor failed.

        **An SVG's size, or which tile of a Build Engine `.art` file, is asked
        only when `ask` is true.** Opens that promise not to prompt (the
        command line, an addon's or a script's open) pass false and get the
        codec's default (the declared size, the first tile with pixels), which
        is what an empty dict means to it. A tile file with only one such
        tile asks nothing.

        **Never raises.** All three callers (open, Import as Layers, Import
        Sprite Sheet) ask for this before the `try` that turns a failed load
        into a report, so a raise here would take the window down over a bad
        drop. An unclaimed extension, or an SVG that cannot be sized or a tile
        file that cannot be decoded (a missing Open Recent entry, an unmounted
        group member, a truncated file), returns an empty dict instead, and
        `load_any` then fails inside the caller's `try` with its own message.
        """
        try:
            names = getattr(formats.codec_for(path), "LOAD_OPTIONS", ())
        except formats.UnknownFormatError:
            return {}
        if "transparent_index" in names:
            return {"transparent_index": self.doom_picture_transparent_index}
        if "size" in names and ask:
            try:
                info = svg_doc.size_info(path)
            except Exception:  # noqa: BLE001, the load itself reports it
                return {}
            size = svg_size_dialog.ask_svg_size(self, Path(path), info)
            if size is None:
                svg_doc.release_cached()
                return None
            return {"size": size}
        if "tile" in names and ask:
            # Decoded here only to count tiles; the load decodes again inside
            # the caller's `try`, which reports a bad file.
            try:
                data = Path(path).read_bytes()
                art = art_codec.decode_art(data)
            except Exception:  # noqa: BLE001, the load itself reports it
                return {}
            if len(art.nonempty()) <= 1:
                return {}
            tile = art_tile_dialog.ask_art_tile(self, Path(path), art, data)
            return None if tile is None else {"tile": tile}
        return {}

    @property
    def new_image_size(self) -> tuple[int, int]:
        """The size File > New builds a document at."""
        if self._settings is None:
            return (DEFAULT_NEW_IMAGE_WIDTH, DEFAULT_NEW_IMAGE_HEIGHT)
        return self._settings.new_image_size

    def set_new_image_size(self, width: int, height: int) -> None:
        """Persist the preference. Nothing to apply now: it is read the next
        time File > New runs, the same shape as
        `set_open_indexed_as_truecolour`."""
        if self._settings is not None:
            self._settings.new_image_size = (int(width), int(height))

    @property
    def new_image_white_background(self) -> bool:
        """Whether File > New fills the background opaque white."""
        if self._settings is None:
            return DEFAULT_NEW_IMAGE_WHITE_BACKGROUND
        return self._settings.new_image_white_background

    def set_new_image_white_background(self, enabled: bool) -> None:
        """Persist the preference, the same shape as `set_new_image_size`."""
        if self._settings is not None:
            self._settings.new_image_white_background = bool(enabled)

    @property
    def new_image_skip_dialog(self) -> bool:
        """Whether File > New reuses a truecolour last answer without asking."""
        if self._settings is None:
            return DEFAULT_NEW_IMAGE_SKIP_DIALOG
        return self._settings.new_image_skip_dialog

    def set_new_image_skip_dialog(self, enabled: bool) -> None:
        """Persist the preference, the same shape as `set_new_image_size`."""
        if self._settings is not None:
            self._settings.new_image_skip_dialog = bool(enabled)

    @property
    def new_image_open_on_last(self) -> bool:
        """Whether the File > New dialog opens on the last answer given there."""
        if self._settings is None:
            return DEFAULT_NEW_IMAGE_OPEN_ON_LAST
        return self._settings.new_image_open_on_last

    def set_new_image_open_on_last(self, enabled: bool) -> None:
        """Persist the preference, the same shape as `set_new_image_size`."""
        if self._settings is not None:
            self._settings.new_image_open_on_last = bool(enabled)

    @property
    def keep_favourites(self) -> bool:
        """Whether the next launch brings back these favourites."""
        if self._settings is None:
            return DEFAULT_KEEP_FAVOURITES
        return self._settings.keep_favourites

    def set_keep_favourites(self, enabled: bool) -> None:
        """Persist the preference. Takes effect at the next launch: the
        strip on screen stays as it is."""
        if self._settings is not None:
            self._settings.keep_favourites = bool(enabled)

    @property
    def confirm_discard(self) -> bool:
        """Whether discarding unsaved work asks first."""
        if self._settings is None:
            return DEFAULT_CONFIRM_DISCARD
        return self._settings.confirm_discard

    def set_confirm_discard(self, enabled: bool) -> None:
        """Persist the preference, the same shape as `set_new_image_size`."""
        if self._settings is not None:
            self._settings.confirm_discard = bool(enabled)

    @property
    def reopen_activates_existing(self) -> bool:
        """Whether opening an already-open file switches to the open copy."""
        if self._settings is None:
            return DEFAULT_REOPEN_ACTIVATES_EXISTING
        return self._settings.reopen_activates_existing

    def set_reopen_activates_existing(self, enabled: bool) -> None:
        """Persist the preference, the same shape as `set_new_image_size`."""
        if self._settings is not None:
            self._settings.reopen_activates_existing = bool(enabled)

    @property
    def brush_outline(self) -> bool:
        """Whether size-bearing tools outline their footprint at the pointer."""
        if self._settings is None:
            return DEFAULT_SHOW_BRUSH_OUTLINE
        return self._settings.show_brush_outline

    def set_brush_outline(self, enabled: bool) -> None:
        """Persist the preference and show the change now, the same shape as
        `set_zoom_interpolation`."""
        if self._settings is not None:
            self._settings.show_brush_outline = bool(enabled)
        self.canvas.set_footprint_preview(bool(enabled))

    @property
    def show_rulers(self) -> bool:
        """Whether the canvas shows its image-pixel rulers."""
        if self._settings is None:
            return DEFAULT_SHOW_RULERS
        return self._settings.show_rulers

    @property
    def wrap_tool_options(self) -> bool:
        """Whether the tool options strip wraps onto more rows when it does
        not fit, rather than folding options behind its overflow button."""
        if self._settings is None:
            return DEFAULT_WRAP_TOOL_OPTIONS
        return self._settings.wrap_tool_options

    def set_wrap_tool_options(self, enabled: bool) -> None:
        """Persist the choice, apply it, and tick the View menu: a settings
        import calls this directly rather than through the menu."""
        enabled = bool(enabled)
        if self._settings is not None:
            self._settings.wrap_tool_options = enabled
        self.options_strip.set_wrap(enabled)
        action = getattr(self, "_wrap_tool_options_action", None)
        if action is not None:
            action.setChecked(enabled)

    @property
    def ruler_steps(self) -> str:
        """Which series the rulers count in, one of `RULER_STEP_MODES`."""
        return self.canvas.ruler_steps

    def set_ruler_steps(self, mode: str) -> None:
        """Persist the series, apply it, and tick the View menu: a settings
        import calls this directly rather than through the menu."""
        if mode not in RULER_STEP_MODES:
            raise ValueError(f"unknown ruler steps {mode!r}")
        if self._settings is not None:
            self._settings.ruler_steps = mode
        self.canvas.set_ruler_steps(mode)
        action = getattr(self, "_ruler_step_actions", {}).get(mode)
        if action is not None:
            action.setChecked(True)

    def set_show_rulers(self, enabled: bool) -> None:
        """Persist the choice, show it, and tick the View menu: a settings
        import calls this directly rather than through the menu."""
        enabled = bool(enabled)
        if self._settings is not None:
            self._settings.show_rulers = enabled
        self.canvas.set_rulers_enabled(enabled)
        action = getattr(self, "_rulers_action", None)
        if action is not None:
            action.setChecked(enabled)

    @property
    def aspect_corrected_view(self) -> bool:
        """Whether the store has the canvas draw pixels at
        `pixel_aspect_choice`'s shape. The View menu's tick is the live state."""
        if self._settings is None:
            return DEFAULT_ASPECT_CORRECTED_VIEW
        return self._settings.aspect_corrected_view

    def set_aspect_corrected_view(self, enabled: bool) -> None:
        """Persist the choice, show it, and tick the View menu: a settings
        import calls this directly rather than through the menu."""
        enabled = bool(enabled)
        if self._settings is not None:
            self._settings.aspect_corrected_view = enabled
        self.canvas.set_pixel_aspect(self._pixel_aspect_for(enabled))
        action = getattr(self, "_aspect_action", None)
        if action is not None:
            action.setChecked(enabled)

    def _pixel_aspect_for(self, enabled: bool) -> Fraction:
        return self._pixel_aspect_choice if enabled else PIXEL_ASPECT_SQUARE

    @property
    def pixel_aspect_choice(self) -> Fraction:
        """The shape the aspect-corrected view draws, height over width; kept
        while the view is off so turning it on shows the same shape."""
        return self._pixel_aspect_choice

    def set_pixel_aspect_choice(self, aspect: Fraction) -> None:
        """Remember `aspect`, store it, tick it under Pixel Aspect, and show it
        if the view is on. Leaves on or off alone: a settings import sets the
        two apart, and the menu's own items turn the view on themselves."""
        aspect = Fraction(aspect)
        if parse_pixel_aspect(str(aspect)) is None:
            raise ValueError(f"not a pixel aspect the view can show: {aspect}")
        self._pixel_aspect_choice = aspect
        if self._settings is not None:
            self._settings.pixel_aspect = str(aspect)
        self._sync_pixel_aspect_menu()
        if self._aspect_action.isChecked():
            self.canvas.set_pixel_aspect(aspect)

    def _build_pixel_aspect_menu(self, menu: QMenu) -> None:
        """View > Pixel Aspect: the presets, then Custom.... No registry rows,
        like Ruler Steps' items; the toggle above is the bindable command."""
        aspect_menu = _add_submenu(
            menu,
            "Pi&xel Aspect",
            "Which shape pixels are drawn with while Aspect-Corrected View is on.",
        )
        # Custom is in the group too, so exactly one row is ever ticked.
        group = QActionGroup(self)
        group.setExclusive(True)
        self._pixel_aspect_actions: dict[Fraction, QAction] = {}
        for preset in PIXEL_ASPECT_PRESETS:
            number, word = pixel_aspect_terms(preset.aspect)
            action = QAction(
                f"&{preset.mode}   ({describe_pixel_aspect(preset.aspect)})",
                self,
                checkable=True,
            )
            action.setStatusTip(
                f"Pixels {number} times {'taller' if word == 'tall' else 'wider'}, as "
                f"{preset.shown_by} show them on a 4:3 screen."
            )
            action.triggered.connect(
                lambda _checked=False, aspect=preset.aspect: self._choose_pixel_aspect(aspect)
            )
            group.addAction(action)
            aspect_menu.addAction(action)
            self._pixel_aspect_actions[preset.aspect] = action
        aspect_menu.addSeparator()
        custom = QAction("&Custom...", self, checkable=True)
        custom.setStatusTip("Draw pixels at a width and height you choose.")
        custom.triggered.connect(self.custom_pixel_aspect_dialog)
        group.addAction(custom)
        aspect_menu.addAction(custom)
        self._pixel_aspect_custom_action = custom
        self._pixel_aspect_menu = aspect_menu
        self._sync_pixel_aspect_menu()

    def _sync_pixel_aspect_menu(self) -> None:
        """Tick the current choice and label Custom for it. Run after the
        Custom dialog whatever its outcome: Qt ticks a checkable row before
        `triggered` fires, so a Cancel would otherwise leave Custom ticked."""
        actions = getattr(self, "_pixel_aspect_actions", None)
        if not actions:
            return
        choice = self._pixel_aspect_choice
        custom = self._pixel_aspect_custom_action
        preset = actions.get(choice)
        if preset is not None:
            preset.setChecked(True)
            custom.setText("&Custom...")
        else:
            custom.setChecked(True)
            custom.setText(f"&Custom ({describe_pixel_aspect(choice)})...")

    def _choose_pixel_aspect(self, aspect: Fraction) -> None:
        """A shape picked from the menu: choosing one means wanting to see it."""
        self.set_pixel_aspect_choice(aspect)
        self.set_aspect_corrected_view(True)

    def custom_pixel_aspect_dialog(self) -> None:
        """Ask for a pixel's width and height, and show that shape."""
        try:
            chosen = prompts.ask_pixel_aspect(self, self._pixel_aspect_choice)
        finally:
            self._sync_pixel_aspect_menu()
        if chosen is not None:
            self._choose_pixel_aspect(chosen)

    @property
    def tool_icon_cursor(self) -> bool:
        """Whether the pointer over the canvas carries the active tool's icon."""
        if self._settings is None:
            return DEFAULT_SHOW_TOOL_ICON_CURSOR
        return self._settings.show_tool_icon_cursor

    def set_tool_icon_cursor(self, enabled: bool) -> None:
        """Persist the preference and show the change now, the same shape as
        `set_brush_outline`."""
        if self._settings is not None:
            self._settings.show_tool_icon_cursor = bool(enabled)
        self.canvas.set_tool_icon_cursor(bool(enabled))

    @property
    def document_groups(self) -> DocumentGroups:
        """The live named-groups model. Always real, `settings=None` included:
        a group can be built and used for the life of the window, it simply
        is not there again next run. Every mutator call site calls
        `_save_document_groups` afterwards, the same "mutate, then persist"
        shape `set_keybind` and the addon confirmations already use.
        """
        return self._document_groups

    def _save_document_groups(self) -> None:
        if self._settings is not None:
            self._settings.document_groups = self._document_groups.to_json_ready()

    # ------------------------------------------------------------------
    # Favourite colours
    # ------------------------------------------------------------------

    @property
    def favourites(self) -> FavouriteColours:
        """The live favourites. App state, not document state: nothing here
        records history or marks a document modified, and it is real with
        `settings=None`, merely not there again next run."""
        return self._favourites

    @property
    def recent_colours(self) -> RecentColours:
        """This session's picker accepts and Colour Wheel settles, newest
        first. Never persisted."""
        return self._recent_colours

    def remember_colour(self, rgba) -> None:
        """Put `rgba` at the front of Recent. Called for a changed colour a
        picker accepted or the Colour Wheel dock settled on; no history, no
        dirty flag, no store."""
        self._recent_colours = self._recent_colours.pushed(rgba)
        dock = getattr(self, "colour_wheel_dock", None)
        if dock is not None:
            dock.set_recent(self._recent_colours.colours)

    def colour_swatches(self):
        """An open-time snapshot of the picker's three grids.

        Defaults are the two default drawing colours, then transparent, then
        the starters, so those stay reachable after Clear Favourites. Exact
        repeats keep their first place, so the starters' own transparent drops.
        """
        from daubed.ui.colour_dialog import ColourSwatches
        from daubed.ui.colours_panel import parse_hex_input

        defaults = FavouriteColours.deduplicated(
            (
                parse_hex_input(self.default_primary_colour),
                parse_hex_input(self.default_secondary_colour),
                (0, 0, 0, 0),
                *STARTER_COLOURS,
            )
        )
        return ColourSwatches(
            recent=self._recent_colours.colours,
            defaults=defaults.colours,
            favourites=self._favourites.colours,
            remember=self.remember_colour,
        )

    def _wire_favourites(self) -> None:
        # Lazily, like the dock itself in `_build_panels`.
        from daubed.ui.colour_dock import CLEAR_TIP, IMPORT_TIP, LOAD_TIP, SAVE_TIP

        dock = self.colour_dock
        dock.set_favourites(self._favourites)
        strip = dock.favourites_strip
        strip.chosen.connect(lambda colour: self._favourite_chosen(colour, False))
        strip.chosen_secondary.connect(
            lambda colour: self._favourite_chosen(colour, True)
        )
        strip.slot_selected.connect(self._favourite_slot_clicked)
        # Queued: the picker is modal, and opened from inside the strip's
        # double-click handler it would take the trailing release.
        strip.edit_requested.connect(self.edit_favourite, Qt.QueuedConnection)
        strip.move_requested.connect(self.move_favourite)
        dock.add_favourite_button.clicked.connect(self.add_favourite)
        dock.set_favourite_button.clicked.connect(self.set_favourite)
        dock.remove_favourite_button.clicked.connect(self.remove_favourite)
        dock.stock_set_requested.connect(self.load_stock_favourites)
        menu = dock.favourites_menu
        actions = {
            "favourites-load": self._add_action(
                menu, "&Load Favourites...", "favourites-load",
                self.load_favourites, LOAD_TIP,
            ),
            "favourites-save": self._add_action(
                menu, "&Save Favourites As...", "favourites-save",
                self.save_favourites_as, SAVE_TIP,
            ),
            "favourites-import": self._add_action(
                menu, "&Import Colours...", "favourites-import",
                self.import_favourites, IMPORT_TIP,
            ),
            "favourites-clear": self._add_action(
                menu, "&Clear Favourites", "favourites-clear",
                self.clear_favourites, CLEAR_TIP,
            ),
        }
        for action in actions.values():
            action.setMenuRole(QAction.NoRole)
            # On the window too: the More menu's key goes dead once the dock is
            # closed or hidden, so this install keeps an assigned key working.
            self.addAction(action)
        dock.set_favourite_actions(actions)
        dock.apply_favourite_columns(self._favourite_columns)
        dock.apply_favourite_rows(self._favourite_rows)
        dock.favourite_rows_dragged.connect(self.set_favourite_rows)

    def _set_favourites(self, favourites: FavouriteColours) -> None:
        self._favourites = favourites
        self.colour_dock.set_favourites(favourites)
        if self._settings is not None:
            self._settings.favourite_colours = favourites.to_json_ready()

    def set_favourite_colours(self, favourites: FavouriteColours) -> None:
        """Replace the favourites, show them and persist them, asking nothing:
        the caller (a settings import) has already shown what changes."""
        self._set_favourites(favourites)

    @property
    def favourite_rows(self) -> int:
        """How many rows the favourites strip asks for, stored or live."""
        return self._favourite_rows

    def set_favourite_rows(self, rows: int) -> None:
        """Change the strip's preferred rows, clamped, show it now and persist
        it. Live first, so a window with no store still shows the change.

        Also reached by dragging the strip's handle, so an open (or closed and
        reused) Preferences dialog is told too: its box would otherwise step
        from the old value on the next click and write over the drag."""
        rows = max(MIN_FAVOURITE_ROWS, min(MAX_FAVOURITE_ROWS, int(rows)))
        self._favourite_rows = rows
        self.colour_dock.apply_favourite_rows(rows)
        if self._settings is not None:
            self._settings.favourite_rows = rows
        preferences = getattr(self, "_settings_dialog", None)
        if preferences is not None:
            preferences.show_favourite_rows(rows)

    @property
    def favourite_columns(self) -> int:
        """Swatches per row of the favourites strip, 0 for Auto."""
        return self._favourite_columns

    def set_favourite_columns(self, columns: int) -> None:
        """Change the strip's columns, clamped, show it now and persist it."""
        columns = max(MIN_FAVOURITE_COLUMNS, min(MAX_FAVOURITE_COLUMNS, int(columns)))
        self._favourite_columns = columns
        self.colour_dock.apply_favourite_columns(columns)
        if self._settings is not None:
            self._settings.favourite_columns = columns

    def _favourite_chosen(self, colour, secondary: bool) -> None:
        """Apply a clicked favourite through the eyedropper's router: a palette
        index on an indexed document, the RGBA itself otherwise."""
        index = self.colour_dock.favourites_strip.palette_index(
            self.colour_dock.favourites_strip.selected_slot
        )
        self._picked_value(colour if index is None else index, secondary=secondary)

    def _favourite_slot_clicked(self, slot: int) -> None:
        # A greyed swatch still selects, so it must say why nothing applied.
        if not self.colour_dock.favourites_strip.availability(slot).enabled:
            self._show_status_message(self.colour_dock.favourite_description(slot))

    def add_favourite(self) -> bool:
        """Add the current drawing colour after the selected slot, and select
        it there, so repeated adds build a run in order; with nothing selected
        it goes on the end. Returns whether the strip changed; a refusal names
        its reason on the status bar."""
        dock = self.colour_dock
        availability = dock.add_availability()
        if not availability.enabled:
            self._show_status_message(availability.reason, 5000)
            return False
        colour = dock.drawing_colour()
        slot = dock.favourites_strip.selected_slot
        if not 0 <= slot < len(self._favourites):
            self._set_favourites(self._favourites.add(colour))
            return True
        self._set_favourites(self._favourites.insert(slot + 1, colour))
        dock.select_favourite(slot + 1)
        return True

    def set_favourite(self) -> bool:
        """Change the selected favourite to the current drawing colour.
        Returns whether it changed; a refusal names its reason on the status
        bar, as Add's does."""
        dock = self.colour_dock
        availability = dock.set_availability()
        if not availability.enabled:
            self._show_status_message(availability.reason, 5000)
            return False
        slot = dock.favourites_strip.selected_slot
        self._set_favourites(self._favourites.replace(slot, dock.drawing_colour()))
        return True

    def edit_favourite(self, slot: int) -> bool:
        """Open the colour picker on `slot`'s colour and put the result in
        that slot. Works with no image open, since favourites are app state.
        Returns whether the slot changed; Cancel or OK on the slot's own colour
        changes nothing, and a colour another slot already holds is refused on
        the status bar."""
        if not 0 <= slot < len(self._favourites):
            return False
        chosen = self._ask_for_favourite_colour(self._favourites[slot])
        if chosen is None or not 0 <= slot < len(self._favourites):
            return False
        if tuple(chosen) == tuple(self._favourites[slot]):
            return False
        availability = self._favourites.replace_availability(slot, chosen)
        if not availability.enabled:
            self._show_status_message(availability.reason, 5000)
            return False
        self._set_favourites(self._favourites.replace(slot, chosen))
        self.colour_dock.select_favourite(slot)
        return True

    def _ask_for_favourite_colour(self, current):
        """The picker for Edit Favourite: the RGBA, or None if cancelled."""
        return self._ask_for_colour(current, "Edit Favourite")

    def move_favourite(self, source: int, target: int) -> bool:
        """Move the colour at `source` to `target` (counted after it is taken
        out) and select it there. Returns whether anything moved."""
        count = len(self._favourites)
        if source == target or not (0 <= source < count and 0 <= target < count):
            return False
        self._set_favourites(self._favourites.move(source, target))
        self.colour_dock.select_favourite(target)
        return True

    def remove_favourite(self) -> bool:
        """Remove the selected favourite. Returns whether one was removed."""
        slot = self.colour_dock.favourites_strip.selected_slot
        if not 0 <= slot < len(self._favourites):
            return False
        self._set_favourites(self._favourites.remove(slot))
        return True

    def clear_favourites(self) -> bool:
        """Empty the favourites once the user agrees, since they have no undo.
        Returns whether they were cleared; an empty collection asks nothing."""
        if not len(self._favourites):
            return False
        if not prompts.confirm_clear_favourites(self, len(self._favourites)):
            return False
        self._set_favourites(self._favourites.clear())
        return True

    def import_favourites(self) -> None:
        """Pick a palette file, and a block when it has several, then append
        its colours through `_append_favourites`."""
        path = self._choose_favourites_source("Import Colours")
        if not path:
            return
        palette_set = self._read_favourites_source(path, "import", interactive=True)
        if palette_set is None:
            return
        block = self._choose_favourites_block(palette_set, "Import Colours")
        if block is None:
            return
        self._append_favourites(palette_set.palettes[block], Path(path).name)

    def import_favourites_path(self, path, block: int = 0) -> bool:
        """Append the colours of the palette at `path` (block `block` when it
        has several) with no dialog. Returns whether it could be read.

        **Appends with dedupe and stops when full; never replaces or evicts.**
        Loading is the replacing operation. A Paint.NET `.txt` palette is read
        at its own length here, so a short one adds no padding colour.
        """
        palette_set = self._read_favourites_source(path, "import")
        if palette_set is None:
            return False
        if not self._valid_favourites_block(palette_set, block, path):
            return False
        self._append_favourites(palette_set.palettes[block], Path(path).name)
        return True

    def load_favourites(self) -> bool:
        """Pick a palette file, and a block when it has several, then replace
        the favourites with its colours, asking first when that would discard
        a different nonempty collection. Returns whether the file was used: a
        file matching the current favourites counts, as a reported no-op.

        The file is read once: what the question describes is exactly what
        Replace applies, even if the file changes while it is open.
        """
        path = self._choose_favourites_source("Load Favourites")
        if not path:
            return False
        palette_set = self._read_favourites_source(path, "load", interactive=True)
        if palette_set is None:
            return False
        block = self._choose_favourites_block(palette_set, "Load Favourites")
        if block is None:
            return False
        candidate = FavouriteColours.deduplicated(
            tuple(int(c) for c in row) for row in palette_set.palettes[block].entries
        )
        current = self._favourites
        name = Path(path).name
        if len(current) and candidate != current:
            if not prompts.confirm_replace_favourites(
                self, name, len(current), len(candidate)
            ):
                return False
        return self._replace_favourites(candidate, name)

    def load_favourites_path(self, path, block: int = 0) -> bool:
        """Replace the favourites with block `block` of the palette at `path`,
        with no dialog and no question: calling this is the decision. Returns
        whether the file could be used; an invalid block refuses rather than
        being clamped to one that exists."""
        palette_set = self._read_favourites_source(path, "load")
        if palette_set is None:
            return False
        if not self._valid_favourites_block(palette_set, block, path):
            return False
        candidate = FavouriteColours.deduplicated(
            tuple(int(c) for c in row) for row in palette_set.palettes[block].entries
        )
        return self._replace_favourites(candidate, Path(path).name)

    def load_stock_favourites(self, key: str, *, ask: bool = True) -> bool:
        """Replace the favourites with the stock set `key`, asking first, as
        Load Favourites does, when that would discard a different nonempty
        collection. Returns whether the set was used."""
        from daubed.core.stock_favourites import stock_set

        stock = stock_set(key)
        if stock is None:
            self._show_status_message(f"There is no stock set {key!r}.", 10000)
            return False
        candidate = stock.favourites()
        current = self._favourites
        if ask and len(current) and candidate != current:
            if not prompts.confirm_replace_favourites(
                self, stock.name, len(current), len(candidate), import_hint=False
            ):
                return False
        return self._replace_favourites(candidate, stock.name)

    def _replace_favourites(self, candidate: FavouriteColours, name: str) -> bool:
        """Apply an already-read collection wholesale. Selection, hover and
        scroll belong to the old collection, so they go first: clamping would
        leave an unrelated colour selected and Remove live."""
        if candidate == self._favourites:
            self._show_status_message(f"The favourites already match {name}.", 10000)
            return True
        dock = self.colour_dock
        dock.reset_favourite_interaction()
        self._set_favourites(candidate)
        dock.favourites_scroll.verticalScrollBar().setValue(0)
        noun = "colour" if len(candidate) == 1 else "colours"
        self._show_status_message(
            f"Loaded {len(candidate)} {noun} from {name}.", 10000
        )
        return True

    def _choose_favourites_source(self, title: str) -> str:
        start_dir = str(self._path.parent) if self._path else os.getcwd()
        path, _ = QFileDialog.getOpenFileName(
            self, title, start_dir, PALETTE_OPEN_FILTER
        )
        return path

    def _choose_favourites_block(self, palette_set, title: str) -> int | None:
        """0 for a one-block file, else the block picked, or None on Cancel."""
        if len(palette_set.palettes) == 1:
            return 0
        labels = list(palette_set.block_labels)
        label, ok = QInputDialog.getItem(self, title, "Palette:", labels, 0, False)
        if not ok:
            return None
        return labels.index(label)

    def _valid_favourites_block(self, palette_set, block, path) -> bool:
        count = len(palette_set.palettes)
        if isinstance(block, bool) or not isinstance(block, int) or not 0 <= block < count:
            noun = "palette" if count == 1 else "palettes"
            self._show_status_message(
                f"{Path(path).name} has {count} {noun}; there is no palette {block!r}.",
                10000,
            )
            return False
        return True

    def _read_favourites_source(self, path, verb: str, *, interactive: bool = False):
        """The palettes at `path`, Paint.NET at its own length, or None after
        saying on the status bar why not. `interactive` (a file the user just
        picked in a dialog) also shows Load Palette's error box: a timed status
        message alone made a refused pick look like nothing happened."""
        try:
            return palette_io.read_palettes(path, pad_paintnet=False)
        except (palette_io.PaletteReadError, OSError) as exc:
            self._show_status_message(
                f"Could not {verb} favourites from {Path(path).name}: {exc}", 10000
            )
            if interactive:
                QMessageBox.critical(
                    self, "Could not read palette", f"{Path(path).name}\n\n{exc}"
                )
            return None

    def _favourites_palette(self) -> Palette:
        """The favourites as one standalone `Palette`, only ever written to a
        file and never attached to a document."""
        entries = np.array(self._favourites.colours, dtype=np.uint8).reshape(-1, 4)
        non_opaque = np.flatnonzero(entries[:, 3] != 255)
        trns_length = int(non_opaque[-1]) + 1 if non_opaque.size else None
        return Palette(entries=entries, trns_length=trns_length)

    def save_favourites_as(self) -> bool:
        """Pick a file and save every favourite to it, Paint.NET by default
        since that keeps every channel. Anything the chosen format cannot
        keep is shown before writing, with Cancel as the default, and a name
        that only gains its extension here asks before replacing a file the
        dialog never saw. Returns whether a file was written."""
        if not len(self._favourites):
            self._show_status_message(NOTHING_TO_SAVE_REASON, 10000)
            return False
        start_dir = self._path.parent if self._path else Path(os.getcwd())
        path, selected = QFileDialog.getSaveFileName(
            self,
            "Save Favourites As",
            str(start_dir / "favourites.txt"),
            PALETTE_SAVE_FILTER,
            palette_io.save_filter_entry("paintnet"),
        )
        if not path:
            return False
        try:
            target, fmt = palette_io.resolve_save_target(path, selected)
        except palette_io.PaletteWriteError as exc:
            self._show_status_message(f"Could not save favourites: {exc}", 10000)
            return False
        if target != Path(path) and target.exists():
            if not prompts.confirm_overwrite(self, target):
                return False
        losses = palette_io.save_losses(self._favourites_palette(), fmt)
        if losses and not prompts.confirm_favourite_save_losses(
            self, target.name, palette_io.save_format_name(fmt), losses
        ):
            return False
        return self.save_favourites_path(target, selected, allow_losses=True)

    def save_favourites_path(
        self, path, selected_filter: str = "", allow_losses: bool = False
    ) -> bool:
        """Write every favourite to `path` with no dialog, the format chosen
        by `selected_filter` or else the extension. A format that would lose
        something refuses unless `allow_losses` says the caller already
        agreed. Returns whether the file was written; a refusal or a failed
        write leaves any existing file as it was and says why."""
        if not len(self._favourites):
            self._show_status_message(NOTHING_TO_SAVE_REASON, 10000)
            return False
        palette = self._favourites_palette()
        try:
            target, fmt = palette_io.resolve_save_target(path, selected_filter)
        except palette_io.PaletteWriteError as exc:
            self._show_status_message(f"Could not save favourites: {exc}", 10000)
            return False
        losses = palette_io.save_losses(palette, fmt)
        if losses and not allow_losses:
            self._show_status_message(
                f"Favourites not saved to {target.name}: {' '.join(losses)}", 10000
            )
            return False
        try:
            palette_io.write_palette(target, palette, fmt, name="Favourites")
        except (palette_io.PaletteWriteError, OSError) as exc:
            self._show_status_message(
                f"Could not save favourites to {target.name}: {exc}", 10000
            )
            return False
        noun = "favourite" if len(palette) == 1 else "favourites"
        message = (
            f"Saved {len(palette)} {noun} to {target.name} as "
            f"{palette_io.save_format_name(fmt)}."
        )
        if losses:
            message += " Not kept: " + " ".join(losses)
        self._show_status_message(message, 10000)
        return True

    def _append_favourites(self, palette, name: str) -> None:
        favourites = self._favourites
        before = len(favourites)
        dropped: set[tuple[int, ...]] = set()
        for row in palette.entries:
            colour = tuple(int(c) for c in row)
            if colour in favourites:
                continue
            if favourites.is_full:
                dropped.add(colour)
                continue
            favourites = favourites.add(colour)
        added = len(favourites) - before
        self._set_favourites(favourites)
        if added == 0 and not dropped:
            message = f"Every colour in {name} is already a favourite."
        else:
            noun = "colour" if added == 1 else "colours"
            message = f"Imported {added} {noun} from {name}."
        if dropped:
            message += f" {len(dropped)} more did not fit: {FULL_REASON}"
        self._show_status_message(message, 10000)

    @property
    def default_primary_colour(self) -> str:
        """The stored default primary colour, or the panel's own default with
        no store."""
        if self._settings is None:
            return DEFAULT_DEFAULT_PRIMARY_COLOUR
        return self._settings.default_primary_colour

    def set_default_primary_colour(self, colour: str) -> None:
        """Change the default primary colour, persist it, and update what
        Reset puts back now: the same shape as `set_selection_shade_colour`,
        for the same reason - one path from the preference to its effect."""
        from daubed.ui.colours_panel import parse_hex_input

        if self._settings is not None:
            self._settings.default_primary_colour = colour
        self.colours_panel.set_default_primary(parse_hex_input(colour))

    @property
    def default_secondary_colour(self) -> str:
        if self._settings is None:
            return DEFAULT_DEFAULT_SECONDARY_COLOUR
        return self._settings.default_secondary_colour

    def set_default_secondary_colour(self, colour: str) -> None:
        from daubed.ui.colours_panel import parse_hex_input

        if self._settings is not None:
            self._settings.default_secondary_colour = colour
        self.colours_panel.set_default_secondary(parse_hex_input(colour))

    def _picked_value(self, value, secondary: bool = False) -> None:
        """Route the eyedropper's sample to whichever panel owns the colour.

        The tool hands a palette index or an RGBA quad depending on what the
        document holds, and those are two different widgets: an indexed
        document takes its drawing colour from the palette grid, and a
        truecolour one has no palette to take it from at all. Branching here
        rather than in the tool is what keeps `daubed.tools` unaware that
        either panel exists.

        `secondary` picks the slot within whichever of those two it lands in,
        so the button that paints the second value is also the one that fills
        it. Four destinations, still one call.
        """
        if isinstance(value, int):
            strip = self.palette_panel.strip
            if secondary:
                strip.set_secondary(value)
            else:
                strip.set_selected(value)
        elif secondary:
            self.colours_panel.set_secondary(tuple(value))
        else:
            self.colours_panel.set_primary(tuple(value))

    def _request_previous_tool(self) -> None:
        """A tool asked for the one before it back, through
        `ToolContext.return_to_previous_tool`.

        Deferred to the next event-loop pass: this runs from inside the
        release handler that reached the tool, and
        swapping the canvas's tool there would change it under a handler that
        has not finished with it. Through a timer parented to this window
        rather than a bare `singleShot` lambda, so a window closed in that
        pass takes the pending switch with it instead of having it run on a
        deleted window.
        """
        requester = self.canvas.tool
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: self._return_to_previous_tool(requester))
        timer.timeout.connect(timer.deleteLater)
        timer.start(0)

    def _return_to_previous_tool(self, requester) -> None:
        """Select the tool active before `requester`, if `requester` is still
        the canvas's tool (the user may have picked another meanwhile) and
        that tool is there to go back to and currently available."""
        if requester is None or self.canvas.tool is not requester:
            return
        name = self._previous_tool_name
        if name is None:
            return
        action = self._tool_actions.get(name)
        if action is not None and not action.isEnabled():
            return
        self.select_tool(name)

    def _built_tool(self, name: str, builder):
        """This window's one instance of tool `name`, built with its stored
        defaults on first use."""
        tool = self._tools.get(name)
        if tool is None:
            tool = self._tools[name] = builder()
            self._apply_default_options(name, tool)
        return tool

    def select_tool(self, name: str) -> None:
        """Make `name` the canvas tool, and show it in the panel and strip.

        The window maps a name to an instance, so the panel can offer a tool
        without knowing what class implements it, and the strip renders
        whatever options that instance declares. One tool instance per name,
        kept across selections, so its options survive a round trip through
        another tool.
        """
        from daubed.tools import TOOL_CLASSES

        builder = TOOL_CLASSES.get(name)
        if builder is None:
            return
        tool = self._built_tool(name, builder)
        outgoing = self.canvas.tool
        if outgoing is not None and outgoing is not tool:
            self._previous_tool_name = outgoing.name
        self._activate_tool(tool)
        # After the swap: the outgoing tool's commit logs its edit first and
        # breaks the run, and a run of bare switches collapses to the last.
        session_log.log_state("tool", f"Tool: {name}")
        self.tools_panel.set_selected(name)
        action = self._tool_actions.get(name)
        if action is not None:
            action.setChecked(True)

    def _activate_tool(self, tool) -> None:
        """Put `tool` on the canvas and resync everything the swap can move.

        What it has to carry is `canvas.set_tool`, which commits whatever the
        outgoing tool was holding: reimplementing the install without it is
        how a floating Move piece gets dropped instead of landed, and
        `Tool.is_live` (never a stroke flag) is what `set_tool` already asks to
        decide that.

        What stays in `select_tool` is only the part a name has: the panel
        radio and the tool action's checked state.

        **Not `_install_tool`**, which runs once at build time and gives the
        canvas its context *factory*. This runs on every tool change.
        """
        # A strip edit still in its settle delay lands on the outgoing tool's
        # gesture first; the switch ends the re-tune window and would drop it.
        self._flush_pending_rerun()
        # Leaving the Effect Brush puts its settings window away; opened from
        # another tool, it stays.
        outgoing = self.canvas.tool
        if (
            outgoing is not None and outgoing.name == "effect_brush"
            and tool.name != "effect_brush"
        ):
            self._close_effect_brush_window()
        # `set_tool` commits whatever the outgoing tool was holding, so this
        # can change the document: refresh afterwards, not before.
        self.canvas.set_tool(tool)
        self.canvas.set_tool_icon(self._tool_icon_name(tool.name))
        self.options_strip.set_tool(tool)
        self._update_tool_size_actions()
        self._sync_offset_marker()
        self._sync_transform_frames()
        # **After the swap, not before.** The Redo item asks the installed
        # tool, and the incoming one holds no step, so the item stays lit for
        # the outgoing tool's step until this runs. The outgoing tool keeps the
        # step itself: switching back offers it again.
        self._update_history_actions()
        # Enter's enabled state asks the installed tool for an open re-tune.
        self._update_commit_action()

    @staticmethod
    def _tool_icon_name(name: str) -> str | None:
        """The tool dock's icon for tool `name`, or None for an addon tool,
        read off the same rows the dock builds its buttons from."""
        from daubed.ui.tools_panel import rows

        return next((icon for row, icon, _l, _t in rows() if row == name), None)

    def _sync_transform_frames(self) -> None:
        """Raise the active tool's selection chrome, and put every other tool's
        away.

        `_sync_offset_marker`'s arrangement, and for the same reason: the frame
        is tool-specific chrome, so the window decides whether it is shown
        rather than the canvas reading the tool to find out.

        Two differences from the crosshair, both forced by what the frame is.
        It carries *state*, the region the tool is transforming, so raising
        it means asking the tool to adopt the selection, not handing the canvas
        a value; and it has to follow a selection that changes underneath it,
        so this hangs off `_sync_selection` as well as off a tool change. Both
        `adopt_selection` and `stand_down` decline when there is nothing to do,
        which is what makes calling this on every selection change safe rather
        than a way to lose a drag in progress.

        **Every tool, rather than the two that answer.** The pair are no-ops on
        `Tool` itself, so naming the tools here would only be a second list to
        keep in step with which classes override them.

        **Two passes, and the order is load-bearing.** Standing a tool down
        pushes `show_transform_frame(None)` at the canvas, which is shared, so
        doing it after the active tool has adopted would wipe the frame just
        raised. `self._tools` is filled lazily, in whichever order the user
        picked tools this session, so a single pass would do exactly that,
        for some session histories and not others.
        """
        context = self.canvas.tool_context()
        if context is None:
            return
        active = self.canvas.tool
        for tool in self._tools.values():
            if tool is not active:
                tool.stand_down(context)
        if active is not None:
            active.adopt_selection(context)

    def _sync_offset_marker(self) -> None:
        """Show the sprite-origin crosshair only while the offsets editor is
        open.

        A permanent crosshair on every file carrying a `grAb` chunk is a mark
        over the artwork nobody asked to see, and most real sprites carry
        one. Tying it to the open editor is the same argument this
        used to make about the selected tool, only the context that makes a
        click mean something moved from the canvas to the dialog's own
        preview pane, so the mark now follows the dialog instead.
        """
        from daubed.tools.offsets import OffsetsTool

        dialog = getattr(self, "_offsets_dialog", None)
        showing = (
            dialog is not None
            and dialog.isVisible()
            and self._document is not None
        )
        self.canvas.set_offset_marker(
            OffsetsTool.current(self._document) if showing else None
        )

    # ------------------------------------------------------------------
    # Tool options
    # ------------------------------------------------------------------

    def _read_tool_defaults(self) -> dict[str, dict]:
        """The override set, or an empty one for a window that persists
        nothing, with any stroke tool's stored radius read as its size
        (`tools.defaults.migrate_overrides`). Every read of the store goes
        through here, so `settings=None` is one case handled once and no
        reader can see a radius the stroke tools no longer own: skipped on
        read and pruned on the next write, it would silently put every brush
        back at its default."""
        from daubed.tools.defaults import migrate_overrides

        if self._settings is None:
            return {}
        return migrate_overrides(self._settings.tool_defaults)[0]

    def _restore_tool_defaults(self) -> None:
        """Reapply stored defaults to the tools that exist so far.

        Then writes a migrated store back, once: only when the migration
        rewrote something, so a plain startup never rewrites the store, and
        the file stops carrying a radius after the first run that reads one.
        After the tools are given their values, which `_read_tool_defaults`
        migrates on its own, so the write-back only persists what they read.
        """
        from daubed.tools.defaults import migrate_overrides, prune_to_overrides

        for name, tool in self._tools.items():
            self._apply_default_options(name, tool)
        self.options_strip.refresh()
        if self._settings is not None:
            migrated, changed = migrate_overrides(self._settings.tool_defaults)
            if changed:
                self._settings.tool_defaults = prune_to_overrides(migrated)

    def _apply_default_options(self, name: str, tool) -> None:
        """Give one tool its stored defaults, skipping anything unusable.

        Skipped rather than repaired: the tool clamps whatever survives into
        its own range, so the worst a stale or hand-edited config can do is
        put a brush back at its default.

        **Per tool, and called when a tool is first built rather than only at
        startup.** A tool instance is created the first time it is selected,
        so a single sweep at construction reaches only the tool the window
        opens with: every other tool's stored options were read from the
        file and then dropped, because `self._tools` did not have it yet. That
        went unnoticed while the pencil was the only tool with an option to
        store.

        **Filtered by `owned_options`, not by `find_option`.** The two differ
        for exactly one option and it is the one that matters: the selection
        tools' combine mode is declared and built, so `find_option` returns it
        and `set_option` would write the value straight into the shared class
        attribute: one per-tool key silently deciding what all four tools
        got. Ownership is the only test that excludes it.
        """
        from daubed.tools.defaults import owned_options

        owned = {option.name: option for option in owned_options(name)}
        for option, value in self._read_tool_defaults().get(name, {}).items():
            declared = owned.get(option)
            if declared is None or not declared.is_built:
                continue
            try:
                tool.set_option(option, value)
            except (TypeError, ValueError):
                # A value `clamp` cannot read at all (a list stored against a number).
                continue

    def _apply_default_selection_mode(self) -> None:
        """Put the stored combine mode on the shared class attribute.

        Separate from `_apply_default_options` because the value is: it lives
        on `SelectionToolBase` rather than in any instance's dict, so there is
        no tool to hand it to and no instance that needs to exist first.
        """
        from daubed.tools.select import COMBINE_OPTION, SelectionToolBase

        if self._settings is None:
            return
        SelectionToolBase().set_option(
            COMBINE_OPTION, self._settings.default_selection_mode
        )

    def _tool_size_target(self):
        """`(tool, option)` the size commands would change now, or None.

        None with no document, for a tool `TOOL_SIZE_OPTIONS` does not name,
        for one this document refuses, and for a size option that is unbuilt
        or greyed (Pencil's fixed Size). The limits
        come from the option itself, never from a second table.
        """
        return self._tool_size_target_and_reason()[0]

    def _tool_size_target_and_reason(self):
        """`_tool_size_target`'s answer, and why it is None when it is."""
        document = self._document
        tool = self.canvas.tool
        if document is None or tool is None or tool is not self.options_strip.tool:
            return None, ""
        name = TOOL_SIZE_OPTIONS.get(tool.name)
        if name is None:
            return None, f"The {tool.title} tool has no size."
        tool_class = type(tool)
        availability = tool_class.availability(document)
        if not availability.enabled:
            return None, availability.reason
        option = tool.find_option(name)
        if not isinstance(option, IntOption):
            return None, ""
        if not option.is_built:
            return None, option.unbuilt_reason
        state = tool.option_state(name, document)
        if not state.enabled:
            return None, state.reason
        return (tool, option), ""

    def adjust_tool_size(self, steps: int) -> bool:
        """Move the active tool's size by `steps` units, clamped to its range.

        Returns whether anything changed. Refuses while busy and while a
        pointer stroke is held: a dab tool sizes its coverage at the press, so
        a change mid-stroke would switch paint paths under ink already laid.
        Nothing is queued for the release. The change is a session edit, the
        same as typing into the field: it goes through the strip's own write
        path, so the field, the footprint and a live preview all follow, and
        no stored default is touched.
        """
        if not steps or self.is_busy() or self.canvas.stroke_in_progress:
            return False
        target = self._tool_size_target()
        if target is None:
            return False
        tool, option = target
        current = tool.option(option.name)
        value = option.clamp(current + int(steps))
        if value == current:
            return False
        self.options_strip.set_option(option.name, value)
        return True

    @property
    def tool_size_step(self) -> int:
        """Units per press of the large size commands."""
        from daubed.ui.settings import DEFAULT_TOOL_SIZE_STEP

        if self._settings is None:
            return DEFAULT_TOOL_SIZE_STEP
        return self._settings.tool_size_step

    def set_tool_size_step(self, step: int) -> None:
        """Store the large size commands' step; the next press reads it."""
        if self._settings is not None:
            self._settings.tool_size_step = step

    @property
    def shift_resize_aspect(self) -> str:
        """What the Constrain key on a selection or moved-piece resize handle keeps."""
        if self._settings is None:
            return self._unsaved_shift_resize_aspect
        return self._settings.shift_resize_aspect

    def set_shift_resize_aspect(self, value: str) -> None:
        """Apply from the next drag, storing only a choice other than the
        option's default: at the default the key is removed, so a later build
        changing the default still reaches this user."""
        self._unsaved_shift_resize_aspect = SHIFT_ASPECT_OPTION.clamp(value)
        if self._settings is not None:
            self._settings.shift_resize_aspect = shift_aspect_override(value)

    def _update_tool_size_actions(self) -> None:
        """Enable the four size commands where they would act.

        Left enabled at a bound, where a press is a silent no-op, and during a
        held stroke, which `adjust_tool_size` refuses itself.
        """
        target, reason = self._tool_size_target_and_reason()
        reason = reason or "The active tool's size cannot change here."
        for command_id in self._tool_size_actions:
            self._gate(command_id, target is not None, reason)

    # ------------------------------------------------------------------
    # Tool defaults, as the settings dialog reaches them
    # ------------------------------------------------------------------
    #
    # The dialog reads and writes through these rather than through the
    # settings store, which is the contract every other preference on it
    # already keeps: one path from a preference to its effect, and a dialog
    # that still works against a window built with no settings store at all.

    @staticmethod
    def _owned_option(tool_name: str, option_name: str):
        """One tool's declared, owned option, or a KeyError naming both.

        Raising rather than returning None: every caller here is a control the
        page generated from the same list, so a miss is a programming error
        rather than a config the user can produce.
        """
        from daubed.tools.defaults import owned_options

        for option in owned_options(tool_name):
            if option.name == option_name:
                return option
        raise KeyError(f"{tool_name} does not own an option named {option_name!r}")

    def tool_option_default(self, tool_name: str, option_name: str):
        """What `tool_name` will open `option_name` at next session.

        The stored override if there is one, the schema default otherwise,
        which is what makes "only overrides are stored" invisible to the page.
        """
        option = self._owned_option(tool_name, option_name)
        stored = self._read_tool_defaults().get(tool_name, {})
        if option_name not in stored:
            return option.default
        try:
            return option.clamp(stored[option_name])
        except (TypeError, ValueError):
            # A colour-shaped list stored against a number, say: unusable, so the default.
            return option.default

    def set_tool_option_default(self, tool_name: str, option_name: str, value) -> None:
        """Store a new default, and apply it to the live tool if there is one.

        **It applies live, and that is a deliberate call rather than a
        shortcut.** This looks like the repo's "read at next use" category,
        but lazy instantiation makes that story non-uniform: a tool not yet
        selected this session would pick the new default up the moment it was
        selected, while an already-selected one would not, and the two are
        indistinguishable to the user. Applying to whatever instance exists
        gives one rule that reads the same for every tool.
        """
        from daubed.tools.defaults import prune_to_overrides

        option = self._owned_option(tool_name, option_name)
        if not option.is_built:
            raise NotImplementedError(option.unbuilt_reason)
        value = option.clamp(value)

        if self._settings is not None:
            stored = self._read_tool_defaults()
            stored.setdefault(tool_name, {})[option_name] = value
            self._settings.tool_defaults = prune_to_overrides(stored)

        live = self._tools.get(tool_name)
        if live is not None:
            live.set_option(option_name, value)
            # A default is for later gestures. Kept, the last one would re-run
            # at this value on the next strip edit of any kind, a Mode change too.
            live.forget_rerun()
            # Only for the canvas's own tool: the seam acts on that one, so
            # another tool's edit would rebuild a preview it does not own.
            if live is self.canvas.tool:
                self._tool_options_changed()
                self._update_commit_action()
            elif tool_name == "effect_brush":
                # Built before it is ever selected, so its Effect can move unseen.
                self._update_effect_brush_settings_action()

    @property
    def default_selection_mode(self) -> str:
        from daubed.tools.select import COMBINE_OPTION, SelectionToolBase

        if self._settings is None:
            return SelectionToolBase().find_option(COMBINE_OPTION).default
        return self._settings.default_selection_mode

    def set_default_selection_mode(self, mode: str) -> None:
        """Store the shared combine default, and apply it now.

        Applied live for the same reason a per-tool default is, and it is
        cheaper here: the mode is one class attribute, so there is no question
        of which instances have been built yet.
        """
        from daubed.tools.select import COMBINE_OPTION, SelectionToolBase

        SelectionToolBase().set_option(COMBINE_OPTION, mode)
        if self._settings is not None:
            self._settings.default_selection_mode = mode
        if isinstance(self.canvas.tool, SelectionToolBase):
            self.options_strip.refresh()

    @property
    def startup_tool(self) -> str:
        """The stored startup tool, or the Pencil for a Pan or Zoom stored
        while those are hidden. The store itself stays unaware of the
        setting, so turning it back on restores the stored choice."""
        from daubed.ui.settings import DEFAULT_STARTUP_TOOL

        if self._settings is None:
            return DEFAULT_STARTUP_TOOL
        name = self._settings.startup_tool
        if not self._tool_offered(name):
            return DEFAULT_STARTUP_TOOL
        return name

    @property
    def show_view_tools(self) -> bool:
        """Whether the Tools panel offers the optional Pan and Zoom tools."""
        from daubed.ui.settings import DEFAULT_SHOW_VIEW_TOOLS

        if self._settings is None:
            # No store (a test window): the last live toggle, else the default.
            return getattr(self, "_view_tools_shown", DEFAULT_SHOW_VIEW_TOOLS)
        return self._settings.show_view_tools

    def set_show_view_tools(self, enabled: bool) -> None:
        """Show or hide Pan and Zoom, live: their panel buttons, and their
        actions so any keys bound to them follow. Hiding the active one
        switches back to the previous tool, or the Pencil when that is not on
        offer."""
        from daubed.tools.view import VIEW_TOOL_NAMES
        from daubed.ui.settings import DEFAULT_STARTUP_TOOL

        if self._settings is not None:
            self._settings.show_view_tools = bool(enabled)
        self._view_tools_shown = bool(enabled)
        self.tools_panel.set_view_tools_visible(bool(enabled))
        self._update_document_actions()
        current = self.canvas.tool
        if not enabled and current is not None and current.name in VIEW_TOOL_NAMES:
            fallback = self._previous_tool_name
            action = self._tool_actions.get(fallback) if fallback else None
            if action is None or not action.isEnabled():
                fallback = DEFAULT_STARTUP_TOOL
            self.select_tool(fallback)

    def _tool_offered(self, name: str) -> bool:
        """False for Pan or Zoom while the setting hides them. ANDed into
        both paths that enable a tool action, so a document switch cannot
        hand a hidden tool its key back."""
        from daubed.tools.view import VIEW_TOOL_NAMES

        return name not in VIEW_TOOL_NAMES or self.show_view_tools

    def set_startup_tool(self, name: str) -> None:
        """Store which tool the window opens on, and do nothing else.

        **The one preference on this page that is not applied live.**
        Switching the user's current tool out from under them because they set
        a *startup* preference is the change nobody asked for.
        """
        if self._settings is not None:
            self._settings.startup_tool = name

    def load_tool_defaults_from_toolbar(self) -> str:
        """Promote the current tool's live values to its defaults.

        Returns the tool's title, so the caller can say which tool it acted
        on: this is the one control on the page whose effect depends on state
        elsewhere in the program, and a button the user cannot see the target
        of has to name it afterwards.

        **Filtered to built options, explicitly.** `owned_options` keeps the
        unbuilt ones so the page can render them disabled, so this is the
        caller that has to drop them. Reading `tool.options` raw would pick up
        an addon's unbuilt option, and pruning only hides that while the value
        happens to equal the schema default: the moment a later build
        changes that default, the file holds a stored value for an option
        `set_option` raises on.
        """
        from daubed.tools.defaults import owned_options, prune_to_overrides
        from daubed.tools.select import COMBINE_OPTION, SelectionToolBase

        tool = self.canvas.tool
        if tool is None:
            return ""
        if self._settings is not None:
            stored = self._read_tool_defaults()
            promoted = stored.setdefault(tool.name, {})
            for option in owned_options(tool.name):
                if option.is_built:
                    promoted[option.name] = tool.option(option.name)
            self._settings.tool_defaults = prune_to_overrides(stored)
        if isinstance(tool, SelectionToolBase):
            self.set_default_selection_mode(tool.option(COMBINE_OPTION))
        return tool.title

    def reset_tool_defaults(self) -> None:
        """Every tool option, the shared mode, the startup tool, the large
        size step and what the Constrain key on a resize handle keeps back to
        what the build ships. The last is cleared rather than written back: it was
        added keeping the store to the diff, like the blob below.

        **The built ones only**, for the same reason `load_tool_defaults_from_
        toolbar` filters: `set_option` refuses an unbuilt option outright, so
        walking `owned_options` unfiltered would raise on an addon's unbuilt
        option the moment anyone pressed the button.

        The startup tool is included because the button says *all*. It is the
        one value here that does not apply live, so the window keeps the tool
        it is on and opens on the pencil next time.

        **The scalars are written back at their defaults rather than
        cleared**, which is not the "only overrides are stored" rule failing:
        that rule is the *blob's*, enforced by `prune_to_overrides`, and it
        exists because a per-tool entry pins a schema default a later build
        might change. A scalar key already resolves through its own degrade
        ladder, so an entry equal to the default costs nothing and matches how
        every other scalar preference in this program behaves.

        **The blob is filtered rather than emptied**, so an entry under a name
        no tool in this session answers to survives. The button resets what the
        page shows, and the page cannot show an absent tool's options at all:
        emptying the blob would quietly make Reset All the fastest way in the
        program to lose settings for everything not currently loaded, pressed
        by a user who meant the handful of rows in front of them.
        """
        from daubed.tools.defaults import is_registered_tool, owned_options
        from daubed.tools.select import COMBINE_OPTION, SelectionToolBase
        from daubed.ui.settings import DEFAULT_STARTUP_TOOL, DEFAULT_TOOL_SIZE_STEP

        if self._settings is not None:
            self._settings.tool_defaults = {
                name: options
                for name, options in self._read_tool_defaults().items()
                if not is_registered_tool(name)
            }
            self._settings.startup_tool = DEFAULT_STARTUP_TOOL
            self._settings.tool_size_step = DEFAULT_TOOL_SIZE_STEP
        self.set_shift_resize_aspect(None)
        for name, tool in self._tools.items():
            for option in owned_options(name):
                if option.is_built:
                    tool.set_option(option.name, option.default)
            # As `set_tool_option_default`: no later strip edit re-runs at these.
            tool.forget_rerun()
        shared = SelectionToolBase().find_option(COMBINE_OPTION)
        self.set_default_selection_mode(shared.default)
        self.options_strip.refresh()
        self._update_commit_action()
        # Defensive: the strip's refresh emits no option change to restate the size keys.
        self._update_tool_size_actions()

    def _after_stroke(self) -> None:
        """What a finished stroke can have changed, and nothing more.

        Not `_after_layer_change`: a stroke touches pixels, never the layer
        list, so rebuilding the Layers panel on every mouse-up would be work
        the rebuild cannot show the result of. The panel does show pixels
        now, as thumbnails, but through the in-place sync `_refresh_title`
        runs rather than through a rebuild.

        `_update_document_actions` as a whole is deliberately not called.
        Checked against what it gates rather than assumed: most of its
        predicates are a function of the layer count, the active index, the
        document kind or the palette's transparent entry, and a stroke moves
        none of them. The one thing a stroke *can* change that looks relevant
        (pushing `required_bit_depth` past `save_bit_depth` by painting a high
        index) gates nothing, because the save path promotes the depth itself
        rather than refusing.

        The selection *is* synced, because a stroke can now be a selection: the
        rect tool commits through the same release that ends any other stroke,
        and the overlay is the only place that shows the result. The offset
        crosshair for the same reason: a stroke can now be an offset drag.

        `_update_clipboard_actions` joins them because Cut and Copy are gated
        on there being a selection, which a stroke can create or clear.

        **`_update_operation_actions` joins them for the same reason, found
        late**: an operation's `availability` can be a function of
        `document.selection` (`palette_space.refuse_indexed_selection`, which
        every adjustment shipped so far uses), so a rect-select drag that
        creates or clears a selection on an indexed document must recompute
        it here too. Missing this left the menu item's enabled state stale
        after a tool-driven selection change (only `select_all`/`deselect`
        called it, via `_after_selection_change`), while `run_operation`'s own
        defensive re-check of `availability` still refused to apply, so the
        symptom was a menu item that looked clickable and silently did
        nothing rather than one that ever applied incorrectly.

        **`_update_geometry_actions` joins them for the identical reason,
        found while wiring Crop to Selection.** Its enablement is
        `document.selection is not None`, which a rect-select drag creates
        or clears exactly like `_update_operation_actions`'s predicate does,
        so it has the same stale-menu-item exposure through this path and
        needs the same narrow call rather than a dependency on the full
        `_update_document_actions` sweep this method deliberately skips.
        """
        with perf_trace.inner_phase("after-stroke"):
            self._refresh_title()
            self._update_history_actions()
            self._sync_selection()
            self._update_selection_actions()
            self._update_clipboard_actions()
            self._update_operation_actions()
            # A macro row's `check` is operation availability, so it goes stale the same way.
            self._update_macro_actions()
            self._update_geometry_actions()
            self._sync_offset_marker()
            # A stroke can be an offset drag, and the editor is the only surface
            # that shows the number the drag landed on.
            self._sync_offsets_dialog()
            # A stroke is the commonest way the pixel under a motionless cursor
            # changes, and the pointer is usually still sitting on what was just
            # painted, so the readout beside it is describing the colour that
            # pixel was a moment ago.
            self._refresh_cursor_readout()

    def _build_palette_actions(self) -> None:
        """Create the palette commands, in one place.

        Built **before** the menus, because the Image menu adds two of these
        by key and the Palette panel is handed the other two: both hosts
        share these objects rather than making their own, so a menu item and a
        button cannot disagree about state.
        """
        handlers = {
            "palette-recolour": self.recolour_palette_entry,
            "palette-primary": self.pick_primary_colour,
            "palette-swap": self.swap_colours,
            "palette-to-rgba": self.convert_to_truecolour,
            "palette-to-indexed": self.convert_to_indexed,
        }
        for key, label, status_tip in PALETTE_ACTIONS:
            action = QAction(label, self)
            action.setStatusTip(status_tip)
            self._apply_keybind_to(action, key)
            action.triggered.connect(handlers[key])
            # Added to the window as well as stored, so its shortcut (if one
            # is ever given) fires without it living in a menu.
            self.addAction(action)
            self._actions[key] = action

    def _build_tool_actions(self) -> None:
        """One checkable action per built tool, on the window and in no menu.

        **No Tools menu.** These exist to carry a shortcut, and the precedent
        is the palette commands: added to the window so the key fires without
        the command living in a menu. A ninth menu would be a new chrome band
        for four items that the Tools panel already shows.

        The group is what makes "one tool is active" true of the actions rather
        than merely intended, and `select_tool` ticks the matching one, so the
        panel, the group and the canvas cannot disagree about which tool is
        live, whichever of the three the user drove.

        **The members of a cycle group carry no shortcut of their own while
        they are sharing one.** Four enabled actions each holding `S` is the
        ambiguity Qt resolves by activating none of them; instead a carrier
        action per class owns the sequence and its trigger advances the cycle.
        The carriers are not checkable and not in `_tool_group`, which keeps
        them out of the exclusive group's re-trigger semantics entirely, and
        not in `self._actions` either: that dict is the complete table the
        keybind editor walks, and an entry there with no registry row behind it
        is a trap for the next thing that walks it.
        """
        from daubed.tools import TOOL_CLASSES

        self._tool_group = QActionGroup(self)
        self._tool_group.setExclusive(True)
        for name, tool_class in TOOL_CLASSES.items():
            command_id = f"tool-{name}"
            action = QAction(f"{tool_class.title} Tool", self, checkable=True)
            action.setStatusTip(f"Draw with the {tool_class.title.lower()} tool.")
            action.triggered.connect(
                lambda _checked=False, chosen=name: self.select_tool(chosen)
            )
            self._tool_group.addAction(action)
            self.addAction(action)
            self._actions[command_id] = action
            self._tool_actions[name] = action

        # One carrier per class the group can hold. A group of N splits into at
        # most N classes with two slots (a pair is the smallest class), so
        # they are all built once here rather than created and destroyed as the
        # user edits bindings.
        for index, group in enumerate(command_registry.CYCLE_GROUPS):
            carriers = []
            for slot in range(len(group)):
                carrier = QAction(f"Cycle Tools {index}.{slot}", self)
                carrier.triggered.connect(
                    lambda _checked=False, i=index, s=slot: self.cycle_tools(i, s)
                )
                # Added to the window, like the palette actions, so its key
                # fires without the command living in a menu.
                self.addAction(carrier)
                carriers.append(carrier)
            self._cycle_actions[index] = carriers

        # The starting tool was installed while the panels were built, before
        # any of these existed, so tick it now rather than leaving the group
        # showing nothing while the canvas is already driving one.
        selected = self.tools_panel.selected_tool
        if selected in self._tool_actions:
            self._tool_actions[selected].setChecked(True)
        self._rebuild_tool_shortcuts()

    def _build_tool_size_actions(self) -> None:
        """The four size commands, on the window and in no menu.

        Ordinary actions with their own keys, not members of `_tool_group` or
        `_tool_actions`: they select no tool, so a rebind takes the one-action
        path in `apply_keybind` rather than rebuilding the tool keys.
        """
        for command_id, label, direction, large, status_tip in TOOL_SIZE_ACTIONS:
            action = QAction(label, self)
            action.setStatusTip(status_tip)
            self._apply_keybind_to(action, command_id)
            action.triggered.connect(
                lambda _checked=False, d=direction, big=large: self.adjust_tool_size(
                    d * (self.tool_size_step if big else 1)
                )
            )
            self.addAction(action)
            self._actions[command_id] = action
            self._tool_size_actions[command_id] = action
        self._update_tool_size_actions()

    def _rebuild_tool_shortcuts(self) -> None:
        """Put each tool key on exactly one enabled action, then retell the panel.

        Every tool binding at once rather than the one that changed: a single
        edit can form or dissolve a class, and that moves the sequence between
        a carrier and a member action neither of which is the row being edited.
        """
        classes = command_registry.cycle_classes(self._keybinds)
        cycling: dict[str, list[str]] = {}
        for index, carriers in self._cycle_actions.items():
            group_classes = classes.get(index, ())
            for slot, carrier in enumerate(carriers):
                if slot >= len(group_classes):
                    carrier.setShortcut(QKeySequence())
                    continue
                sequence, members = group_classes[slot]
                for member in members:
                    cycling.setdefault(member, []).append(sequence)
                carrier.setShortcut(QKeySequence(sequence))
        for name, action in self._tool_actions.items():
            command_id = f"tool-{name}"
            action.setShortcuts([
                QKeySequence(key) for key in self.keybinds_for(command_id)
                if not any(command_registry._same_sequence(key, shared)
                           for shared in cycling.get(command_id, ()))
            ])
        self._show_tool_keys_in_panel()

    def _cycle_partners(self) -> dict[str, tuple[tuple[str, tuple[str, ...]], ...]]:
        """Tool name to the titles of the tools its key currently walks."""
        from daubed.tools import TOOL_CLASSES

        partners = {}
        for command_id, classes in command_registry.cycle_partners(
            self._keybinds
        ).items():
            if not command_id.startswith("tool-"):
                continue
            name = command_id[len("tool-") :]
            partners[name] = tuple(
                (sequence, tuple(TOOL_CLASSES[other[len("tool-") :]].title
                                 for other in others))
                for sequence, others in classes
            )
        return partners

    def _bind_key_tips(self) -> None:
        """Give every command button outside the Tools panel its key in its tooltip.

        Bound here rather than by the panels, which stay unaware of command
        ids. The Tools panel composes its own suffix (`_show_tool_keys_in_panel`)
        and the options strip and Sprite Offsets dialog bind the buttons they
        build later.
        """
        bind = self._key_tips.bind
        for action in self._toolbar_icon_names:
            bind(self.toolbar.widgetForAction(action), self._action_id(action))
        bind(self._fit_button, "view-zoom-fit")
        palette = self.palette_panel
        bind(palette.swap_button, "palette-swap")
        bind(palette.load_button, "palette-load")
        bind(palette.recolour_button, "palette-recolour-many")
        bind(self.colours_panel.picker_button, "palette-primary")
        # Disabled on an indexed image, where the key swaps palette entries instead.
        bind(self.colours_panel.swap_button, "palette-swap")
        layers = self.layers_panel
        for button, command_id in (
            (layers.add_button, "layer-add"),
            (layers.group_button, "layer-group"),
            (layers.duplicate_button, "layer-duplicate"),
            (layers.delete_button, "layer-delete"),
            (layers.raise_button, "layer-raise"),
            (layers.lower_button, "layer-lower"),
            (layers.frame_prev_button, "frame-prev"),
            (layers.frame_next_button, "frame-next"),
            (layers.onion_button, "view-onion-skin"),
            (layers.play_button, "frame-play"),
        ):
            bind(button, command_id)
        # What `merge_button_clicked` runs, re-read whenever the tip is rewritten.
        bind(layers.merge_button, lambda: (
            "layer-merge-selected" if layers.is_multi_selected() else "layer-merge"
        ))
        preview = self.palette_preview_dock
        bind(preview.light_check, "view-light-preview")
        bind(preview.cycle_check, "view-palette-cycle")

    def _action_id(self, action: QAction) -> str:
        return next(cid for cid, candidate in self._actions.items() if candidate is action)

    def _show_tool_keys_in_panel(self) -> None:
        """Append each tool's key to its panel button's tooltip.

        A shortcut with no menu item has nowhere else to be discovered, and a
        key nobody can find is the same as one that is not bound. Re-run
        whenever a binding changes, so the tooltip cannot outlive the key it
        names.

        Read from the resolved bindings rather than from the action, because a
        tool sharing a cycle key does not carry it: reading the action would
        silently blank every selection tool's tooltip, which is that same
        failure with the key still working. The cycle is named too: four
        buttons all reading a bare `(S)` would leave the preferences dialog as
        the only place it is discoverable at all.
        """
        partners = self._cycle_partners()
        for name in self.tools_panel.buttons:
            if name not in self._tool_actions:
                continue
            # The panel composes the tip, so an un-refusal gets the key back.
            # The status tip stays bare; "Pencil. Draw..." there stutters.
            suffix = key_suffix(self._keybinds.get(f"tool-{name}", ("", "")))
            if not suffix:
                self.tools_panel.set_key_suffix(name, "")
                continue
            # The parenthesis closes before the cycle text on purpose: the
            # key is what a reader is looking for, and it stays findable as
            # `(S)` whether or not anything shares it.
            for key, with_others in partners.get(name, ()):
                native = QKeySequence(key).toString(QKeySequence.NativeText)
                suffix += f" {native} cycles with {', '.join(with_others)}"
            self.tools_panel.set_key_suffix(name, suffix)

    def cycle_tools(self, group_index: int, slot: int = 0) -> None:
        """Advance one cycle group's key to the next tool it walks.

        Driven by which tool is *active*, with no counter of its own. The Tools
        panel's buttons are their own `QButtonGroup` rather than views onto
        these actions, so a cycle with its own position would desync the moment
        the user clicked a member in the panel; derived from the active tool it
        cannot. A tool outside the class (including no tool at all) lands on
        the first member, which keeps today's meaning of the key exactly.
        """
        classes = command_registry.cycle_classes(self._keybinds).get(group_index, ())
        if slot >= len(classes):
            return
        names = [command_id[len("tool-") :] for command_id in classes[slot][1]]
        active = getattr(self.canvas.tool, "name", None)
        position = names.index(active) + 1 if active in names else 0
        self.select_tool(names[position % len(names)])

    def show_preferences(self) -> None:
        """Open the settings dialog, building it once and reusing it.

        Reused rather than rebuilt so that reopening it does not lose which tab
        the user was on, and modeless so a binding can be tried against the
        real window without closing the dialog first.
        """
        from daubed.ui.settings_dialog import SettingsDialog

        if getattr(self, "_settings_dialog", None) is None:
            self._settings_dialog = SettingsDialog(self)
        self._settings_dialog.show()
        self._settings_dialog.raise_()
        self._settings_dialog.activateWindow()

    def rebuild_preferences(self, old) -> None:
        """Replace the Preferences dialog `old` with a fresh one on the same
        tab, after a settings import changed what its controls show."""
        tab = old.tabs.currentIndex()
        if getattr(self, "_settings_dialog", None) is old:
            self._settings_dialog = None
        old.close()
        old.deleteLater()
        self.show_preferences()
        self._settings_dialog.tabs.setCurrentIndex(tab)

    def show_offsets_editor(self) -> None:
        """Open the sprite-offset editor, built once and reused, modeless.

        The same build-once-reuse-modeless shape as `show_preferences`. The
        dialog's own preview pane is the drag surface now, so this installs no
        tool and leaves whatever the user had active alone. The canvas still
        shows the crosshair while the editor is open; `_sync_offset_marker`
        gates on `dialog.isVisible()`, so that call has to come after `.show()`
        or the dialog is not visible yet and the crosshair never appears on
        first open.
        """
        from daubed.ui.offsets_dialog import OffsetsDialog

        if getattr(self, "_offsets_dialog", None) is None:
            self._offsets_dialog = OffsetsDialog(self)
        self._offsets_dialog.show()
        self._offsets_dialog.raise_()
        self._offsets_dialog.activateWindow()
        self._sync_offset_marker()

    def apply_offsets_preset(self, name: str) -> bool:
        """The offset editor's preset `name` over a strip multi-selection,
        after asking. True when this handled it (ran, or the user cancelled);
        False for a selection of one or This Image Only, which leaves the
        editor's own single-image commit to run.

        Each image's origin is the preset computed from its own size, one
        "Set Offsets" item per image as the editor records alone.
        """
        if self._document is None or len(self._docset.selection()) < 2:
            return False
        from daubed.ui.offsets_dialog import preset_offsets

        targets = self._geometry_targets(f"{name} offsets")
        if targets is None:
            return True
        if len(targets) == 1:
            return False
        self._run_geometry(
            targets,
            lambda document: commands.set_offsets(
                document, preset_offsets(document.size, name), description="Set Offsets"
            ),
            description="Set Offsets",
        )
        return True

    def open_documents(self) -> list[tuple[int, str, object, Document]]:
        """`(uid, display name, path, document)` per open image, in strip
        order, for the offsets editor's reference combo."""
        return [
            (entry.uid, name, entry.path, entry.document)
            for entry, name in zip(self._docset, self._docset.display_names())
        ]

    @property
    def active_uid(self) -> int | None:
        active = self._docset.active
        return active.uid if active is not None else None

    @property
    def copied_offsets(self) -> Point | None:
        """What Copy Sprite Offsets last stored, or None."""
        return self._copied_offsets

    def copy_offsets(self) -> None:
        """Remember the active image's origin for Apply Sprite Offsets.

        Records no history, so it restates the two actions and the editor
        itself rather than waiting for a history change that never comes.
        """
        document = self._document
        if document is None or document.offsets is None:
            return
        self._copied_offsets = document.offsets
        self._show_status_message(
            f"Copied sprite offsets {document.offsets.x}, {document.offsets.y}.", 5000
        )
        self._update_geometry_actions()
        self._sync_offsets_dialog()

    def apply_copied_offsets(self) -> None:
        """Give the copied origin to the active image, or to each image of a
        strip multi-selection after asking: one "Apply Offsets" item per image,
        labelled apart from "Set Offsets" so History says where it came from.
        Only ever sets an origin, never clears one."""
        offsets = self._copied_offsets
        if self._document is None or offsets is None:
            return
        targets = self._geometry_targets("Apply Offsets")
        if targets is None:
            return
        self._run_geometry(
            targets,
            lambda document: commands.set_offsets(
                document, offsets, description="Apply Offsets"
            ),
            description="Apply Offsets",
            no_op_message=f"Already at {offsets.x}, {offsets.y}.",
        )

    def offsets_editor_closed(self) -> None:
        """Drop the crosshair now that the editor is closed.

        No tool to restore: the dialog's own preview is the only drag surface.
        `done()` calls `super().done(result)` before this runs, so the dialog
        is already hidden and `_sync_offset_marker`'s `isVisible()` check
        already reads False here.
        """
        self._sync_offset_marker()

    def show_animation_properties(self) -> None:
        """Ask for the loop count and record it as one undo step.

        Refused on a still as well as greyed: a shortcut reaches this too, and
        a count set on one frame would make a still save as an animation.
        """
        from daubed.ui.animation_dialog import AnimationPropertiesDialog

        document = self._document
        if document is None or len(frame_sequence(document)) < 2:
            return
        dialog = AnimationPropertiesDialog(document.loop_count, self)
        # What the spin opened on: 0 for an unstated count, 65535 for a larger one.
        shown = dialog.loop_count()
        if dialog.exec_() != QDialog.Accepted:
            return
        # Unchanged is not an edit: an unstated count must not become an explicit 0.
        if dialog.loop_count() == shown:
            return
        if commands.set_loop_count(
            document, dialog.loop_count(), description="Loop Count"
        ):
            self._after_history_change()

    def offsets_changed(self) -> None:
        """The editor has recorded an offset; catch the window up with it.

        `commands.set_offsets` moves the document and stops there, so every
        surface reading it is stale until something says so: the canvas
        crosshair, the History panel, the title bar's modified marker and
        Undo's own enablement. `_after_history_change` is exactly the set of
        refreshes a new history item needs, and this *is* a new history item,
        so it is called rather than reimplemented one refresh at a time.

        It calls back into the editor through `_sync_offsets_dialog`, which is
        deliberate rather than circular: the editor restates its controls
        behind `blockSignals`, so the round trip ends there instead of
        reporting the restated value as a second edit.
        """
        self._after_history_change()

    def show_color_profile(self) -> None:
        """Show the document's colour profile and record what the user picks:
        an Assign (the tag alone) or a Convert to sRGB (the stored colours),
        each one undo step, with its result line on the status bar."""
        from daubed.ui.color_profile_dialog import ColorProfileDialog

        document = self._document
        if document is None:
            return
        dialog = ColorProfileDialog(document.color_profile, self)
        if dialog.exec_() != QDialog.Accepted or dialog.choice() is None:
            return
        action, profile = dialog.choice()
        if action == "assign":
            if commands.assign_color_profile(document, profile):
                self._after_history_change()
                self._show_status_message(
                    "Removed the colour profile tag; no colour changed."
                    if profile is None
                    else f"Tagged as {color_profile.tag_text(profile)}; no colour changed.",
                    8000,
                )
            return
        # A floating piece holds colours in the old space; landed first, it
        # is converted with everything else.
        self.canvas.commit_tool()
        try:
            result = commands.convert_to_srgb(document)
        except color_profile.ProfileConversionRefused as refused:
            reason = str(refused)
            self._show_status_message(reason[:1].upper() + reason[1:] + ".", 8000)
            return
        self._after_palette_change()
        self._show_status_message(result.message, 8000)

    def show_image_statistics(self) -> None:
        """Open Image Statistics, built once and reused, modeless, computing
        straight away whatever it costs: the user just asked for it."""
        from daubed.ui.image_stats_dialog import ImageStatsDialog

        if getattr(self, "_image_stats_dialog", None) is None:
            self._image_stats_dialog = ImageStatsDialog(self)
            self._image_stats_dialog.colour_chosen.connect(self._picked_value)
        dialog = self._image_stats_dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.refresh_from_document()

    def _sync_image_stats_dialog(self) -> None:
        """Tell an open Image Statistics that its numbers may be stale. It
        debounces, so calling this from every refresh path costs nothing."""
        dialog = getattr(self, "_image_stats_dialog", None)
        if dialog is not None and dialog.isVisible():
            dialog.mark_stale()

    def _sync_offsets_dialog(self) -> None:
        """Restate the open editor from the document, if there is one open.

        The editor holds no document of its own, so this is the whole of what
        a document swap, a canvas drag or an undo has to do for it.
        """
        dialog = getattr(self, "_offsets_dialog", None)
        if dialog is not None:
            dialog.refresh_from_document()

    def _add_unbuilt(self, menu, text: str, status_tip: str) -> QAction:
        """An action for something the program does not do yet.

        Present, named, and disabled, with a status tip saying why. Deliberate
        rather than an oversight: a menu that opens onto nothing is worse than
        one that opens onto greyed items naming what is coming.
        """
        action = QAction(text, self)
        action.setEnabled(False)
        action.setStatusTip(status_tip)
        menu.addAction(action)
        return action

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def _add_operations_for(self, menu, menu_key: str, leading_rows=None) -> None:
        """Every registered operation whose `menu` field is `menu_key`, one
        submenu per category as `menu_layout` groups them, then any
        uncategorised rows after a separator.

        The extra level changes no command id: an operation's id stays
        `<menu>-<name>`, so a stored keybind survives it moving submenu.
        """
        from daubed.ops import menu_layout

        submenus, top_level = menu_layout(menu_key)
        for label, names in submenus:
            # An addon's label is literal text, like a macro title: no mnemonic.
            submenu = menu.addMenu(label.replace("&", "&&"))
            if leading_rows and label in leading_rows:
                leading_rows[label](submenu)
            for name in names:
                self._add_operation_action(submenu, name)
        if submenus and top_level:
            menu.addSeparator()
        for name in top_level:
            self._add_operation_action(menu, name)

    def _add_operation_action(self, menu, name: str) -> QAction:
        """A menu item for a registered operation, wired to `run_operation`
        and, like every other menu action, keyed through the registry.

        Not built through `_add_action`: that helper takes a literal
        `command_id`, and an operation's id is generated from the operation
        itself (`<menu>-<name>`), the same as `command_registry`'s own row for
        it. Joins `_actions` as well as `_operation_actions` so the keybind
        editor can see and rebind it; `_operation_actions` stays too, since
        `run_operation` and the availability sweep look actions up by the bare
        operation name, not by the prefixed command id.
        """
        operation = self._operation(name)
        command_id = f"{operation.menu}-{name}"
        action = QAction(operation.title, self)
        self._apply_keybind_to(action, command_id)
        action.setStatusTip(operation.status_tip)
        self._command_tips[command_id] = operation.status_tip
        action.triggered.connect(
            lambda _checked=False, op_name=name: self.run_operation(op_name)
        )
        menu.addAction(action)
        if operation.icon and not operation.icon.startswith(ADDON_ICON_PREFIX):
            self._menu_icon_actions.setdefault(menu, {})[action] = operation.icon
        self._operation_actions[name] = action
        self._actions[command_id] = action
        return action

    def _operation(self, name: str):
        """One instance per operation name, built lazily and kept for the
        life of the window, mirroring how `self._tools` holds a tool."""
        from daubed.ops import OPERATIONS

        operation = self._operations.get(name)
        if operation is None:
            operation = self._operations[name] = OPERATIONS[name]()
        return operation

    def _tool_operation_values(self, name: str):
        """`ToolContext.operation_values`: this window's operation `name` and
        the values its menu item would apply now, or None for a name no
        operation answers to (an addon since unloaded)."""
        from daubed.ops import OPERATIONS

        if name not in OPERATIONS:
            return None
        operation = self._operation(name)
        # The same map `_apply_operation` hands to `apply`.
        return operation, operation.options

    def run_operation(self, name: str) -> None:
        """Show the parameter dialog if there is one, then apply and record.

        A zero-parameter operation has no dialog to show: it applies the
        moment it is chosen. `can_open` is asked again here rather than
        trusted from the action's enabled state, the same defensive habit
        `cut()` and the layer commands already keep, so a call that reaches
        here anyway (a stray script, a stale enabled state) puts the reason
        in the status bar and changes nothing rather than raising.

        A `long_running` operation is handed a progress dialog to report
        through, and a `Cancelled` from it means nothing changed: the
        operation built into a working copy that never reached the document,
        so it takes the same path as an `apply` returning False. A call that
        arrives while another operation is still running is ignored.

        With several images selected in the strip, `ask_selection_run` comes
        first. Run on all of them, the one dialog is built against the active
        image and its values go to every selected image through
        `_apply_operation_to`, still under this method's running flag.
        """
        self._guarded_operation(functools.partial(self._run_operation, name))

    def repeat_last_effect(self, *, reopen: bool = False) -> None:
        """Reuse the last successful menu operation on just the active image."""
        self._guarded_operation(functools.partial(self._run_operation, None, reopen=reopen))

    def _guarded_operation(self, run) -> None:
        if self._operation_running:
            return
        # Holds nothing, so it ends rather than refusing (`_pending_canvas_edit_refusal`).
        self.canvas.end_empty_placement()
        self._operation_running = True
        try:
            run()
        finally:
            self._operation_running = False

    def _repeat_candidate(self):
        """A detached holder for gates and dialogs that read instance options."""
        if self._last_effect is None:
            return None
        from daubed.ops import OPERATIONS

        name, values = self._last_effect
        operation = OPERATIONS[name]()
        for key, value in _built_operation_values(operation, deepcopy(values)).items():
            operation.set_option(key, value)
        return operation

    def _repeat_refusal(self, operation, members, *, reopen: bool) -> str:
        from daubed.ops.over_layers import layers_refusal, runs_per_layer

        if operation is None:
            return "No adjustment or effect has been applied yet."
        document = self._document
        if document is None:
            return "Open an image to repeat the last effect."
        if not operation.opens_new_image and (reason := self._pending_canvas_edit_refusal()):
            return reason
        if reopen and not (operation.dialog or operation.options_schema()):
            return "This operation has no options dialog to reopen."
        if operation.opens_new_image:
            return self._derived_edit_refusal()
        values = operation.options
        availability = (
            operation.can_open(document) if reopen else operation.can_run(document, values)
        )
        if not availability.enabled:
            return availability.reason
        if len(members) > 1 and runs_per_layer(operation, document, values):
            return layers_refusal(operation, document, members, values, opening=reopen)
        return ""

    def _pending_canvas_edit_refusal(self) -> str:
        """Why an operation may not run over the canvas right now, or "".

        **An empty typing placement is not a reason**: it holds nothing, so
        the operation runs and ends it (`canvas.end_empty_placement`, from
        `_guarded_operation` and the other run paths, or `commit_tool`).
        Ending it here instead would be wrong, since this also greys menu
        items after every stroke, the click that starts a placement among
        them. Typed text refuses, as any live tool's content does.
        """
        if self.canvas.tool_has_uncommitted_change or self.canvas.stroke_in_progress:
            return FINISH_CANVAS_EDIT
        return ""

    def _derived_edit_refusal(self) -> str:
        # A released floating piece can be committed; a held stroke cannot.
        if self.canvas.stroke_in_progress:
            return FINISH_CANVAS_EDIT
        return ""

    def _alpha_from_layer_refusal(self, *, check_active_group: bool = True) -> str:
        from daubed.core.layer import layer_refusal

        document = self._document
        if document is None:
            return "Open a truecolour image to use alpha from another layer."
        if reason := self._pending_canvas_edit_refusal():
            return reason
        if self._macro_recorder.is_recording:
            return STOP_RECORDING_FIRST
        if document.palette is not None:
            return "Alpha from Layer needs a truecolour image."
        if reason := layer_refusal(
            document.active_layer, document, check_active_group=check_active_group,
        ):
            return reason
        if len(document.layers) < 2:
            return "Add another layer to use as the alpha source."
        return ""

    def _update_alpha_from_layer_action(self) -> None:
        action = self._actions.get("layer-alpha-from-layer")
        if action is not None:
            reason = self._alpha_from_layer_refusal()
            action.setEnabled(not reason)
            action.setStatusTip(reason or ALPHA_FROM_LAYER_TIP)

    def alpha_from_layer(self) -> None:
        self._guarded_operation(self._alpha_from_layer)

    def _alpha_from_layer(self) -> None:
        from daubed.ops.kernel import CommitProgress, EdgeBehaviour, apply_kernel
        from daubed.ops.luma_alpha import alpha_from_layer_kernel
        from daubed.ui.alpha_from_layer_dialog import AlphaFromLayerDialog

        if reason := self._alpha_from_layer_refusal():
            self._show_status_message(reason, 5000)
            return
        self.stop_playback()
        document = self._document
        target = document.active_layer
        target_uid = target.uid

        def resolve_source(uid):
            if self._document is not document or document.active_layer.uid != target_uid:
                return None, "The active target changed. Reopen Alpha from Layer."
            if reason := self._alpha_from_layer_refusal(check_active_group=False):
                return None, reason
            if uid is None or uid == target_uid:
                return None, "Choose another layer as the source."
            index = document.layer_index_by_uid(uid)
            if index is None:
                return None, "The source layer is no longer in this image."
            return document.layers[index], ""

        try:
            dialog = AlphaFromLayerDialog(
                document, target, resolve_source, self, preview=self._set_operation_preview,
                remembered=self._dialog_memory.recall(dialog_memory.ALPHA_FROM_LAYER),
            )
            if dialog.exec_() != QDialog.Accepted:
                return
            self._dialog_memory.record(dialog_memory.ALPHA_FROM_LAYER, dialog.answer())
            uid, mode = dialog.values()
        finally:
            self._set_operation_preview(None)
        source, reason = resolve_source(uid)
        if source is None:
            self._show_status_message(reason, 5000)
            return
        with progress.open_progress(self, "Alpha from Layer") as reporter:
            commit = CommitProgress(reporter)
            try:
                changed = apply_kernel(
                    document, alpha_from_layer_kernel(source.pixels, mode, progress=commit),
                    radius=0, edge=EdgeBehaviour.CLAMP, description="Alpha from Layer",
                    before_write=commit.before_write,
                )
            except Cancelled:
                return
        if changed:
            self._after_history_change()

    def _color_lookup_refusal(self) -> str:
        from daubed.ops.color_lookup import color_lookup_refusal

        document = self._document
        if document is None:
            return COLOR_LOOKUP_NEEDS_IMAGE
        if reason := self._pending_canvas_edit_refusal():
            return reason
        if self._macro_recorder.is_recording:
            return COLOR_LOOKUP_NOT_RECORDED
        return color_lookup_refusal(document)

    def _update_color_lookup_action(self) -> None:
        action = self._actions.get("adjustments-color-lookup")
        if action is not None:
            reason = self._color_lookup_refusal()
            action.setEnabled(not reason)
            action.setStatusTip(reason or COLOR_LOOKUP_TIP)

    def color_lookup(self) -> None:
        self._guarded_operation(self._color_lookup)

    def _remember_color_lookup(self, path: str) -> None:
        self._color_lookup_recent = _recent_with(self._color_lookup_recent, path)

    def _remember_colormap(self, path: str) -> None:
        self._colormap_recent = _recent_with(self._colormap_recent, path)

    def _color_lookup(self) -> None:
        """Run Color Lookup on the active image, against the target captured
        when the dialog opened; a target changed by then is refused rather than
        silently swapped for the newly active one."""
        from daubed.core.cube_lut import prepare
        from daubed.io.cube_lut import read_cube
        from daubed.ops.color_lookup import DESCRIPTION, apply_color_lookup
        from daubed.ops.kernel import CommitProgress
        from daubed.ui.color_lookup_dialog import ColorLookupDialog

        if reason := self._color_lookup_refusal():
            self._show_status_message(reason, 5000)
            return
        self.stop_playback()
        document = self._document
        layer = document.active_layer
        selection = document.selection
        palette = document.palette
        revision = layer.revision

        def context_reason() -> str:
            if (self._document is not document or document.active_layer is not layer
                    or document.selection is not selection or document.palette is not palette
                    or (palette is None and layer.revision != revision)):
                return COLOR_LOOKUP_CONTEXT_CHANGED
            return self._color_lookup_refusal()

        def load(path, parent):
            with progress.open_progress(parent, "Loading Lookup Table") as reporter:
                return read_cube(path, progress=reporter)

        dialog = ColorLookupDialog(
            document, self, preview=self._set_operation_preview, load=load,
            recent=list(self._color_lookup_recent),
            remembered=self._dialog_memory.recall(dialog_memory.COLOR_LOOKUP),
        )
        try:
            if dialog.exec_() != QDialog.Accepted:
                return
            # The table stays held here for the session, replaced on the next OK.
            self._dialog_memory.record(dialog_memory.COLOR_LOOKUP, dialog.answer())
            lut, path, strength = dialog.values()
        finally:
            self._set_operation_preview(None)
            # It holds the document; the memory keeps the table.
            dialog.deleteLater()
        if reason := context_reason():
            self._show_status_message(reason, 5000)
            return
        transform = prepare(lut, strength)
        refused = []
        with progress.open_progress(self, DESCRIPTION) as reporter:
            commit = CommitProgress(reporter)

            def before_write() -> None:
                commit.before_write()
                # Nothing pumps events between here and the write.
                if reason := context_reason():
                    refused.append(reason)
                    raise Cancelled

            try:
                changed = apply_color_lookup(
                    document, transform, progress=commit, before_write=before_write,
                )
            except Cancelled:
                if refused:
                    self._show_status_message(refused[0], 5000)
                return
        self._remember_color_lookup(path)
        if changed:
            self._after_history_change()

    def _style_transfer_refusal(self) -> str:
        from daubed.ops.style_transfer import style_transfer_refusal

        document = self._document
        if document is None:
            return STYLE_TRANSFER_NEEDS_IMAGE
        if reason := self._pending_canvas_edit_refusal():
            return reason
        if self._macro_recorder.is_recording:
            return STYLE_TRANSFER_NOT_RECORDED
        if reason := style_transfer_refusal(document):
            return reason
        if not self._image_sources(document):
            return STYLE_TRANSFER_NEEDS_SOURCE
        return ""

    def _effect_brush_effect(self) -> str:
        """What the Effect Brush's Effect option holds: an operation's name
        or a fixed entry's key."""
        from daubed.tools import TOOL_CLASSES

        # Built here if never selected, so a stored Effect default counts.
        tool = self._built_tool("effect_brush", TOOL_CLASSES["effect_brush"])
        return str(tool.option("effect"))

    def _effect_brush_settings_refusal(self, *, pending: bool = True) -> str:
        """Why Effect Brush Settings cannot open right now, or "". The same
        answer greys the action and guards its handler. `pending=False`
        leaves out a canvas edit in progress, which every stroke is."""
        from daubed.ops import OPERATIONS
        from daubed.tools.effect_brush import (
            EFFECT_GONE,
            FIXED_NO_SETTINGS,
            brushable,
            effect_label,
            fixed_effect,
        )

        document = self._document
        if document is None:
            return EFFECT_BRUSH_SETTINGS_NEEDS_IMAGE
        name = self._effect_brush_effect()
        if (fixed := fixed_effect(name)) is not None:
            return FIXED_NO_SETTINGS.format(label=fixed.label)
        cls = OPERATIONS.get(name)
        if cls is None or not brushable(cls):
            return EFFECT_GONE
        operation = self._operation(name)
        if not (operation.dialog or operation.options_schema()):
            return EFFECT_BRUSH_NO_SETTINGS.format(label=effect_label(cls, name))
        # The dialog previews over the canvas, where a held piece is showing.
        if pending and (reason := self._pending_canvas_edit_refusal()):
            return reason
        return self._effect_brush_settings_document(operation)[1]

    def _effect_brush_settings_document(self, operation):
        """`(document to open Settings over, "")`, or `(None, reason)`.

        The active image, except where the brush itself asks about a
        stand-in: a colour effect on an indexed image with a selection
        (`effect_brush.without_selection`), which the brush paints and the
        operation's own menu item refuses.
        """
        from daubed.tools.effect_brush import without_selection

        document = self._document
        availability = operation.can_open(document)
        if availability.enabled:
            return document, ""
        bare = without_selection(document)
        if bare is not None:
            again = operation.can_open(bare)
            if not again.enabled:
                return None, again.reason
            if operation.preview_transform(operation.options, bare) is not None:
                return bare, ""
        return None, availability.reason

    def _update_effect_brush_settings_action(self) -> None:
        action = self._actions.get("effects-brush-settings")
        if action is not None:
            reason = self._effect_brush_settings_refusal()
            action.setEnabled(not reason)
            tip = EFFECT_BRUSH_SETTINGS_TIP
            operation = None if reason else self._operation(self._effect_brush_effect())
            if operation is not None and _brush_window_class(operation) is None:
                tip = EFFECT_BRUSH_SETTINGS_MODAL_TIP
            # Both tips: the strip's button shows the tooltip, the status bar the other.
            action.setStatusTip(reason or tip)
            action.setToolTip(reason or tip)
        self._sync_effect_brush_settings()

    def effect_brush_settings(self) -> None:
        """Open the chosen effect's settings and keep its values for the brush,
        applying nothing: the values are the operation's own, so its menu item
        opens on them too.

        An effect with a window class (`ui/effect_brush_settings.py`'s
        `BRUSH_WINDOWS`) opens as a modeless window that stores each edit, so
        the brush can be tuned between strokes. Every built-in effect has one;
        a dialog with no window class (an addon's) keeps the modal one, since
        it may make its own assumptions about being modal (counting once,
        driving a dock, picking from the canvas).
        """
        if self._operation_running:
            return
        from daubed.ops import OPERATIONS

        name = self._effect_brush_effect()
        cls = OPERATIONS.get(name)
        if cls is not None and _brush_window_class(cls) is None:
            self._guarded_operation(self._effect_brush_settings)
            return
        self.canvas.end_empty_placement()
        if reason := self._effect_brush_settings_refusal():
            self._show_status_message(reason, 5000)
            return
        # Playback's timer would keep moving the image under the preview.
        self.stop_playback()
        operation = self._operation(name)
        view_state = modes = None
        key = self._effect_brush_context(operation)[0]
        if key != self._effect_brush_window_key:
            view_state, modes = self._effect_brush_hand_over(key)
            self._close_effect_brush_window()
        if self._effect_brush_window is None:
            self._open_effect_brush_window(
                operation, self._effect_brush_window_position, view_state, modes,
            )
        window = self._effect_brush_window
        window.show()
        window.raise_()
        window.activateWindow()

    def _effect_brush_context(self, operation) -> tuple:
        """`(key, pins, asked)`: what an open settings window was built for,
        the objects whose ids the key holds, and the document it asks.

        The effect, the image, its kind and palette, the active layer (a
        stand-in is built over it) and whether the indexed stand-in applies.
        """
        document = self._document
        asked, _reason = self._effect_brush_settings_document(operation)
        pins = (document, document.palette, document.active_layer)
        key = (
            self._effect_brush_effect(), *(id(pin) for pin in pins), document.kind,
            asked is not document,
        )
        return key, pins, asked

    def _effect_brush_hand_over(self, key: tuple) -> tuple:
        """`(view_state, modes)` the open window hands a window for `key`
        replacing it for the same effect: what it shows (a tab, a channel)
        and its hold on Palette Preview's modes, which it then gives up.
        `(None, None)` for another effect."""
        window, old = self._effect_brush_window, self._effect_brush_window_key
        if window is None or old is None or old[0] != key[0]:
            return None, None
        return window.view_state(), window.take_hold()

    def _open_effect_brush_window(
        self, operation, position, view_state=None, modes=None,
    ) -> None:
        """Build the settings window for the current context, at `position`
        or, first time, the canvas's top-right corner, unshown, showing
        `view_state` from the window it replaces and taking over its `modes`."""
        name = self._effect_brush_effect()
        key, pins, asked = self._effect_brush_context(operation)
        canvas = self.canvas
        # The stored seed, not a fresh one: the window shows what the brush paints.
        arguments = {"keep_opening_seed": True, "aims": False}
        _factory, extra = self._operation_dialog_arguments(operation, asked, **arguments)
        if modes is not None:
            extra["modes"] = modes
        try:
            window = _brush_window_class(operation)(
                operation, asked, self,
                store=lambda values: self._store_effect_brush_values(name, values, asked),
                preview=self._set_operation_preview,
                current_preview=lambda: canvas.preview,
                may_preview=lambda: not (
                    canvas.stroke_in_progress or self.is_playing or self._operation_running
                ),
                inputs=lambda: self._operation_dialog_arguments(operation, asked, **arguments)[1],
                **extra,
            )
            if view_state is not None:
                window.restore_view_state(view_state)
        except BaseException:
            # The old window gave its hold up already: put the toggles back.
            if modes is not None:
                modes.release(False)
            raise
        window.setEnabled(not self._operation_running)
        window.finished.connect(lambda _result, shut=window: self._forget_effect_brush_window(shut))
        window.resize(window.sizeHint())
        if position is None:
            # A parented dialog centres over the window, which is where you paint.
            viewport = canvas.viewport()
            corner = viewport.mapToGlobal(viewport.rect().topRight())
            inset = canvas.frameWidth() + self.style().pixelMetric(QStyle.PM_LayoutRightMargin)
            position = QPoint(corner.x() - window.width() - inset, corner.y() + inset)
        window.move(position)
        self._effect_brush_window = window
        self._effect_brush_window_key = key
        self._effect_brush_window_pins = pins

    def _forget_effect_brush_window(self, window) -> None:
        if self._effect_brush_window is window:
            self._effect_brush_window_position = window.pos()
            self._effect_brush_window = None
            self._effect_brush_window_key = None
            self._effect_brush_window_pins = ()

    def _close_effect_brush_window(self) -> None:
        window = self._effect_brush_window
        if window is not None:
            window.shut()
            self._forget_effect_brush_window(window)

    @contextlib.contextmanager
    def _one_effect_brush_sync(self):
        """Fold every `_sync_effect_brush_settings` asked for inside into one,
        run on the way out: each sync rebuilds a showing preview, so a sweep
        reaching it twice would build the same preview twice."""
        if self._effect_brush_sync_pending is not None:
            yield
            return
        self._effect_brush_sync_pending = False
        try:
            yield
        finally:
            pending, self._effect_brush_sync_pending = self._effect_brush_sync_pending, None
        if pending:
            self._sync_effect_brush_settings()

    def _sync_effect_brush_settings(self) -> None:
        """Keep an open settings window on what the brush paints now.

        Closed where Settings would refuse (a stroke in progress aside) or
        the effect has no window class: never a modal dialog from here,
        inside a signal handler. Rebuilt in place when its context moved,
        taking activation only if the old one had it and, for the same
        effect, its view state. Otherwise a showing preview is rebuilt
        against the image as it now is. Idempotent: an unchanged context
        builds nothing. Inside `_one_effect_brush_sync` it only asks for the
        one sync that runs at its end.
        """
        window = self._effect_brush_window
        if window is None:
            return
        if self._effect_brush_sync_pending is not None:
            self._effect_brush_sync_pending = True
            return
        operation = None
        if not self._effect_brush_settings_refusal(pending=False):
            operation = self._operation(self._effect_brush_effect())
        if operation is None or _brush_window_class(operation) is None:
            self._close_effect_brush_window()
            return
        key = self._effect_brush_context(operation)[0]
        if key == self._effect_brush_window_key:
            if not self.canvas.stroke_in_progress:
                window.refresh_preview()
            return
        active = window.isActiveWindow()
        position = window.pos()
        view_state, modes = self._effect_brush_hand_over(key)
        self._close_effect_brush_window()
        self._open_effect_brush_window(operation, position, view_state, modes)
        replacement = self._effect_brush_window
        replacement.show_inactive(not active)
        if active:
            replacement.raise_()
            replacement.activateWindow()

    def _effect_brush_stroke_started(self) -> None:
        if self._effect_brush_window is not None:
            self._effect_brush_window.stroke_started()

    def _suspend_effect_brush_preview(self) -> None:
        """Join the settings window's preview build before a write (undo,
        redo) the window let through; the refresh after it builds anew."""
        if self._effect_brush_window is not None:
            self._effect_brush_window.suspend_preview()

    def _store_effect_brush_values(self, name: str, values: dict, document) -> str:
        """The settings window's store: the refusal, worded even when the
        operation gave no reason, or "" once stored."""
        reason = self._store_operation_values_reason(name, values, document=document)
        return "" if reason is None else reason or STORE_REFUSED

    def _effect_brush_settings(self) -> None:
        if reason := self._effect_brush_settings_refusal():
            self._show_status_message(reason, 5000)
            return
        document = self._document
        name = self._effect_brush_effect()
        operation = self._operation(name)
        asked, _reason = self._effect_brush_settings_document(operation)
        # Playback's timer would keep changing the image inside the modal dialog.
        self.stop_playback()
        try:
            # The stored seed, not a fresh one: the dialog shows what the brush paints.
            dialog = self.operation_dialog(
                operation, asked, self, preview=self._set_operation_preview,
                keep_opening_seed=True, aims=False,
            )
            plain = _plain_title(dialog.windowTitle(), name)
            dialog.setWindowTitle(f"{plain} (Effect Brush)")
            if dialog.exec_() != QDialog.Accepted:
                return
            values = _built_operation_values(operation, dialog.values())
        finally:
            self._set_operation_preview(None)
        if self._document is not document:
            self._show_status_message("The active image changed. Reopen the settings.", 5000)
            return
        self._store_operation_values(name, values, document=asked)

    def _update_style_transfer_action(self) -> None:
        action = self._actions.get("effects-style-transfer")
        if action is not None:
            reason = self._style_transfer_refusal()
            action.setEnabled(not reason)
            action.setStatusTip(reason or STYLE_TRANSFER_TIP)

    def style_transfer(self) -> None:
        self._guarded_operation(self._style_transfer)

    def _style_transfer(self) -> None:
        """Run Style Transfer on the active layer, against the target captured
        when the dialog opened; a target changed by then is refused rather
        than silently swapped for the newly active one."""
        from daubed.ops.kernel import CommitProgress
        from daubed.ops.style_transfer import DESCRIPTION, apply_style_transfer
        from daubed.ui.style_transfer_dialog import StyleTransferDialog

        if reason := self._style_transfer_refusal():
            self._show_status_message(reason, 5000)
            return
        self.stop_playback()
        document = self._document
        layer = document.active_layer
        selection = document.selection
        palette = document.palette
        revision = layer.revision

        def context_reason() -> str:
            # The quilt was scored on these pixels, so the revision counts on
            # an indexed image too.
            if (self._document is not document or document.active_layer is not layer
                    or document.selection is not selection or document.palette is not palette
                    or layer.revision != revision):
                return STYLE_TRANSFER_CONTEXT_CHANGED
            return self._style_transfer_refusal()

        dialog = StyleTransferDialog(
            document, self, preview=self._set_operation_preview,
            sources=self._image_sources(document), settings=self._style_transfer_settings,
        )
        try:
            if dialog.exec_() != QDialog.Accepted:
                return
            render = dialog.render()
        finally:
            self._set_operation_preview(None)
            # It holds a snapshot of the source image; nothing reads it after.
            dialog.deleteLater()
        self._style_transfer_settings = render.settings
        if reason := context_reason():
            self._show_status_message(reason, 5000)
            return
        refused = []
        with progress.open_progress(self, DESCRIPTION) as reporter:
            commit = CommitProgress(reporter)

            def before_write() -> None:
                commit.before_write()
                # Nothing pumps events between here and the write.
                if reason := context_reason():
                    refused.append(reason)
                    raise Cancelled

            try:
                changed = apply_style_transfer(
                    document, render, progress=commit, before_write=before_write,
                )
            except Cancelled:
                if refused:
                    self._show_status_message(refused[0], 5000)
                return
        if changed:
            self._after_history_change()

    def _displace_refusal(self) -> str:
        from daubed.ops.displace import displace_refusal

        document = self._document
        if document is None:
            return DISPLACE_NEEDS_IMAGE
        if reason := self._pending_canvas_edit_refusal():
            return reason
        if self._macro_recorder.is_recording:
            return DISPLACE_NOT_RECORDED
        if reason := displace_refusal(document):
            return reason
        if not self._image_sources(document):
            return DISPLACE_NEEDS_SOURCE
        return ""

    def _update_displace_action(self) -> None:
        action = self._actions.get("effects-displace-by-map")
        if action is not None:
            reason = self._displace_refusal()
            action.setEnabled(not reason)
            action.setStatusTip(reason or DISPLACE_TIP)

    def displace_by_map(self) -> None:
        self._guarded_operation(self._displace_by_map)

    def _displace_by_map(self) -> None:
        """Run Displace by Map on the active layer, against the target
        captured when the dialog opened, as Style Transfer does. The map is
        offered again next time by what it was read from, and read afresh."""
        import weakref

        from daubed.ops.displace import DESCRIPTION, apply_displace
        from daubed.ops.kernel import CommitProgress
        from daubed.ui.displace_dialog import DisplaceDialog

        if reason := self._displace_refusal():
            self._show_status_message(reason, 5000)
            return
        self.stop_playback()
        document = self._document
        layer = document.active_layer
        selection = document.selection
        palette = document.palette
        revision = layer.revision

        def context_reason() -> str:
            # The request was built for this size and palette.
            if (self._document is not document or document.active_layer is not layer
                    or document.selection is not selection or document.palette is not palette
                    or layer.revision != revision):
                return DISPLACE_CONTEXT_CHANGED
            return self._displace_refusal()

        remembered = None if self._displace_source is None else self._displace_source()
        dialog = None
        try:
            # Inside the try: opening on a remembered map shows its preview.
            dialog = DisplaceDialog(
                document, self, preview=self._set_operation_preview,
                sources=self._image_sources(document), settings=self._displace_settings,
                source_key=remembered,
            )
            if dialog.exec_() != QDialog.Accepted:
                return
            warp = dialog.warp()
            settings = dialog.settings()
            source = dialog.source_key()
        finally:
            self._set_operation_preview(None)
            # It holds a snapshot of the map and its fields; nothing reads them after.
            if dialog is not None:
                dialog.deleteLater()
        self._displace_settings = settings
        self._displace_source = None if source is None else weakref.ref(source)
        if reason := context_reason():
            self._show_status_message(reason, 5000)
            return
        refused = []
        with progress.open_progress(self, DESCRIPTION) as reporter:
            commit = CommitProgress(reporter)

            def before_write() -> None:
                commit.before_write()
                # Nothing pumps events between here and the write.
                if reason := context_reason():
                    refused.append(reason)
                    raise Cancelled

            try:
                changed = apply_displace(
                    document, warp, progress=commit, before_write=before_write,
                )
            except Cancelled:
                if refused:
                    self._show_status_message(refused[0], 5000)
                return
        if changed:
            self._after_history_change()

    def _synthesise_texture_refusal(self) -> str:
        """Cheap enough for every sweep: reads no pixels. An empty or
        oversized sample is reported when the command runs."""
        from daubed.ops.texture_synthesis import group_refusal

        document = self._document
        if document is None:
            return SYNTHESISE_TEXTURE_NEEDS_IMAGE
        if reason := self._derived_edit_refusal():
            return reason
        if self._macro_recorder.is_recording:
            return SYNTHESISE_TEXTURE_NOT_RECORDED
        return group_refusal(document)

    def _update_synthesise_texture_action(self) -> None:
        action = self._actions.get("effects-synthesise-texture")
        if action is not None:
            reason = self._synthesise_texture_refusal()
            action.setEnabled(not reason)
            action.setStatusTip(reason or SYNTHESISE_TEXTURE_TIP)

    def synthesise_texture(self) -> None:
        self._guarded_operation(self._synthesise_texture)

    def _synthesise_texture(self) -> None:
        """Open a new image quilted from a sample of the active layer. The
        open image is read, never edited, so nothing is recorded."""
        from daubed.ops.texture_synthesis import DESCRIPTION, synthesis_refusal, synthesise_document
        from daubed.ui.texture_synthesis_dialog import TextureSynthesisDialog

        if reason := self._synthesise_texture_refusal():
            self._show_status_message(reason, 5000)
            return
        # A floating piece is part of the layer, so it lands before the read.
        self.canvas.commit_tool()
        self.stop_playback()
        document = self._document
        if reason := synthesis_refusal(document):
            self._show_status_message(reason, 5000)
            return
        if self._texture_synthesis_executor is None:
            from daubed.ui import preview_worker
            self._texture_synthesis_executor = preview_worker.default_executor()
        dialog = TextureSynthesisDialog(document, self, settings=self._texture_synthesis_settings,
                                        executor=self._texture_synthesis_executor)
        try:
            if dialog.exec_() != QDialog.Accepted:
                return
            settings = dialog.settings()
            result = dialog.finished_result()
        finally:
            dialog.deleteLater()
        self._texture_synthesis_settings = settings
        if result is None:
            with progress.open_progress(self, DESCRIPTION) as reporter:
                try:
                    result = synthesise_document(document, settings, progress=reporter)
                except Cancelled:
                    return
                except ValueError as error:
                    self._show_status_message(str(error), 5000)
                    return
        # Before adopting, so an edge-wrap note from `_adopt_document` outranks it.
        self._show_status_message(
            f"New {result.size.w}x{result.size.h} texture from the sample.", 4000,
        )
        self._adopt_document(result, None, append=True)

    def _run_operation(self, name: str | None, *, reopen: bool = False) -> None:
        from daubed.ops.over_layers import layers_refusal, runs_per_layer

        repeating = name is None
        if self._document is None and not repeating:
            return
        operation = self._repeat_candidate() if repeating else self._operation(name)
        if self._document is not None and operation is not None and operation.opens_new_image:
            self._run_derived_operation(operation, repeating=repeating, reopen=reopen)
            return
        document = self._document
        members = self._operation_layer_members()
        if repeating:
            reason = self._repeat_refusal(operation, members, reopen=reopen)
            if reason:
                self._show_status_message(reason, 5000)
                return
            name = operation.name
            values = _built_operation_values(operation, operation.options)
            targets = [self._docset.active]
            # Preview needs all candidates: editing options can change the write scope.
            layer_targets = members if len(members) > 1 else None
        else:
            if name in CHANNEL_OPERATIONS and (reason := self._pending_canvas_edit_refusal()):
                self._show_status_message(reason, 5000)
                return
            availability = operation.can_open(document)
            if not availability.enabled:
                self._show_status_message(availability.reason, 5000)
                return
            values = {}
            # The dialog can widen the write scope from the stored values' (a
            # Select output left behind, then Erase chosen), so its defaults count too.
            defaults = {option.name: option.default for option in operation.options_schema()}
            if len(members) < 2 or not (
                runs_per_layer(operation, document)
                or runs_per_layer(operation, document, defaults)
            ):
                members = []
            # Ask before the dialog, so the target is known while setting values.
            targets = self._docset.selection()
            if len(targets) > 1:
                extra = {"layers": len(members)} if members else {}
                answer = self._ask_selection_run(
                    _plain_title(operation.title, name), len(targets), **extra
                )
                if answer is None:
                    return
                if answer == "one":
                    targets = [self._docset.active]
            layer_targets = members if len(targets) == 1 and members else None
            if layer_targets is not None:
                reason = layers_refusal(operation, document, layer_targets, opening=True)
                if reason:
                    self._show_status_message(reason, 5000)
                    return
        # The dialog's last preview render, if apply may be able to commit it.
        prepared: list = []
        if reopen or (not repeating and (operation.dialog or operation.options_schema())):
            if name in CHANNEL_OPERATIONS and (reason := self._pending_canvas_edit_refusal()):
                self._show_status_message(reason, 5000)
                return
            if not self._choose_operation_values(
                operation, document, values, targets, layer_targets, reopen=reopen,
                prepared=prepared,
            ):
                return
        if name in CHANNEL_OPERATIONS and self._document is not document:
            self._show_status_message("The active image changed. Reopen the adjustment.", 5000)
            return
        if len(targets) > 1:
            self._apply_operation_to(targets, name, values)
        elif layer_targets is not None:
            self._apply_operation_over_layers(name, values, layer_targets)
        else:
            self._apply_operation(name, values, prepared=prepared[0] if prepared else None)

    def _choose_operation_values(
        self, operation, document, values, targets, layer_targets, *, reopen: bool,
        prepared: list | None = None,
    ) -> bool:
        """Run `operation`'s dialog and put the accepted values in `values`.

        With `prepared` given, an accept also appends the last preview render
        the dialog showed, when that render can say whether apply may commit
        it (`reusable_for`), so a slow effect need not run a second time.
        """
        # Playback's timer would keep changing the image inside the modal dialog.
        self.stop_playback()
        dialog = None
        view = None
        shown: list = [None]

        def preview(spec) -> None:
            shown[0] = spec
            # Looked up per call: tests replace the method on the instance.
            self._set_operation_preview(spec)

        self._perf_preview_label = operation.name
        try:
            # Closed before `exec_`: the time the user spends in the dialog is never an op.
            with perf_trace.op(f"dialog-{operation.name}"):
                dialog = self.operation_dialog(
                    operation, document, self, preview=preview,
                    layers=layer_targets, tiling=self.canvas.set_ring_override,
                    applies=True, fresh=not reopen, one_image=len(targets) <= 1,
                    **({"keep_opening_seed": True} if reopen else {}),
                )
                self._suffix_selection_title(
                    dialog, targets, operation.name, layers=len(layer_targets or ()),
                )
                if getattr(dialog, "tiling_box", None) is not None:
                    hbar = self.canvas.horizontalScrollBar()
                    vbar = self.canvas.verticalScrollBar()
                    view = (self.canvas.zoom_index, hbar.value(), vbar.value())
                    self.canvas.set_ring_override(dialog.tiled_axes())
            if dialog.exec_() != QDialog.Accepted:
                return False
            values.update(_built_operation_values(operation, dialog.values()))
            render = getattr(shown[0], "render", None)
            if prepared is not None and hasattr(render, "reusable_for") and (
                "prepared" in inspect.signature(operation.apply).parameters
            ):
                prepared.append(render)
            return True
        finally:
            # Remove the preview before apply installs the committed pixels.
            self._set_operation_preview(None)
            if view is not None:
                self._end_dialog_tiling(*view)
                self.set_dialog_tile_copies(dialog.tiling_box.isChecked())
            if operation.opens_new_image and dialog is not None:
                # The dialog holds the derived document even after its tab closes.
                dialog.deleteLater()

    def _end_dialog_tiling(self, zoom_index: int, h: int, v: int) -> None:
        """Drop an effect dialog's tile copies and put back the zoom and
        scroll it opened on. Unconditional: where the copies never moved the
        view, both restores are no-ops."""
        self.canvas.set_ring_override(None)
        self.canvas.set_zoom_index(zoom_index)
        # The scene rect is the opening one again, so the values fit it exactly.
        self.canvas.horizontalScrollBar().setValue(h)
        self.canvas.verticalScrollBar().setValue(v)

    def _run_derived_operation(self, operation, *, repeating: bool, reopen: bool) -> None:
        """Run a menu effect on a disposable copy, never on the source's layers."""
        from daubed.core.derived import flattened_truecolour_copy

        source = self._docset.active
        if reason := self._derived_edit_refusal():
            self._show_status_message(reason, 5000)
            return
        title = _plain_title(operation.title, operation.name).removesuffix("\u2026").rstrip()
        if is_animation(source.document) and len(frame_sequence(source.document)) >= 2:
            self._show_status_message(f"{title} works on a still image, not an animation.", 5000)
            return
        has_dialog = bool(operation.dialog or operation.options_schema())
        if reopen and not has_dialog:
            self._show_status_message("This operation has no options dialog to reopen.", 5000)
            return
        self._flush_pending_rerun()
        self.canvas.commit_tool()
        self.stop_playback()
        self._remember_document_view(source)
        selected = [entry.uid for entry in self._docset.selection()]
        copy = flattened_truecolour_copy(source.document, layer_name=title.capitalize())
        values = _built_operation_values(operation, operation.options) if repeating else {}
        applied = False
        try:
            self._adopt_document(copy, None, append=True)
            availability = (
                operation.can_run(copy, values)
                if repeating and not reopen
                else operation.can_open(copy)
            )
            if not availability.enabled:
                self._show_status_message(availability.reason, 5000)
                return
            if reopen or (not repeating and has_dialog):
                if not self._choose_operation_values(
                    operation, copy, values, [], None, reopen=reopen
                ):
                    return
            if self._document is not copy:
                self._show_status_message("The active image changed. Reopen the effect.", 5000)
                return
            applied = self._apply_operation(operation.name, values)
        finally:
            if not applied:
                uids = {entry.uid for entry in self._docset if entry.document is copy}
                if uids:
                    self._close_entries_unasked(uids)
                if any(entry is source for entry in self._docset):
                    self.activate_document(self._docset.index_of(source))
                    self._docset.select_range(selected, add=False)
                    self._refresh_image_selection()
        if applied and operation.name == "normal_map":
            prefix = "Active image only. " if len(selected) > 1 else ""
            self._show_status_message(
                f"{prefix}New {copy.size.w}x{copy.size.h} normal map. Save it in "
                "materials/normalmaps/; GZDoom also needs a specular map to use it.", 8000,
            )

    def _operation_layer_members(self) -> list[int]:
        """The Layers panel's selected layers when the panel is showing this
        window's document, else none: a test or a stand-in can set the
        document without handing it to the panel."""
        document = self._document
        if document is None or self.layers_panel.document is not document:
            return []
        return self.layers_panel.selected_indices()

    def operation_dialog(
        self, operation, document, parent, *, preview, layers=None, keep_opening_seed=False,
        tiling=None, applies=False, fresh=False, aims=True, one_image=True,
    ):
        """`operation`'s parameter dialog over `document`, unexecuted.

        One path for both kinds of dialog, since the generated one meets the
        same contract: two would be two `finally` blocks, and the one that got
        forgotten would leave a preview on the canvas after a reject. The
        Recolour Wizard opens its steps through here too, over a stand-in.

        `layers`, the selected layers a run will cover, is passed on only when
        given, so a dialog factory that predates the keyword still opens for
        every single-layer run. Levels gets the gamma numbering preference;
        Edge Detection, Dither and Threshold get snapshots of their drawing swatches.
        White Balance, Shift to Target, Hue / Saturation and Levels can sample only when
        editing the live document. `aims=False` leaves out Hue / Saturation's Aim row
        (Effect Brush Settings, where the brush paints locally but an Aim would
        measure the layer).

        `applies` says OK will apply to the image (a menu run, not a macro or
        wizard step being edited), and `fresh` that this is the menu's first
        open rather than a reopen: Apply Colormap leaves the dock's Light off
        after an applying OK, and starts on the dock's Light controls only
        when fresh. Apply Translation holds Light and Cycle off only while open:
        its pixels carry a translation afterwards, not the light. Both get the
        dock itself, so a close after the user hid it leaves it hidden.

        A generated dialog greys OK on `values_refusal` only when `applies` and
        `one_image`: a run over several images names one that refuses and
        still runs the rest, so the active image alone must not block it.
        """
        factory, extra = self._operation_dialog_arguments(
            operation, document, layers=layers, keep_opening_seed=keep_opening_seed,
            tiling=tiling, applies=applies, fresh=fresh, aims=aims, one_image=one_image,
        )
        return factory(operation, document, parent, preview=preview, **extra)

    def _operation_dialog_arguments(
        self, operation, document, *, layers=None, keep_opening_seed=False, tiling=None,
        applies=False, fresh=False, aims=True, one_image=True,
    ) -> tuple:
        """`(factory, extra)`: the class `operation_dialog` builds and the
        keywords it adds for that dialog, so the Effect Brush's settings
        window, built from another class, is handed the same ones."""
        extra: dict = {}
        if layers is not None:
            extra["layers"] = layers
        if operation.dialog:
            from daubed.ui.custom_dialogs import dialog_for

            factory = dialog_for(operation.dialog)
            if operation.dialog == "levels":
                extra["gamma_numbering"] = self.levels_gamma_numbering
                if document is not None and document is self._document:
                    extra["pick"] = self._pick_document_colour
            elif operation.dialog == "edge_detection" and document is not None:
                extra["primary"] = (
                    tuple(self.colours_panel.primary_color) if document.palette is None
                    else self.palette_panel.selected_index
                )
            elif operation.dialog == "dither":
                extra["primary"] = tuple(self.colours_panel.primary_color)
                extra["secondary"] = tuple(self.colours_panel.secondary_color)
            elif operation.dialog == "threshold" and document is not None:
                palette = document.palette
                if palette is None:
                    extra["primary"] = tuple(self.colours_panel.primary_color)
                    extra["secondary"] = tuple(self.colours_panel.secondary_color)
                else:
                    primary = self.palette_panel.selected_index
                    secondary = self.palette_panel.secondary_index
                    if all(index is not None and 0 <= index < len(palette)
                           for index in (primary, secondary)):
                        extra.update(primary=primary, secondary=secondary)
            elif operation.dialog in ("white_balance", "shift_to_target", "hue_saturation"):
                if document is not None and document is self._document:
                    extra["pick"] = self._pick_document_colour
                if operation.dialog == "hue_saturation" and not aims:
                    extra["aim"] = False
            elif operation.dialog == "match_colours":
                # The live document's, even over a wizard or macro editor stand-in.
                extra["sources"] = self._image_sources(self._document)
            elif operation.dialog == "apply_colormap":
                dock = self.palette_preview_dock
                extra.update(
                    recent=list(self._colormap_recent), remember=self._remember_colormap,
                    light=dock.light_action, bakes=applies, dock=dock,
                )
                if applies and fresh:
                    extra["colormap_seed"] = dock.light_state()
            elif operation.dialog == "apply_translation":
                dock = self.palette_preview_dock
                extra.update(light=dock.light_action, cycle=dock.cycle_action, dock=dock)
        else:
            from daubed.ui.operation_dialog import OperationDialog

            factory = OperationDialog
            # Generated gradient fields take the sampler through this keyword.
            extra["pick"] = self._pick_document_colour
            if keep_opening_seed:
                extra["keep_opening_seed"] = True
            # Custom factories take no `tiling=`; nor do callers that never pass it.
            if tiling is not None:
                extra["tiling"] = tiling
                extra["tiled"] = self.dialog_tile_copies
            # Only a menu run on one image asks `values_refusal`: a macro step may suit another.
            if applies and one_image:
                extra["applies"] = True
        return factory, extra

    def _image_sources(self, document) -> list:
        """`SourceChoice` rows for a command reading another image: every
        other open image by its strip name, then every other layer of
        `document`, numbered from the top as Alpha from Layer numbers them."""
        from daubed.core.image_source import SourceChoice, snapshot_document, snapshot_layer

        rows = []
        for entry in self._docset:
            other = entry.document
            if other is document:
                continue
            rows.append(
                SourceChoice(
                    self._docset.display_name(entry),
                    functools.partial(snapshot_document, other),
                    other,
                )
            )
        if document is not None:
            size = len(document.layers)
            active = document.active_layer
            for position, layer in enumerate(reversed(document.layers), start=1):
                if layer is active:
                    continue
                rows.append(SourceChoice(
                    f"Layer {position} of {size}: {layer.name}",
                    functools.partial(snapshot_layer, document, layer), layer,
                ))
        return rows

    def open_recolour_wizard(self) -> bool:
        """Show the Recolour Wizard and commit its recipe as one undo entry
        per image. True if any image changed. Ignored while an operation runs,
        as `run_operation` is."""
        if self._operation_running:
            return False
        self.canvas.end_empty_placement()
        self._operation_running = True
        try:
            return self._open_recolour_wizard()
        finally:
            self._operation_running = False

    def recolour_wizard_refusal(self, document) -> str:
        """Why the wizard cannot open on `document`, or "": refused only when
        every operation it gathers refuses, with the first one's reason."""
        from daubed.ops.recolour_chain import eligible_names

        if document is None:
            return RECOLOUR_WIZARD_NEEDS_IMAGE
        if document is self._document and (reason := self._pending_canvas_edit_refusal()):
            return reason
        first = ""
        for name in eligible_names():
            availability = self._operation(name).can_open(document)
            if availability.enabled:
                return ""
            first = first or availability.reason
        return first or RECOLOUR_WIZARD_NOTHING_TO_GATHER

    def _recipe_targets(self, title):
        targets = self._docset.selection()
        if len(targets) > 1:
            answer = self._ask_selection_run(title, len(targets))
            if answer is None:
                return []
            if answer == "all":
                return targets
        return [self._docset.active]

    def _recipe_row_refusal(self) -> str:
        if self._document is None:
            return RECIPE_NEEDS_IMAGE
        return self._pending_canvas_edit_refusal()

    def _update_recipe_actions(self) -> None:
        if not self._recipe_row_actions:
            return
        refusal = self._recipe_row_refusal()
        count = len(self._docset.selection())
        target = f"the {count} selected images" if count > 1 else "the current image"
        for action in self._recipe_row_actions.values():
            action.setEnabled(not refusal)
            action.setStatusTip(refusal or f"Apply this recolour recipe to {target}.")

    def _run_recipe_row(self, name: str) -> bool:
        recipe = self._recipes.get(name)
        if recipe is None or self._operation_running:
            return False
        if reason := self._recipe_row_refusal():
            self._show_status_message(reason, 5000)
            return False
        self.canvas.end_empty_placement()
        self._operation_running = True
        try:
            # A shortcut need not open the menu, and a selection question runs a nested event loop.
            asking = len(self._docset.selection()) > 1
            if asking and not self._recipe_still_current(recipe):
                return False
            targets = self._recipe_targets(recipe.title)
            if not targets:
                return False
            if reason := self._recipe_row_refusal():
                self._show_status_message(reason, 5000)
                return False
            if not self._recipe_still_current(recipe):
                return False
            self.stop_playback()
            return self._apply_recolour_recipe(
                recipe, targets, f'Recolour Recipe "{recipe.title}"',
                source=recipe.name, from_row=True,
            )
        finally:
            self._operation_running = False

    def _recipe_still_current(self, recipe) -> bool:
        # Reload may retire the triggering action; keep only its recipe across the refresh.
        self.reload_recipes()
        current = self._recipes.get(recipe.name)
        if current == recipe:
            return True
        reason = "changed on disk" if current is not None else "is no longer available"
        self._show_status_message(f"{recipe.name}.json {reason}. No recipe was applied.", 5000)
        return False

    def _open_recolour_wizard(self) -> bool:
        from daubed.ops.recolour_chain import TITLE
        from daubed.ui.recolour_wizard_dialog import RecolourWizardDialog

        document = self._document
        if document is None:
            return False
        reason = self.recolour_wizard_refusal(document)
        if reason:
            self._show_status_message(reason, 5000)
            return False
        targets = self._recipe_targets(TITLE)
        if not targets:
            return False
        # For `_run_operation`'s reason: playback would preview a frame not on screen.
        if reason := self._pending_canvas_edit_refusal():
            self._show_status_message(reason, 5000)
            return False
        self.stop_playback()
        dialog = RecolourWizardDialog(self, document, self._recolour_wizard_draft)
        self._suffix_selection_title(dialog, targets, TITLE)
        try:
            if dialog.exec_() != QDialog.Accepted:
                return False
            if reason := self._pending_canvas_edit_refusal():
                self._show_status_message(reason, 5000)
                return False
            self._recolour_wizard_draft = dialog.draft()
            recipe = dialog.recipe()
            # Its title too: Save Current As does not retitle the wizard's recipe.
            saved = dialog.saved_recipe() if self._macro_recorder.is_recording else None
        finally:
            self._set_operation_preview(None)
            self.canvas.set_selection_preview(None)
            dialog.deleteLater()
        if saved is not None:
            return self._apply_recolour_recipe(saved, targets, TITLE, source=saved.name)
        return self._apply_recolour_recipe(recipe, targets, TITLE)

    def _apply_recolour_recipe(
        self, recipe, targets, heading, *, source=None, from_row=False
    ) -> bool:
        """Run `recipe` on `targets`. Recorded as one recipe step copied
        from the saved recipe `source` (None if unsaved), except that the
        wizard's plain chain records its steps, so the macro stays editable."""
        from daubed.ops.macro import NO_ADJUSTMENTS
        from daubed.ops.recolour_chain import TITLE, plain_chain, run_recipe, step_refusal

        steps = plain_chain(recipe)
        if steps is not None:
            if not steps:
                self._show_status_message(NO_ADJUSTMENTS, 5000)
                return False
            # A hand-edited recipe has not passed the dialog preview's eligibility check.
            for index, step in enumerate(steps, 1):
                if reason := step_refusal(step):
                    self._show_status_message(f"Step {index}: {reason}", 5000)
                    return False
        results = self._run_over_entries(
            targets,
            TITLE,
            lambda: run_recipe(self._document, recipe, fold=True, description=TITLE),
        )
        if any(outcome.completed for _entry, outcome in results):
            if steps is not None and not from_row:
                for step in steps:
                    self._macro_recorder.note(step.operation, step.values)
            else:
                self._macro_recorder.note_recipe(recipe, source)
        self._summarise_replay(recipe, results, None, 0, heading)
        if len(results) > 1:
            for line, (_, outcome) in zip(self.last_macro_summary, results):
                if not outcome.completed:
                    session_log.warning(line)
        return any(outcome.completed and outcome.applied for _entry, outcome in results)

    def _store_operation_values(self, name: str, values: dict, *, document=None) -> bool:
        """Store `values` on the window's operation and ask the active image's
        `can_run`. False, with the stored values put back and the reason in
        the status bar, when it refuses. `document` is asked in the active
        image's place when given (Effect Brush Settings' stand-in)."""
        reason = self._store_operation_values_reason(name, values, document=document)
        if reason is not None:
            self._show_status_message(reason, 5000)
            return False
        return True

    def _store_operation_values_reason(
        self, name: str, values: dict, *, document=None,
    ) -> str | None:
        """`_store_operation_values` answering the refusal (possibly "")
        instead of showing it, or None once stored: the Effect Brush's
        settings window shows it in the window, where a status message would
        go unseen."""
        if name in CHANNEL_OPERATIONS and (reason := self._pending_canvas_edit_refusal()):
            return reason
        operation = self._operation(name)
        stored = operation.options
        for option_name, value in values.items():
            operation.set_option(option_name, value)
        # After the values are stored: a dialog's edit can move a frame op's
        # write set onto a locked frame, and the user deserves the reason.
        asked = self._document if document is None else document
        availability = operation.can_run(asked, operation.options)
        if not availability.enabled:
            # Put back what passed, or the menu item stays enabled over
            # values that refuse and its next click does nothing.
            for option_name, value in _built_operation_values(operation, stored).items():
                operation.set_option(option_name, value)
            return availability.reason
        return None

    def _apply_operation_to(self, entries, name: str, values: dict) -> list | None:
        """Run operation `name` with `values` once on each of `entries`, the
        strip's multi-selection, as a one-step replay. `(entry, outcome)` per
        image run on, or None when the active image refused before any ran.

        Unfolded, so each image's history holds exactly what a single run
        would have left: the operation's own item, label and provenance.
        Every other image's `can_run` is re-asked by the replay, so one that
        refuses is named in the summary and the rest still run. Recorded once.
        """
        if self._document is None or not self._store_operation_values(name, values):
            return None
        from daubed.ops.macro import Macro, MacroError, MacroStep

        operation = self._operation(name)
        title = _plain_title(operation.title, name)
        chosen = operation.options
        if operation.selects_at(chosen):
            # A floating piece lands first, as `_apply_operation` lands it.
            self.canvas.commit_tool()
        try:
            macro = Macro(
                name="selection", title=title, steps=(MacroStep(name, chosen),)
            )
        except MacroError as error:
            self._show_status_message(f"{title} cannot run on several images: {error}", 8000)
            return None
        results = self._replay_over(
            macro, entries, title, fold=False, progress_title=operation.title
        )
        if any(outcome.completed for _entry, outcome in results):
            self._macro_recorder.note(name, chosen)
        if any(outcome.completed and outcome.applied > 0 for _entry, outcome in results):
            self._remember_effect(name, chosen)
        return self._summarise_replay(macro, results, None, 0, title)

    def _apply_operation(self, name: str, values: dict, *, prepared=None) -> bool:
        """Store `values` on the operation, apply it to the active document,
        and record it if a macro is recording. True if the document changed.

        The half of `run_operation` after the dialog, so a test can drive it
        without one. A macro replay does not come through here: it refreshes
        the window once per run rather than once per step, and rolls back.

        Recorded after `apply` returns, whatever it returned, and with the
        stored values rather than `values`, so the step is what was applied
        after clamping. A cancel, a refusal or an exception records nothing.

        **An operation that sets the selection at these values runs as a
        region command does**: a floating piece lands before the run (after
        any dialog, where `_open_selection_command` lands it before its
        dialog opens); a `RegionEmpty` says why in the
        status bar and records nothing, as `_run_selection_command` does; and
        a change refreshes through `_after_selection_change`. Any other
        `OperationRefused` is reported and records nothing the same way.

        `prepared` is the dialog's last preview render (`_choose_operation_values`),
        handed to `apply`, which commits it only if it still matches the
        document and these values. Passed for a single image's run only.
        """
        with perf_trace.op(f"apply-{name}"):
            return self._apply_operation_now(name, values, prepared=prepared)

    def _apply_operation_now(self, name: str, values: dict, *, prepared) -> bool:
        document = self._document
        if document is None or not self._store_operation_values(name, values):
            return False
        operation = self._operation(name)
        from daubed.ops.base import OperationRefused
        from daubed.ops.macro_commands import RegionEmpty
        from daubed.ops.provenance import apply_tagged

        chosen = operation.options
        selecting = operation.selects_at(chosen)
        if selecting:
            self.canvas.commit_tool()
        # Asked before the run, which may change what it reports on.
        report = operation.run_report(document, chosen)
        before = document.history.undo_items()
        # Tagged with what was applied, so the step can be transferred later.
        try:
            if operation.long_running:
                with progress.open_progress(self, operation.title) as reporter:
                    try:
                        with perf_trace.inner_phase("run"):
                            changed = apply_tagged(
                                operation, document, chosen, reporter, prepared=prepared
                            )
                    except Cancelled:
                        return False
            else:
                with perf_trace.inner_phase("run"):
                    changed = apply_tagged(operation, document, chosen)
        except RegionEmpty as empty:
            self._show_status_message(f"{empty.reason}.", 8000)
            return False
        except OperationRefused as refused:
            self._show_status_message(refused.reason, 8000)
            return False
        self._macro_recorder.note(name, chosen)
        if changed:
            self._remember_effect(name, chosen)
            with perf_trace.inner_phase("refresh"):
                if selecting:
                    self._after_selection_change()
                else:
                    self._after_history_change(
                        damage=_sole_new_damage(document.history, before)
                    )
            if report:
                self._show_status_message(report, 8000)
        else:
            unchanged_report = operation.no_op_report(document, chosen)
            if unchanged_report:
                self._show_status_message(unchanged_report, 8000)
        return bool(changed)

    def _apply_operation_over_layers(self, name: str, values: dict, indices) -> bool:
        """`_apply_operation` over the selected layers at `indices`: one run
        per layer, folded into one undo step and recorded once. True if any
        layer changed.

        The chosen values are judged again, since one can turn the run into a
        palette edit (then the single path runs) or reach a member that
        refuses (then nothing runs, the stored values are put back and the
        reason goes to the status bar). Every multi run reports through a
        progress dialog, whose Cancel takes effect between layers; a cancel
        or an error puts back every layer already changed.
        """
        with perf_trace.op(f"apply-{name}"):
            return self._apply_operation_over_layers_now(name, values, indices)

    def _apply_operation_over_layers_now(self, name: str, values: dict, indices) -> bool:
        document = self._document
        if document is None:
            return False
        from daubed.ops.base import OperationRefused
        from daubed.ops.over_layers import apply_over_layers, layers_refusal, runs_per_layer

        operation = self._operation(name)
        stored = operation.options
        if not self._store_operation_values(name, values):
            return False
        chosen = operation.options
        if not runs_per_layer(operation, document, chosen):
            return self._apply_operation(name, values)
        reason = layers_refusal(operation, document, indices, chosen)
        if reason:
            for option_name, value in _built_operation_values(operation, stored).items():
                operation.set_option(option_name, value)
            self._show_status_message(reason, 5000)
            return False
        title = _plain_title(operation.title, name)
        report = operation.run_report(document, chosen, layers=tuple(indices))
        try:
            with progress.open_progress(self, operation.title) as reporter:
                with perf_trace.inner_phase("run"):
                    outcome = apply_over_layers(
                        operation,
                        document,
                        indices,
                        chosen,
                        progress=reporter,
                        describe=lambda changed: f"{title} ({_plural(changed, 'layer')})",
                    )
        except Cancelled:
            # A member written and rolled back has been touched and undone,
            # and may have cleared the redo list: both must reach the window.
            self._after_history_change()
            return False
        except OperationRefused as refused:
            # Rolled back like a cancel; reported rather than reaching the excepthook.
            self._after_history_change()
            self._show_status_message(refused.reason, 8000)
            return False
        except Exception:
            self._after_history_change()
            raise
        self._macro_recorder.note(name, chosen)
        if outcome.changed:
            self._remember_effect(name, chosen)
            with perf_trace.inner_phase("refresh"):
                self._after_history_change()
            applied = f"{title} applied to {_plural(outcome.changed, 'layer')}."
            if report:
                self._show_status_message(f"{applied} {report}", 8000)
            else:
                self._show_status_message(applied, 5000)
        else:
            self._show_status_message(
                f"{title} changed nothing on the {len(indices)} selected layers.", 5000
            )
        return outcome.changed > 0

    def _remember_effect(self, name: str, values: dict) -> None:
        from daubed.ops import OPERATIONS

        if name in OPERATIONS:
            self._last_effect = name, deepcopy(values)

    @property
    def macro_recorder(self) -> MacroRecorder:
        return self._macro_recorder

    def start_macro_recording(self) -> None:
        """Begin recording operations into a new macro. Anything an earlier,
        unfinished recording held is dropped."""
        self._macro_recorder.start()
        session_log.log("Macro recording started")
        self._update_macro_actions()
        # Deselect stays live while recording, so it re-greys on both edges.
        self._update_selection_actions()
        self._show_status_message("Recording a macro", 5000)

    def stop_macro_recording(self) -> Path | None:
        """Stop recording, ask for a title and save the macro. The saved
        file's path, or None when nothing was recorded or the prompt was
        cancelled, either of which discards the recording."""
        try:
            return self._stop_macro_recording()
        finally:
            # A save adds a row; every exit ends the recording and so unticks.
            self.reload_macros()
            self._update_selection_actions()

    def save_steps_as_macro(self, steps, parent=None) -> Path | None:
        """Ask for a title and save `steps` as a macro, as stopping a
        recording does (a new one, or one the user chose to replace). The
        saved file's path, or None."""
        if not steps:
            return None
        try:
            return self._save_new_macro(steps, parent)
        finally:
            self.reload_macros()

    def _stop_macro_recording(self) -> Path | None:
        if not self._macro_recorder.is_recording:
            return None
        steps = self._macro_recorder.stop()
        session_log.log(f"Macro recording stopped: {len(steps)} step(s)")
        if not steps:
            # A macro with no steps is refused by the model, so never ask.
            self._show_status_message("Nothing was recorded, so no macro was saved", 5000)
            return None
        return self._save_new_macro(steps)

    def _save_new_macro(self, steps, parent=None) -> Path | None:
        """Ask for a title and save `steps` as a macro: every save route
        (a recording, Transfer Steps, the Recolour Wizard) comes through
        here, so this is the one place a title is defaulted and checked.

        The prompt starts on the first free "Macro N", which a blank OK also
        takes. A title another macro already has (trimmed, any case) asks
        whether to replace that macro, keeping its file stem and so its
        keys, or to type another name. The saved file's path, or None on a
        cancel or a failed write, with the outcome in the status bar. The
        caller rereads the macros directory."""
        from daubed import macro_store
        from daubed.ops.macro import Macro

        parent = parent if parent is not None else self
        root = macro_store.macro_root()
        existing, _failures = macro_store.load_all(root)
        default = macro_store.default_title(macro.title for macro in existing)
        text = None
        while True:
            title = prompts.ask_macro_title(parent, len(steps), default=default, text=text)
            if title is None:
                self._show_status_message("Macro discarded", 5000)
                return None
            clash = macro_store.find_by_title(title, existing)
            if clash is None:
                name, verb = macro_store.new_name(title, root), "Saved"
                break
            choice = prompts.ask_macro_replace(parent, clash.title)
            if choice == "replace":
                name, verb = clash.name, "Replaced"
                break
            if choice != "rename":
                self._show_status_message("Macro discarded", 5000)
                return None
            text = title
        try:
            path = macro_store.save(Macro(name=name, title=title, steps=steps), root)
        except OSError as error:
            self._show_status_message(f'Could not save macro "{title}": {error}', 8000)
            return None
        count = "1 step" if len(steps) == 1 else f"{len(steps)} steps"
        self._show_status_message(f'{verb} macro "{title}" ({count})', 4000)
        return path

    def _on_preview_rendering(self, rendering: bool) -> None:
        """Say so while a preview builds in the background, and when it lands
        put back the message it covered, unless another has replaced it.

        The covered message keeps its own deadline: restored with whatever
        time it had left, permanently if it had no timeout, and not at all if
        it expired while covered. Only a message this window composed is
        remembered: a hover tip never is, since the pointer has moved on by
        the time the preview lands.
        """
        if rendering:
            record = self._status_message_record
            covered = (
                record
                if record is not None
                and record[0] == self._status_message_full
                and record[0] != PREVIEW_RENDERING_MESSAGE
                else None
            )
            self._show_status_message(PREVIEW_RENDERING_MESSAGE)
            self._status_message_under_preview = covered
            return
        covered = self._status_message_under_preview
        self._status_message_under_preview = None
        if self._status_message_full != PREVIEW_RENDERING_MESSAGE:
            return
        if covered is None:
            self.statusBar().clearMessage()
            return
        text, deadline = covered
        if deadline is None:
            self._show_status_message(text)
            return
        remaining = _remaining_ms(deadline)
        if remaining > 0:
            self._show_status_message(text, remaining)
        else:
            self.statusBar().clearMessage()

    def _set_operation_preview(self, preview) -> None:
        """Show `preview` over the canvas, or clear it with None.

        The reusable half of the custom-dialog seam: a dialog is handed this
        callable and never learns what a canvas is, so two operations
        previewing different things push the identical object.

        While recording, a clear ends the perf trace's preview session, its
        line named by `_perf_preview_label` (the operation, set by
        `_choose_operation_values`) or else by the window showing the
        preview. The clear itself is timed as `join on close`: the wait for
        the build thread, before an apply may write the layer it reads.
        """
        if preview is not None:
            if self._perf_preview_label is None and perf_trace.is_enabled():
                self._perf_preview_label = _preview_window_label(self)
            self.canvas.set_preview(preview)
            return
        label, self._perf_preview_label = self._perf_preview_label, None
        if not perf_trace.is_enabled():
            self.canvas.set_preview(None)
            return
        start = perf_trace.now()
        self.canvas.set_preview(None)
        join_ms = (perf_trace.now() - start) * 1000
        perf_trace.preview_session_end(label or "preview", join_ms)

    def _pick_document_colour(self, global_point) -> tuple | None:
        """The active layer's colour under `global_point`, for dialog pickers,
        or None where there is none to take.

        **None unless the widget under the point is the canvas's viewport**,
        so a press on the parameter dialog lying over the canvas (its Cancel
        included) never samples the image hidden beneath it. **Samples the
        active layer through `_colour_at`, as the Picker does, never the
        screen**, which is showing the dialog's preview rather than the image
        the operation will read. Indexed answers the palette entry, so the
        transparent index comes back with alpha 0.
        """
        document = self._document
        viewport = self.canvas.viewport()
        if document is None or QApplication.widgetAt(global_point) is not viewport:
            return None
        x, y, _inside = self.canvas.image_position(viewport.mapFromGlobal(global_point))
        if not document.rect.contains(Point(x, y)):
            # The ring of tile copies shows real pixels, so it picks as the Picker does.
            wrapped = self._ring_pixel_at(x, y)
            if wrapped is None:
                return None
            x, y = wrapped
        return self._colour_at(x, y)

    # ------------------------------------------------------------------
    # Toolbar
    # ------------------------------------------------------------------

    def _build_toolbar(self) -> None:
        """One row, sharing its actions with the menus.

        **The same QAction objects**, not copies. A button, a menu item and a
        keyboard shortcut that each owned their own action would have three
        enabled states and three checked states to keep in step, and they would
        eventually disagree, most visibly with a checkable toggle like the
        pixel grid, where the button and the menu tick would say different
        things about the same canvas.

        There is deliberately no second row. The only canvas toggle with real
        backing state is the pixel grid, and it fits here; a second row holding
        one button costs about 1.8 font-heights of chrome to say nothing. The
        tool-options strip that eventually goes there arrives with tool options
        to put in it, and must re-run the density measurement when it does.
        """
        toolbar = QToolBar("Main", self)
        toolbar.setObjectName(TOOLBAR_OBJECT_NAME)
        toolbar.setMovable(True)

        from daubed.ui.theme import TOOLBAR_ICON_SIZE

        toolbar.setIconSize(
            toolbar.iconSize().scaled(
                TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE, Qt.KeepAspectRatio
            )
        )

        self._toolbar_icon_names = {}
        for group in (
            ("file-new", "file-open", "file-close"),
            ("view-zoom-in", "view-zoom-out", "view-zoom-actual", "view-zoom-fit"),
            ("view-grid",),
        ):
            for key in group:
                action = self._actions[key]
                self._toolbar_icon_names[action] = ACTION_ICONS[key]
                toolbar.addAction(action)
                action.changed.connect(self._refresh_toolbar_button)
            toolbar.addSeparator()

        self.addToolBar(toolbar)
        self.toolbar = toolbar
        self._toolbar_button_actions = {toolbar.widgetForAction(action): action
                                        for action in self._toolbar_icon_names}
        for action in self._toolbar_icon_names:
            self._set_toolbar_button_icon(action)
        self._apply_toolbar_label_mode()

        # **A second row, and a fourth chrome band.** It is a separate toolbar
        # rather than more widgets on the first because the two hold different
        # kinds of thing: the first holds commands, which are the same whatever
        # is selected, and this holds the active tool's own settings. The
        # break is what puts it on its own row instead of at the end of the
        # first. Measured at 32px, 1.78 font heights, against a reference band
        # of 1.90 - see `tools/chrome_density.py`, which finds it by name.
        from daubed.ui.toolbars import ToolOptionsStrip

        self.options_strip = ToolOptionsStrip(
            self, wrap=self.wrap_tool_options, action_for=self._actions.get,
            bind_key_tip=self._key_tips.bind,
        )
        self.addToolBarBreak()
        self.addToolBar(self.options_strip)

        # **A third row, and a fifth chrome band.** Renders the open-document
        # set, each thumbnail's dirty marker, and routes clicks through the
        # one funnel each belongs to. Registered in `tools/chrome_density.py`'s
        # `_band_widgets` only, not in `MEASURED_BANDS`; that file states why
        # inline.
        from daubed.ui.document_strip import DocumentStrip

        thumbnail_box = (
            self._settings.document_thumbnail_size
            if self._settings is not None
            else DEFAULT_THUMBNAIL_BOX
        )
        self.document_strip = DocumentStrip(self, box=thumbnail_box)
        self.document_strip.documentActivated.connect(self.activate_document)
        self.document_strip.documentClicked.connect(self._on_strip_document_clicked)
        self.document_strip.documentSelectRequested.connect(self._on_strip_select_requested)
        self.document_strip.documentCloseRequested.connect(self.close_document)
        self.document_strip.groupToggleRequested.connect(
            self.toggle_group_collapsed
        )
        self.document_strip.groupCloseRequested.connect(self.close_group)
        self.document_strip.reorderRequested.connect(self.reorder_documents)
        self.document_strip.documentMenuRequested.connect(self._show_document_menu)
        self.document_strip.groupMenuRequested.connect(self._show_group_menu)
        self.addToolBarBreak()
        self.addToolBar(self.document_strip)
        self._refresh_strip()

    def _stored_label_mode(self) -> str:
        return self._settings.toolbar_label_mode if self._settings else "auto"

    def _apply_toolbar_label_mode(self, mode: str | None = None) -> None:
        """Resolve the label mode and apply it.

        "auto" is resolved here rather than in the settings module, because
        this is the layer that knows whether an icon set is installed. With no
        icons a text-only toolbar is a deliberate-looking editor; icon-beside-
        text against null icons is a row of buttons with a gap where art should
        be.
        """
        from daubed.ui import icons

        if mode is None:
            mode = self._stored_label_mode()
        resolved = mode
        if resolved == "auto":
            resolved = (
                "text-beside-icon" if icons.provider().has_icons() else "text-only"
            )
        self.toolbar.setToolButtonStyle(_BUTTON_STYLES[resolved])

    def _resplit_left_column(self) -> None:
        """Split Tools and Colours by their size hints, scaled to the column.

        Qt's first split hands Colours its minimum as read before show, which
        is stale (taller than once shown), so Tools opens a row short and
        scrolls at the larger icon sizes. Then Tools grows, if Colours can
        spare it, to fit its buttons at the largest icon size, so choosing that
        size later leaves nothing to scroll either. Only for a default layout:
        a restored one is the user's split.
        """
        tools, colours = self.tools_panel, self.colour_dock
        for dock in (tools, colours):
            if not dock.isVisible() or dock.isFloating():
                return
        area = self.dockWidgetArea(tools)
        if area == Qt.NoDockWidgetArea or self.dockWidgetArea(colours) != area:
            return
        if colours in self.tabifiedDockWidgets(tools):
            return
        # Still queued here: unflushed, the column overflows by Colours' stale
        # minimum until a later pass, and the height keeper records that column.
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        self.resizeDocks(
            [tools, colours],
            [tools.sizeHint().height(), colours.sizeHint().height()],
            Qt.Vertical,
        )
        # `resizeDocks` only invalidates; settle now, as the height keeper does.
        self.layout().activate()
        from daubed.ui.settings import TOOL_ICON_SIZES

        # Room for the largest icons too, so a later size change does not
        # scroll; taken from Colours, never below its minimum.
        column = tools.height() + colours.height()
        fit = tools.height_to_fit(max(TOOL_ICON_SIZES))
        target = min(fit, column - colours.minimumSizeHint().height())
        if target > tools.height():
            self.resizeDocks([tools, colours], [target, column - target], Qt.Vertical)
            self.layout().activate()

    def reset_panel_layout(self) -> None:
        """Docks, toolbar and strips back to the layout taken at construction,
        with the left column re-split.

        Window size and position are left alone: only the arrangement inside
        is reset. The Palette Preview dock comes back hidden, and hiding it
        switches its modes off, the same as closing it by hand would; the
        Colour Wheel dock comes back hidden behind Layers too. Saved at
        once, so a crash before quitting cannot bring the old layout back.
        """
        self.restoreState(self._default_layout, STATE_VERSION)
        # The blob holds the first split, taken at Colours' stale pre-show minimum.
        self._resplit_left_column()
        if self._settings is None:
            return
        # Settled now, or the keepers' records still hold the split before the reset.
        for keeper in self._height_keepers().values():
            keeper.settle_now()
        if not self._settings.save_window(self, self._dock_height_records()):
            self._show_status_message(
                "Could not save the window layout: "
                f"{self._settings.file_name} is not writable.",
                5000,
            )

    def _height_keepers(self) -> dict:
        """The dock height keepers, by the object name of the dock each keeps."""
        return {
            self.tools_panel.objectName(): self._tools_height_keeper,
            self.layers_panel.objectName(): self._layers_height_keeper,
        }

    def _dock_height_records(self) -> dict:
        """Each keeper's record for `save_window`, leaving out a keeper with no
        shared column to describe."""
        records = {}
        for name, keeper in self._height_keepers().items():
            record = keeper.record()
            if record is not None:
                records[name] = record
        return records

    def set_toolbar_label_mode(self, mode: str) -> None:
        self._apply_toolbar_label_mode(mode)
        if self._settings is not None:
            self._settings.toolbar_label_mode = mode
        # Ticks the View menu too, for `set_default_palette_sort_mode`'s
        # reason: a settings import calls this directly, not via the menu.
        action = getattr(self, "_label_mode_actions", {}).get(mode)
        if action is not None:
            action.setChecked(True)

    def _apply_window_theme(self, name: str) -> None:
        """Switch this window's palette, raising on an unknown name.

        Calls `apply_palette`, never `apply_theme`: this is a live switch
        on an already-running application, and routing it through the
        startup bundler would re-run the font delta and reinstall the style
        sheet on every call, theming windows deliberately left unthemed
        (`apply_theme`'s docstring has the full reasoning). Validated here,
        against `themes.is_known` rather than `settings.WINDOW_THEMES`, so a
        typo raises before anything is applied or persisted: `apply_palette`
        itself falls back to System on an unknown name rather than raising,
        which is right for a hand-edited config but wrong for a live call
        this window's own code makes.
        """
        from daubed.ui import themes
        from daubed.ui.theme import apply_palette

        if not themes.is_known(name):
            raise ValueError(
                f"{name!r} is not a window theme; expected one of "
                f"{', '.join(theme.name for theme in themes.all_themes())}"
            )
        apply_palette(QApplication.instance(), name)
        # A canvas-only difference fires no `PaletteChange`, the brush's only
        # other route here.
        self.canvas.apply_theme_colours()
        # After the palette, never before: the icons take their ink from it.
        self.reload_icons()

    def _set_toolbar_button_icon(self, action) -> None:
        from daubed.ui import icons

        button = self.toolbar.widgetForAction(action)
        palette = button.palette()
        if palette.currentColorGroup() == QPalette.Disabled:
            palette.setCurrentColorGroup(QPalette.Active)
        face = palette.button() if action.isChecked() else palette.window()
        button.setIcon(icons.provider().surface_icon(self._toolbar_icon_names[action],
                       face.color(), palette.button().color(), ink=palette.buttonText().color()))

    def _refresh_toolbar_button(self) -> None:
        # QAction changes copy the menu icon back onto the button, even a change of text.
        self._set_toolbar_button_icon(self.sender())

    def _refresh_menu_icons(self, menu: QMenu) -> None:
        from daubed.ui import icons

        actions = self._menu_icon_actions[menu]
        faces: dict[bool, tuple[QColor, ...]] = {}
        ink = menu.palette().buttonText().color()
        for action, name in actions.items():
            checkable = action.isCheckable()
            if checkable not in faces:
                faces[checkable] = icons.menu_faces(menu, action)
            icon = icons.provider().menu_icon(name, ink, faces[checkable])
            if action.icon().cacheKey() != icon.cacheKey():
                action.setIcon(icon)

    def _set_fit_button_icon(self) -> None:
        from daubed.ui import icons

        button = self._fit_button
        option = QStyleOptionToolButton()
        button.initStyleOption(option)
        if option.palette.currentColorGroup() == QPalette.Disabled:
            option.palette.setCurrentColorGroup(QPalette.Active)
        option.state |= QStyle.State_Enabled
        option.icon = QIcon()
        option.text = ""
        # The status button is not auto-raised: it paints a gradient and requests Normal even on
        # hover.
        centre = option.rect.center()
        pixel = QImage(1, 1, QImage.Format_RGB32)
        pixel.fill(option.palette.button().color())
        painter = QPainter(pixel)
        painter.translate(-centre.x(), -centre.y())
        button.style().drawComplexControl(QStyle.CC_ToolButton, option, painter, button)
        painter.end()
        face = pixel.pixelColor(0, 0)
        icon = icons.provider().surface_icon(
            "view-zoom-fit", face, ink=option.palette.buttonText().color()
        )
        if icon.cacheKey() != button.icon().cacheKey():
            button.setIcon(icon)

    def reload_icons(self) -> None:
        """Re-issue every icon in the window.

        One path, called from two places, because both reasons an icon has to
        be rebuilt end in the same work: a palette change moves the ink, and
        a tool-dock size change moves the pixel size. The size change needs an
        explicit re-issue no matter how the icons are produced, which is what
        decided against a `QIconEngine` that could have handled the palette
        half on its own.
        """
        self._apply_action_icons()
        # Guarded because the startup theme is applied from the tail of
        # `__init__`, which a future reordering could move in front of the
        # panels; a window with no tool dock yet has no icons there to reload.
        if getattr(self, "tools_panel", None) is not None:
            self.tools_panel.reload_icons()
        if getattr(self, "layers_panel", None) is not None:
            self.layers_panel.reload_icons()

    def _apply_tool_icon_size(self, px: int) -> None:
        """Resize the Tools dock's icons, raising on a size nothing draws.

        Validated here rather than left to the settings setter, so a live
        call from this window's own code raises before anything changes,
        the same arrangement `_apply_window_theme` keeps. A *stored* bad
        value is a different case and the settings property clamps it.
        """
        from daubed.ui.settings import TOOL_ICON_SIZES

        if px not in TOOL_ICON_SIZES:
            raise ValueError(
                f"{px!r} is not a tool icon size; expected one of "
                f"{', '.join(str(step) for step in TOOL_ICON_SIZES)}"
            )
        self.tools_panel.set_icon_size(px)

    def set_tool_icon_size(self, px: int) -> None:
        """Apply the Tools dock's icon size, then persist it."""
        self._apply_tool_icon_size(px)
        if self._settings is not None:
            self._settings.tool_icon_size = px

    def set_window_theme(self, name: str) -> None:
        self._apply_window_theme(name)
        session_log.log_state("theme", f"Theme: {name}")
        if self._settings is not None:
            self._settings.window_theme = name

    def install_user_theme(self, file) -> None:
        """Keep a theme file in the themes folder and switch to it, replacing
        an imported theme of the same name. Raises `OSError` with nothing
        changed if it cannot be written."""
        from dataclasses import replace

        from daubed import theme_store
        from daubed.ui import themes

        kept = theme_store.save(
            replace(file, name=themes.display_name(file.name)),
            theme_store.theme_root(),
            known=themes.read_folder()[0],
        )
        themes.load_user_themes()
        self.set_window_theme(f"{themes.USER_PREFIX}{kept.stem}")
        # Again, now it is not the active one: a load keeps the active entry
        # even if its file has gone.
        themes.load_user_themes()

    def remove_user_theme(self) -> None:
        """Delete the active imported theme's file and switch to the default.
        Raises `OSError` with nothing changed if it cannot be deleted, and
        `ValueError` if the active theme is not an imported one: a built-in's
        name would otherwise pick out a user's file of the same stem."""
        from daubed import theme_store
        from daubed.ui import themes

        name = themes.active_name()
        if not name.startswith(themes.USER_PREFIX):
            raise ValueError(f"{name!r} is not an imported theme")
        stem = name.removeprefix(themes.USER_PREFIX)
        theme_store.delete(theme_store.theme_root() / f"{stem}{theme_store.SUFFIX}")
        self.set_window_theme(themes.DEFAULT.name)
        themes.load_user_themes()

    def export_window_theme(self, path) -> None:
        """Write what is on screen to `path`: the live palette, so this works
        under System too, as a snapshot of the desktop. Raises `OSError`."""
        from daubed import theme_store
        from daubed.ui import themes

        theme = themes.active()
        theme_store.write_export(
            path,
            theme.label,
            themes.colours_of(QApplication.instance().palette()),
            themes.canvas_colours_of(theme.canvas),
        )

    def active_user_theme(self):
        """The imported theme the store names, as a `ThemeFile`, or None for
        a built-in. Found in the themes folder by stem; if its file has gone,
        the live palette stands in, as `export_window_theme` does."""
        from daubed import theme_store
        from daubed.ui import themes

        if self._settings is None:
            return None
        name = self._settings.window_theme
        if not name.startswith(themes.USER_PREFIX):
            return None
        stem = name.removeprefix(themes.USER_PREFIX)
        for file in themes.read_folder()[0]:
            if file.stem == stem:
                return file
        theme = themes.active()
        return theme_store.ThemeFile(
            name=theme.label,
            stem=stem,
            path=theme_store.theme_root() / f"{stem}{theme_store.SUFFIX}",
            colours=themes.colours_of(QApplication.instance().palette()),
            canvas=themes.canvas_colours_of(theme.canvas),
        )

    def export_settings(self, path) -> None:
        """Write the global settings to `path` as a settings file. Raises
        `OSError` if it cannot be written, and `ValueError` with no store."""
        from daubed.ui import settings_transfer as transfer

        if self._settings is None:
            raise ValueError("this window has no settings store")
        document = transfer.export_document(self._settings, self.active_user_theme())
        transfer.write_export(path, document)
        session_log.log(f"Exported settings to {Path(path).name}")

    def plan_settings_import(self, file, sections=None):
        """What importing `file` (a `settings_transfer.SettingsFile`) would
        change here, written nowhere. `ValueError` with no store."""
        from daubed.ui import settings_transfer as transfer
        from daubed.ui import themes

        if self._settings is None:
            raise ValueError("this window has no settings store")
        return transfer.plan_import(
            self._settings,
            file,
            sections,
            active_theme=self.active_user_theme(),
            known_themes=themes.read_folder()[0],
        )

    def import_settings(self, plan) -> Path:
        """Apply a `settings_transfer.ImportPlan`, returning the backup that
        undoes it.

        **Everything that can fail runs before anything changes.** The backup
        is written first, then an embedded theme is installed (after copying
        any theme file it replaces beside the backup); either failing raises
        `OSError` with the settings untouched. Then the entries this session
        cannot apply are merged into the stored blobs, and only then does
        each change go through the same setter the Preferences dialog uses,
        so live state and the store cannot disagree. A setter raising stops
        the import, flushes what was written, and raises
        `SettingsImportPartial` naming the backup.

        Store-only writes come before the setters because the setters
        read, modify and write the same blobs: the other order would have
        the store-only write assign a blob read before the setters ran.
        """
        from daubed import theme_store
        from daubed.ui import settings_transfer as transfer
        from daubed.ui import themes

        if self._settings is None:
            raise ValueError("this window has no settings store")
        backup = transfer.write_backup(
            transfer.export_document(self._settings, self.active_user_theme())
        )
        theme = plan.theme
        if theme is not None:
            existing = theme_store.find(
                themes.read_folder()[0], themes.display_name(theme.name)
            )
            if existing is not None:
                transfer.backup_theme(backup, existing.path)
            self.install_user_theme(theme)
        transfer.write_store_only(self._settings, plan)
        try:
            for change in plan.changes:
                if change.kind != "theme":
                    transfer.apply_change(self, change)
        except Exception as exc:
            self._settings.flush()
            session_log.error(
                f"Settings import from {plan.file.path.name} stopped part-way: {exc}"
            )
            raise transfer.SettingsImportPartial(backup, exc) from exc
        self._settings.flush()
        counts = ", ".join(
            f"{section.title} {len(section.changes)}" for section in plan.sections.values()
        )
        session_log.log(
            f"Imported settings from {plan.file.path.name} ({counts or 'no sections'}); "
            f"backup {backup.name}"
        )
        return backup

    def _stored_palette_sort_mode(self) -> str:
        return (
            self._settings.default_palette_sort_mode
            if self._settings is not None
            else DEFAULT_SORT_MODE
        )

    def set_default_palette_sort_mode(self, mode: str) -> None:
        """Persist the default, then apply it to the image open right now.

        A distinct call from the reapply `_adopt_document` makes on every
        load: choosing a new default here also re-sorts whatever is already
        open, which is not what a genuinely new document's own reapply does
        (that one overwrites a per-image override; this one has none to
        preserve, since it is what sets the default the override departs
        from).
        """
        if self._settings is not None:
            self._settings.default_palette_sort_mode = mode
        self.palette_panel.set_sort_mode(mode)
        # Ticks the menu even when this is called directly rather than
        # through the action's own `triggered`: the same reason
        # `set_colour_readout_mode` does the equivalent. Guarded because this
        # runs once before the menu exists (the startup read in
        # `_build_panels`, which calls the panel directly rather than this).
        action = self._palette_order_actions.get(mode)
        if action is not None:
            action.setChecked(True)

    def _add_view_menu_toggles(self) -> None:
        """Toolbar and dock visibility, appended once those widgets exist.

        `QMainWindow` supplies the toggle actions itself, so a checkbox here
        cannot fall out of step with whether the widget is actually shown,
        including when it is closed by its own title-bar button.
        """
        menu = self._view_menu
        panels_menu = _add_submenu(
            menu, "&Panels", "Show or hide the toolbar, strips and panels."
        )
        self._panels_menu = panels_menu
        toolbar_action = self.toolbar.toggleViewAction()
        toolbar_action.setText("Show &Toolbar")
        toolbar_action.setStatusTip("Show or hide the toolbar.")
        panels_menu.addAction(toolbar_action)

        strip_action = self.options_strip.toggleViewAction()
        strip_action.setText("Show Tool &Options")
        strip_action.setStatusTip("Show or hide the tool options strip.")
        panels_menu.addAction(strip_action)

        # Hand-built like Rulers. A preference rather than a position, so
        # Reset Panel Layout leaves it alone.
        wrap_action = QAction("&Wrap Tool Options", self, checkable=True)
        wrap_action.setStatusTip(
            "Let the tool options strip use more rows instead of hiding options"
            " behind a button."
        )
        wrap_action.setChecked(self.wrap_tool_options)
        wrap_action.toggled.connect(self.set_wrap_tool_options)
        panels_menu.addAction(wrap_action)
        self._wrap_tool_options_action = wrap_action
        self._actions["view-wrap-tool-options"] = wrap_action
        self._apply_keybind_to(wrap_action, "view-wrap-tool-options")

        document_strip_action = self.document_strip.toggleViewAction()
        document_strip_action.setText("Show &Document Strip")
        document_strip_action.setStatusTip("Show or hide the open-documents strip.")
        panels_menu.addAction(document_strip_action)
        panels_menu.addSeparator()

        for panel in self.panels:
            action = panel.toggleViewAction()
            self._retitle_panel_toggle(action, panel)
            # `colour_dock`'s title flips between "Palette" and "Colours" as
            # the open document's kind changes; Qt updates the toggle's own
            # text for us, but not this status tip, so it is re-derived on
            # every title change rather than trusting Qt's side of it.
            panel.windowTitleChanged.connect(
                lambda _title, action=action, panel=panel: self._retitle_panel_toggle(
                    action, panel
                )
            )
            panels_menu.addAction(action)
        self._add_action(
            panels_menu,
            "Open Reference I&mage...",
            "view-open-reference",
            self.open_reference_image,
            "Show an image in the Reference panel to draw from. It never joins the document.",
        )
        panels_menu.addSeparator()
        self._add_action(
            panels_menu,
            "&Reset Panel Layout",
            "view-reset-panels",
            self.reset_panel_layout,
            "Put the toolbar, strips and panels back where a fresh install has them.",
        )

        label_menu = _add_submenu(
            menu, "Toolbar &Labels", "How toolbar buttons are labelled."
        )
        group = QActionGroup(self)
        group.setExclusive(True)
        stored = self._stored_label_mode()
        self._label_mode_actions: dict[str, QAction] = {}
        for mode, text in LABEL_MODE_LABELS:
            action = QAction(text, self, checkable=True)
            action.setStatusTip(f"Label toolbar buttons: {text.replace('&', '')}.")
            action.setChecked(mode == stored)
            action.triggered.connect(
                lambda _checked=False, target=mode: self.set_toolbar_label_mode(target)
            )
            group.addAction(action)
            label_menu.addAction(action)
            self._label_mode_actions[mode] = action
        self._label_mode_menu = label_menu

        # Same shape as the block above, and deliberately with no
        # `command_registry` row or shortcut: the Toolbar Labels precedent
        # ships none either, and an action created with a literal key is one
        # the keybind editor cannot see.
        colour_menu = _add_submenu(
            menu, "&Colour Readout", "How the cursor colour is shown."
        )
        colour_group = QActionGroup(self)
        colour_group.setExclusive(True)
        for mode, text in COLOUR_READOUT_LABELS.items():
            action = QAction(text, self, checkable=True)
            action.setStatusTip(f"Show the cursor colour as {text}.")
            action.setChecked(mode == self._colour_readout_mode)
            action.triggered.connect(
                lambda _checked=False, target=mode: self.set_colour_readout_mode(
                    target
                )
            )
            colour_group.addAction(action)
            colour_menu.addAction(action)
            self._colour_mode_actions[mode] = action
        self._colour_mode_menu = colour_menu

        # Named "Default", not "Palette Order": once a per-image override
        # exists (the strip's own context menu), this tick can honestly
        # disagree with what the grid currently shows. Gated on document
        # kind in `_update_palette_actions`, not built disabled here: a
        # truecolour document can be the *first* one open.
        order_menu = _add_submenu(
            self._palette_display_menu,
            "&Default Palette Order",
            "The order every newly-opened image's palette view starts sorted "
            "by. Display only: the file itself is never touched.",
        )
        order_group = QActionGroup(self)
        order_group.setExclusive(True)
        stored_order = self._stored_palette_sort_mode()
        for number, group in enumerate(PALETTE_ORDER_GROUPS):
            if number:
                order_menu.addSeparator()
            for mode, text in group:
                action = QAction(text, self, checkable=True)
                action.setStatusTip(
                    f"New images open with their palette view sorted by "
                    f"{chain_phrase(mode)} (display only)."
                )
                action.setChecked(mode == stored_order)
                action.triggered.connect(
                    lambda _checked=False,
                    target=mode: self.set_default_palette_sort_mode(target)
                )
                order_group.addAction(action)
                order_menu.addAction(action)
                self._palette_order_actions[mode] = action
        self._palette_order_menu = order_menu

    @staticmethod
    def _retitle_panel_toggle(action: QAction, panel) -> None:
        """Text and status tip both, from `panel`'s current title.

        The text matches Qt's own default for `toggleViewAction()` (the bare
        dock title, e.g. "Palette") rather than introducing a new label. Qt
        is believed to re-apply that default itself on a title change, but
        setting it here too makes that ours rather than Qt-version-dependent.
        The status tip has no Qt-side equivalent at all, so it would
        otherwise go stale silently the moment a dock's title changed after
        construction, which is exactly what `colour_dock` now does.
        """
        title = panel.windowTitle()
        action.setText(title)
        action.setStatusTip(f"Show or hide the {title} panel.")

    # ------------------------------------------------------------------
    # Dock panels
    # ------------------------------------------------------------------

    def _build_panels(self) -> None:
        """Construct the docks and give them the document.

        **The window owns the Document; the panels never load or own one.**
        They receive it and hand edits back through `document_changed`, which
        is what lets several views sit on one document later without any of
        them believing it is theirs.

        Imported inside the method for the same reason the canvas is: these
        pull in the whole render and core stack, and the module stays cheap to
        import without them.
        """
        from PyQt5.QtGui import QFontMetrics

        from daubed.ui.colour_dock import (
            DEFAULT_WIDTH_IN_FONT_HEIGHTS as COLOUR_DOCK_WIDTH,
        )
        from daubed.ui.colour_dock import ColourDock
        from daubed.ui.history_panel import (
            DEFAULT_COLUMN_SHARE as HISTORY_COLUMN_SHARE,
        )
        from daubed.ui.history_panel import (
            DEFAULT_WIDTH_IN_FONT_HEIGHTS as HISTORY_WIDTH,
        )
        from daubed.ui.history_panel import HistoryPanel
        from daubed.ui.layers_panel import (
            DEFAULT_THUMBNAIL_BOX as DEFAULT_LAYER_THUMBNAIL_BOX,
        )
        from daubed.ui.layers_panel import (
            DEFAULT_WIDTH_IN_FONT_HEIGHTS as LAYERS_WIDTH,
        )
        from daubed.ui.layers_panel import LayersPanel
        from daubed.ui.tools_panel import (
            DEFAULT_WIDTH_IN_FONT_HEIGHTS as TOOLS_WIDTH,
        )
        from daubed.ui.tools_panel import WINDOW_MINIMUM_COLUMNS, ToolsPanel

        font_height = QFontMetrics(self.font()).height()
        self.tools_panel = ToolsPanel(self)
        self.tools_panel.set_minimum_columns(WINDOW_MINIMUM_COLUMNS)
        self.layers_panel = LayersPanel(
            self,
            box=(
                self._settings.layer_thumbnail_size
                if self._settings is not None
                else DEFAULT_LAYER_THUMBNAIL_BOX
            ),
        )
        # The dock owns both panels; these two names stay so every existing
        # `self.palette_panel.`/`self.colours_panel.` call site elsewhere in
        # this class is unaffected by the merge.
        self.colour_dock = ColourDock(self)
        self.palette_panel = self.colour_dock.palette_panel
        self.palette_panel.set_sort_mode(self._stored_palette_sort_mode())
        self.colours_panel = self.colour_dock.colours_panel
        self._wire_favourites()
        self.history_panel = HistoryPanel(self)
        from daubed.ui.palette_preview_dock import PalettePreviewDock

        self.palette_preview_dock = PalettePreviewDock(
            self,
            marked_indices=lambda: self.palette_panel.strip.marked_indices,
            actions=(self._light_preview_action, self._palette_cycle_action),
        )
        from daubed.ui.colour_wheel_dock import ColourWheelDock

        self.colour_wheel_dock = ColourWheelDock(self, self.colours_panel)
        self.colour_wheel_dock.set_recent(self._recent_colours.colours)
        self.colour_wheel_dock.colour_settled.connect(self.remember_colour)
        self.colour_wheel_dock.field_settled.connect(self._return_focus_to_canvas)
        # The toggle only calls `setVisible`; a tab shown behind Layers must come
        # forward. `triggered`, not `toggled`, which fires before the dock shows.
        self.colour_wheel_dock.toggleViewAction().triggered.connect(
            lambda shown: shown and self.colour_wheel_dock.raise_()
        )
        from daubed.ui.reference_dock import ReferenceDock

        # A view beside the document, never in it: paint input and picks only.
        self.reference_dock = ReferenceDock(self)
        self.reference_dock.picked.connect(self._reference_picked)
        self.reference_dock.canvas_changed.connect(self._show_canvas_reference)
        self.reference_dock.field_settled.connect(self._return_focus_to_canvas)
        self.reference_dock.toggleViewAction().triggered.connect(
            lambda shown: shown and self.reference_dock.raise_()
        )
        if self._settings is not None:
            self.reference_dock.apply_preferences(self._settings.reference)
            self.reference_dock.preferences_changed.connect(self._store_reference)
        self._build_sprite_check()

        for panel in self.panels:
            if panel is self.layers_panel:
                # Add or delete a blank layer here must not recomposite either.
                panel.document_changed.connect(self._invalidate_for_last_edit)
            else:
                panel.document_changed.connect(self.canvas.invalidate)

        # The panel can now change how many layers there are, and the menu's
        # Delete and Raise/Lower items are gated on exactly that. Without this
        # the menu keeps the enablement it had before the panel's edit: a
        # Delete Layer that stays live down to the last layer, and then refuses.
        self.layers_panel.document_changed.connect(self._update_document_actions)
        # The panel's Duplicate, Delete and Merge Down land a live tool first.
        self.layers_panel.commit_requested.connect(self.canvas.commit_tool)
        # A row change edits nothing, but Frame View shows the active layer.
        self.layers_panel.active_layer_changed.connect(self.canvas.refresh)
        # Picking a frame means looking at it, so playback gives way.
        self.layers_panel.active_layer_changed.connect(self.stop_playback)
        # A locked or hidden row refuses what the menus offer, so they re-grey.
        self.layers_panel.active_layer_changed.connect(self._after_active_layer_change)
        # Stepping a frame under Frame View changes what the statistics describe.
        self.layers_panel.active_layer_changed.connect(self._sync_image_stats_dialog)
        # Sprite Check checks the active layer, and says when a group is selected.
        self.layers_panel.active_layer_changed.connect(self._sync_sprite_check)
        self.layers_panel.active_layer_changed.connect(self._sync_check_marks)
        # A Ctrl or Shift click changes what the Layers menu rows act on.
        self.layers_panel.layer_selection_changed.connect(self._layer_selection_changed)
        self.layers_panel.status_message_requested.connect(
            lambda text: self._show_status_message(text, 5000)
        )
        # The row's Onion button and View > Animation > Onion Skin are one state.
        self.layers_panel.onion_toggled.connect(self._onion_action.setChecked)
        # Play likewise; a canvas click or Escape while playing stops it.
        self.layers_panel.play_toggled.connect(self._play_action.setChecked)
        self.canvas.playback_interrupted.connect(self.stop_playback)
        # A panel edit is an undoable edit, so the Edit menu's labels and the
        # title's modified marker both move with it.
        for panel in self.panels:
            panel.document_changed.connect(self._refresh_title)
            panel.document_changed.connect(self._update_history_actions)
            # A palette edit recolours pixels without touching indices, so the
            # colour under a motionless cursor changes with nothing moving on
            # screen to prompt a re-read. Same for a layer the panel hides,
            # deletes or reorders: the sample is taken from the active layer.
            panel.document_changed.connect(self._refresh_cursor_readout)

        # The pencil, and the context it reads. The double-click gesture on a
        # swatch *triggers the action* rather than doing the work, so the
        # command has exactly one implementation whatever ends up hosting it.
        self._install_tool()
        self.palette_panel.strip.activated.connect(
            lambda _index: self._actions["palette-recolour"].trigger()
        )
        # **The command as the button's default action, not a `clicked`
        # connection.** That is what makes the button follow the action's
        # enabled state instead of the panel deciding separately when a swap
        # is possible: one state for one behaviour, which is the whole point
        # of the commands being freestanding actions.
        #
        # The short label goes on the action's `iconText`, not on the button:
        # a `QToolButton` holding a default action re-reads `iconText` every
        # time that action emits `changed`, and enabling it emits `changed`,
        # so a `setText` here survives until the first document is opened and
        # then silently reverts to the command's own label. Measured, not
        # guessed at. The command keeps the longer text for the keybind editor,
        # where it sits among a hundred others and has to say which swap.
        swap = self._actions["palette-swap"]
        swap.setIconText("Swap")
        self.palette_panel.swap_button.setDefaultAction(swap)
        # Load Palette gets the same short-label arrangement as Swap.
        load = self._actions["palette-load"]
        load.setIconText("Load...")
        self.palette_panel.load_button.setDefaultAction(load)
        # And for Recolour Entries, whose tooltip teaches marking.
        recolour = self._actions["palette-recolour-many"]
        recolour.setIconText("Recolour...")
        recolour.setToolTip(
            "Change every marked entry at once. Shift-click or Ctrl-click "
            "swatches to mark them."
        )
        self.palette_panel.recolour_button.setDefaultAction(recolour)
        # The same arrangement for the Colours panel's Wheel button. Its
        # tooltip goes on the action as well: the button re-reads `toolTip`
        # on the same `changed`, and nothing else shows this action's tip.
        primary = self._actions["palette-primary"]
        primary.setIconText("Wheel")
        primary.setToolTip(PICKER_TIP)
        self.colours_panel.picker_button.setDefaultAction(primary)
        # `palette-primary` always acts on the active slot, so a double-click
        # sets the slot itself rather than trusting the click that normally
        # precedes a double-click to have already done it. The Palette
        # panel's own equivalent gesture makes the same explicit call rather
        # than leaning on event ordering.
        self.colours_panel.primary.activated.connect(
            lambda: self._pick_colour_for_slot(0)
        )
        self.colours_panel.secondary.activated.connect(
            lambda: self._pick_colour_for_slot(1)
        )

        # Choosing a tool is the panel's whole job; owning one is the window's.
        self.tools_panel.tool_chosen.connect(self.select_tool)
        # The panel asks for a rewind rather than performing one, so a click
        # in the list and Ctrl+Z go through exactly the same code.
        self.history_panel.rewind_requested.connect(self.rewind_to)
        self.history_panel.transfer_requested.connect(self.show_transfer_steps)

        # The preview dock computes a table and never reaches the canvas; the
        # window forwards it. A view, so no invalidate and no history.
        preview = self.palette_preview_dock
        preview.display_remap_changed.connect(self.canvas.set_display_remap)
        preview.status_message.connect(self._show_status_message)
        if self._settings is not None:
            preview.apply_preferences(self._settings.palette_preview)
            preview.preferences_changed.connect(self._store_palette_preview)

        # **Default sides, chosen rather than inherited, and now complete.**
        # Tools at the top left, where every editor of this kind puts them and
        # where this window's comments have said they were going since the
        # chrome was built. Below them the colour dock, nearest the hand that
        # picks a colour. The right column is the stack column, and the
        # arrangement it was reserving for History is the one it got: History
        # above, Layers below.
        #
        # Only defaults: a saved layout overrides all of this, which is why
        # `restoreState` runs after every dock is built, and why adding these
        # is what bumps `STATE_VERSION`.
        self.addDockWidget(Qt.LeftDockWidgetArea, self.tools_panel)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.colour_dock)
        self.addDockWidget(Qt.RightDockWidgetArea, self.history_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self.layers_panel)
        # Tabbed with History, so showing it adds no height to the column,
        # and hidden until a mode or its View toggle asks for it.
        self.tabifyDockWidget(self.history_panel, self.palette_preview_dock)
        # The same group and reason: a list that only matters when asked for.
        self.addDockWidget(Qt.RightDockWidgetArea, self.sprite_check_dock)
        self.tabifyDockWidget(self.history_panel, self.sprite_check_dock)
        self.history_panel.raise_()
        self.palette_preview_dock.hide()
        self.sprite_check_dock.hide()
        # Layers is the one tab group tall enough for a usable wheel; hidden,
        # since tabbing it on first run would hide Layers.
        self.addDockWidget(Qt.RightDockWidgetArea, self.colour_wheel_dock)
        self.tabifyDockWidget(self.layers_panel, self.colour_wheel_dock)
        # The same group, for the same height, and hidden for the same reason.
        self.addDockWidget(Qt.RightDockWidgetArea, self.reference_dock)
        self.tabifyDockWidget(self.layers_panel, self.reference_dock)
        self.layers_panel.raise_()
        self.colour_wheel_dock.hide()
        self.reference_dock.hide()
        # Restored before this hide, so take it back off the canvas.
        self.reference_dock.refresh_canvas()

        # Widths in font heights so they travel across DPIs. The palette's is
        # transferred from a reference whose panels float over the canvas, so
        # it is an estimate; the Layers width was cut from that same estimate
        # after it read as far too wide for a column of checkbox-and-name
        # rows. Docks sharing a column share a width, so these are requests
        # that Qt reconciles rather than four independent numbers.
        self.resizeDocks(
            [
                self.tools_panel,
                self.colour_dock,
                self.history_panel,
                self.layers_panel,
            ],
            [
                round(width * font_height)
                for width in (
                    TOOLS_WIDTH,
                    COLOUR_DOCK_WIDTH,
                    HISTORY_WIDTH,
                    LAYERS_WIDTH,
                )
            ],
            Qt.Horizontal,
        )
        # Only the ratio matters: Qt scales both to the column it lays out.
        self.resizeDocks(
            [self.history_panel, self.layers_panel],
            [
                round(1000 * HISTORY_COLUMN_SHARE),
                round(1000 * (1 - HISTORY_COLUMN_SHARE)),
            ],
            Qt.Vertical,
        )
        # Qt hands the height a squeeze took from Tools to Colours for good;
        # this gives it back when the window grows again.
        self._tools_height_keeper = DockHeightKeeper(
            self, self.tools_panel, self.colour_dock
        )
        # The right column leaks the same way: History stops at its floor
        # first, so a deep squeeze takes from Layers and the regrowth (then
        # the saved layout) leaves History taller than the split it had.
        self._layers_height_keeper = DockHeightKeeper(
            self, self.layers_panel, self.history_panel
        )

    def _hand_out_document(self, document) -> None:
        """Give every surface that renders a document the current one.

        One method rather than the loop repeated at each call site, because the
        options strip joined the fan-out and is not a dock: it does not appear
        in `panels`, so a fifth site written by copying a fourth would hand the
        document to every panel and silently miss the strip. The failure would
        be a Brush edge combo still greyed and reading Stipple after a
        truecolour document replaced an indexed one.
        """
        for panel in self.panels:
            panel.set_document(document)
        self.options_strip.set_document(document)
        # A document switch clears the canvas's remap with its compositor,
        # and the dock emits only when its table changes, so the active
        # views are put back on whatever document is now showing.
        self.canvas.set_display_remap(self.palette_preview_dock.display_remap)

    def _store_palette_preview(self) -> None:
        if self._settings is not None:
            self._settings.palette_preview = self.palette_preview_dock.preferences()

    def _store_reference(self) -> None:
        if self._settings is not None:
            self._settings.reference = self.reference_dock.preferences()

    def _show_canvas_reference(self, shown) -> None:
        """Hand the Reference panel's canvas choice to the canvas. Paint only."""
        from daubed.ui.canvas_widget import CanvasReference

        self.canvas.set_reference(None if shown is None else CanvasReference(*shown))

    def _reference_picked(self, value, secondary: bool, message: str) -> None:
        if value is not None:
            self._picked_value(value, secondary)
        self._show_status_message(message, 5000)

    def open_reference_image(self) -> None:
        """Show the Reference panel, in front of its tab group, and run its Open."""
        self.reference_dock.show()
        self.reference_dock.raise_()
        self.reference_dock.open_dialog()

    # ------------------------------------------------------------------
    # Sprite Check
    # ------------------------------------------------------------------

    def _build_sprite_check(self) -> None:
        """The dock, its switches and the debounce that re-checks after edits.

        **Checked only while the list is on show**, which is not `isVisible()`:
        Qt parks a tab that is not current offscreen and leaves it visible, so
        behind History the dock would check after every stroke for nobody.
        `visibilityChanged` does follow tab switches, so its last value is kept.
        """
        from daubed.ui.sprite_check_dock import SpriteCheckDock

        dock = SpriteCheckDock(self)
        self.sprite_check_dock = dock
        self._sprite_check_switches = (
            self._settings.sprite_check_rules if self._settings is not None else {}
        )
        dock.set_switches(self._sprite_check_switches)
        self._sprite_check_shown = False
        self._sprite_check_dirty = True
        self._sprite_check_timer = QTimer(self)
        self._sprite_check_timer.setSingleShot(True)
        self._sprite_check_timer.setInterval(SPRITE_CHECK_DEBOUNCE_MS)
        self._sprite_check_timer.timeout.connect(self._auto_sprite_check)
        dock.visibilityChanged.connect(self._sprite_check_visibility)
        dock.rule_toggled.connect(self._sprite_check_rule_toggled)
        dock.finding_selected.connect(lambda _finding: self._sync_check_marks())
        dock.finding_activated.connect(lambda finding: self.canvas.centre_on(finding.rect))
        dock.fix_requested.connect(self.fix_sprite_check)
        dock.check_requested.connect(self.check_sprite_now)
        dock.toggleViewAction().triggered.connect(lambda shown: shown and dock.raise_())

    def show_sprite_check(self) -> None:
        """Image > Sprite Check: show the dock in front of its tab group and
        check now, whatever it costs: the user just asked for it."""
        dock = self.sprite_check_dock
        dock.show()
        dock.raise_()
        if not self._sprite_check_fresh():
            self.check_sprite_now()

    def _sync_sprite_check(self) -> None:
        """Something the list reads may have changed. Re-checks after the
        debounce while on show; otherwise remembers to when next shown."""
        dock = getattr(self, "sprite_check_dock", None)
        if dock is None:
            return
        self._sprite_check_dirty = True
        dock.note_edit()
        if self._sprite_check_shown:
            self._sprite_check_timer.start()

    def _sprite_check_visibility(self, shown: bool) -> None:
        self._sprite_check_shown = bool(shown)
        if shown and (self._sprite_check_dirty or self.sprite_check_dock.report is None):
            self._sprite_check_timer.start()
        elif not shown:
            self._sprite_check_timer.stop()
        self._sync_check_marks()

    def _sprite_check_over_budget(self, document) -> bool:
        if document is None or active_group(document) is not None:
            return False
        return document.size.w * document.size.h > sprite_check.AUTO_CHECK_PIXELS

    def _auto_sprite_check(self) -> None:
        if not self._sprite_check_shown:
            return
        document, dock = self._document, self.sprite_check_dock
        if self._sprite_check_over_budget(document):
            # Another layer's or document's rows would read as this one's.
            if dock.report is not None and not self._sprite_check_on_active_layer(dock.report):
                dock.clear_report()
            dock.show_out_of_date()
            self._sync_check_marks()
            return
        self._run_sprite_check()

    def check_sprite_now(self) -> None:
        """Check Now: at once, under a progress dialog with Cancel when the
        layer is too big to check after every edit."""
        self._sprite_check_timer.stop()
        if not self._sprite_check_over_budget(self._document):
            self._run_sprite_check()
            return
        try:
            with progress.open_progress(self, "Sprite Check") as reporter:
                self._run_sprite_check(reporter)
        except Cancelled:
            self.sprite_check_dock.show_out_of_date()
            self._sync_check_marks()

    def _run_sprite_check(self, reporter=None) -> sprite_check.Report:
        document = self._document
        if reporter is None:
            report = sprite_check.check(document, None, self._sprite_check_switches)
        else:
            report = sprite_check.check(
                document, None, self._sprite_check_switches, progress=reporter
            )
        self._sprite_check_dirty = False
        self.sprite_check_dock.set_report(report)
        self._sync_check_marks()
        return report

    def _sprite_check_rule_toggled(self, _rule_id: str, _on: bool) -> None:
        """Store the switches as their diff from the defaults, then re-check."""
        self._sprite_check_switches = sprite_check.prune_switches(
            self.sprite_check_dock.switches
        )
        if self._settings is not None:
            self._settings.sprite_check_rules = self._sprite_check_switches
        self._sync_check_marks()
        self._sync_sprite_check()

    def _sync_check_marks(self) -> None:
        """The canvas boxes the shown report's findings, only while the list
        is on show and current, and only on the document and layer the report
        read: an out-of-date list would box pixels already fixed."""
        dock = getattr(self, "sprite_check_dock", None)
        if dock is None:
            return
        report = dock.report
        if (
            not self._sprite_check_shown
            or dock.is_out_of_date
            or report is None
            or not self._sprite_check_on_active_layer(report)
        ):
            self.canvas.set_check_marks(())
            return
        switches = self._sprite_check_switches
        rects = [
            finding.rect
            for result in report.results
            if sprite_check.rule_enabled(sprite_check.RULES_BY_ID[result.rule], switches)
            for finding in result.findings
        ]
        current = dock.current_finding
        self.canvas.set_check_marks(rects, None if current is None else current.rect)

    def _sprite_check_on_active_layer(self, report) -> bool:
        """Whether `report` read this document's active layer, edited since or not."""
        document = self._document
        return (
            document is not None
            and report.document_id == id(document)
            and active_group(document) is None
            and report.layer_index(document) == document.active_index
        )

    def _sprite_check_fresh(self, report=None) -> bool:
        """Whether `report` (the dock's by default) still describes the active
        layer exactly, so a Fix built from it may be written."""
        document = self._document
        report = self.sprite_check_dock.report if report is None else report
        return (
            report is not None
            and report.is_current(document)
            and self._sprite_check_on_active_layer(report)
        )

    def fix_sprite_check(self, rule_id: str, finding=None) -> bool:
        """Fix one finding, or with `finding` None every fixable finding of
        `rule_id`, as one undo step. Returns whether anything was written.

        Refuses a report that no longer describes the layer, and a layer that
        refuses pixels (shown in the status bar), before anything lands. A
        live tool's content lands first, as for Erase Selection; that moves the
        layer on, so the list is checked again and only findings still there
        with the same rectangle are fixed, with the Fix the new check chose.
        """
        document = self._document
        report = self.sprite_check_dock.report
        if document is None or not self._sprite_check_fresh(report):
            self._show_status_message(SPRITE_CHECK_STALE_MESSAGE, 5000)
            return False
        writable, reason = self._active_layer_writable()
        if not writable:
            self._show_status_message(reason, 5000)
            return False
        # Only rows the user saw: a landed shape can be a new stray.
        clicked = report.result(rule_id)
        if clicked is None:
            return False
        shown = {f.rect for f in clicked.fixable} if finding is None else {finding.rect}
        self.canvas.commit_tool()
        if not self._sprite_check_fresh(report):
            if self._sprite_check_over_budget(document):
                self.sprite_check_dock.show_out_of_date()
                self._sync_check_marks()
                self._show_status_message(SPRITE_CHECK_STALE_MESSAGE, 5000)
                return False
            layer_uid = report.layer_uid
            report = self._run_sprite_check()
            if report.layer_uid != layer_uid or not self._sprite_check_fresh(report):
                self._show_status_message(SPRITE_CHECK_STALE_MESSAGE, 5000)
                return False
        result = report.result(rule_id)
        index = report.layer_index(document)
        if result is None or index is None:
            return False
        fixing = [f for f in result.fixable if f.rect in shown]
        if finding is not None:
            fixing = fixing[:1]
        patch = sprite_check.fix_patch(document, index, fixing) if fixing else None
        if patch is None:
            self._show_status_message(SPRITE_CHECK_NOTHING_MESSAGE, 5000)
            return False
        rect, pixels = patch
        commands.commit_pixel_rects(
            document,
            [(index, rect, pixels)],
            description=sprite_check.fix_description(rule_id, len(fixing)),
            # Small and not cancellable, so the checkpoints have nothing to do.
            checkpoint=lambda _final: None,
        )
        self._invalidate_for_last_edit()
        self._after_stroke()
        return True

    @property
    def panels(self):
        """Every dock, in the order View > Panels lists them.

        One tuple drives the Panels submenu's toggles, the document handout and the
        refresh loops, so a panel cannot be built and then quietly left out of
        one of the three. `colour_dock` stands in for `palette_panel` and
        `colours_panel` both: it implements the same `set_document`/
        `document_changed` interface, feeding each of the two panels it owns
        internally.
        """
        return (
            self.tools_panel,
            self.colour_dock,
            self.history_panel,
            self.layers_panel,
            self.colour_wheel_dock,
            self.palette_preview_dock,
            self.sprite_check_dock,
            self.reference_dock,
        )

    # ------------------------------------------------------------------
    # Status bar
    # ------------------------------------------------------------------

    def _build_status_bar(self) -> None:
        """Contextual help on the left, readouts and zoom control on the right.

        The left-hand help costs nothing to build: Qt sends an action's
        `statusTip` up to this window on hover, and `event` shows it, so it is
        real behaviour driven by state that already exists rather than a
        second description of the menus that could drift from them.
        """
        # Imported here rather than at the top for the reason the canvas is:
        # it reaches the checkerboard tile through `canvas_widget`, which
        # pulls in the render stack this module stays cheap to import without.
        from daubed.ui.colour_swatch import ColourSwatch

        self._colour_readout_mode = (
            self._settings.colour_readout_mode
            if self._settings is not None
            else DEFAULT_COLOUR_READOUT_MODE
        )
        #: Filled in by `_add_view_menu_toggles`, which runs after this. The
        #: setter checks it rather than assuming, so a mode set between the two
        #: does not reach for a menu that does not exist yet.
        self._colour_mode_actions: dict[str, QAction] = {}
        #: The last sampled RGBA, kept so switching mode can re-render the
        #: pixel already on show. Without it the label would keep its RGB text
        #: while the button next to it read HSV, which is the one state the two
        #: must never be able to reach.
        self._colour_sample: tuple[int, int, int, int] | None = None
        #: Where that sample was taken, kept so the readout can be re-read
        #: when the pixel changes under a cursor that has not moved. `None`
        #: whenever the pointer is off the image, which is the state in which
        #: there is nothing to refresh rather than a position of (0, 0). Over
        #: a tile copy it holds the wrapped pixel, the one shown.
        self._cursor_pixel: tuple[int, int] | None = None
        #: Whether that pixel was read off a tile copy, so a refresh
        #: keeps the position label greyed rather than losing the cue.
        self._cursor_on_copy = False
        #: The image size a copy reading was taken at: once it changes, the ring
        #: shows another pixel at that point, so a refresh blanks the reading.
        self._cursor_copy_size: Size | None = None
        #: The message as written, and the possibly shortened form actually
        #: handed to the bar. Both, because the tooltip has to offer the whole
        #: sentence while `messageChanged` reports only what is on show, and
        #: telling one from the other is how a message that arrived without
        #: passing through `_show_status_message` is recognised.
        self._status_message_full = ""
        self._status_message_shown = ""
        #: `(text, deadline)` for the last `_show_status_message`, the deadline
        #: on `_status_clock` or None for a permanent message.
        self._status_message_record: tuple[str, float | None] | None = None
        #: The hover tip on show, or None. Apart from the record, so a tool
        #: hint or a landing preview never takes it for one of ours.
        self._status_tip_full: str | None = None
        #: The message "Rendering preview" covered, to put back when it lands.
        self._status_message_under_preview: tuple[str, float | None] | None = None
        #: The selection-area readout text last pushed to the bar, so a later
        #: `None` knows whether it is our own message still showing (clear
        #: it) or something else that displaced it (leave it alone).
        self._selection_readout: str | None = None
        #: The live tool's standing line (`ToolContext.show_hint`), `""` for none.
        self._tool_hint = ""
        #: Whether a hint went while covered, so the next clear owes the readout.
        self._readout_owed = False
        #: The committed selection the readout last spoke about, so
        #: `_sync_selection` (run on every stroke, not just a selection
        #: change) does not push a message, or stomp a warning, on a plain
        #: pencil stroke.
        self._last_reported_selection: Selection | None = None

        self._size_label = QLabel()
        self._position_label = QLabel()
        self._units_label = QLabel("px")
        self._colour_label = QLabel()
        self._zoom_label = QLabel()
        for label in (
            self._size_label,
            self._position_label,
            self._colour_label,
            self._zoom_label,
        ):
            label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        # Each readout sized to the widest text it can hold (see `_readout_width`).
        self._fit_size_readouts()
        self._fit_zoom_readout()
        self._colour_label.setMinimumWidth(
            max(
                self._readout_width(self._colour_label, text)
                for text in ("359°, 100%, 100%  255", "255, 255, 255  255")
            )
        )
        self._colour_swatch = ColourSwatch()
        self._colour_swatch.setToolTip("Active layer's colour under cursor")
        self._size_label.setToolTip("Image size")
        self._position_label.setToolTip(CURSOR_POSITION_TIP)
        self._colour_label.setToolTip("Active layer's colour under cursor, then its alpha")
        self._zoom_label.setToolTip("Zoom level. Click to type one.")
        # A click opens Zoom To, in place of an editable field that would need
        # its own width in a measured bar and its own Escape handling.
        self._zoom_label.setCursor(Qt.PointingHandCursor)
        self._zoom_label.installEventFilter(self)

        self._zoom_slider = QSlider(Qt.Horizontal)
        # Bound to the **ladder index**, never to a scale. A slider over a
        # float could put the view between two steps, which is the state the
        # ladder exists to make unreachable.
        self._zoom_slider.setRange(0, len(ZOOM_STEPS) - 1)
        self._zoom_slider.setValue(self.canvas.zoom_index)
        self._zoom_slider.setFixedWidth(120)
        self._zoom_slider.setToolTip("Zoom")
        self._zoom_slider.valueChanged.connect(self._on_zoom_slider_moved)

        self._colour_mode_button = QToolButton()
        self._colour_mode_button.setAutoRaise(True)
        # Fixed rather than sized to its text: "RGB" and "HSV" render a few
        # pixels apart, and a button that changed width as it was clicked
        # would shove the whole right-hand group sideways.
        self._colour_mode_button.setFixedWidth(44)
        self._colour_mode_button.setToolTip("Show the cursor colour as RGB or HSV")
        self._colour_mode_button.setStatusTip(
            "Switch the status bar colour readout between RGB and HSV."
        )
        self._colour_mode_button.clicked.connect(self._toggle_colour_readout_mode)
        self._colour_mode_button.setText(
            COLOUR_READOUT_LABELS[self._colour_readout_mode]
        )

        self._fit_button = QToolButton()
        fit_action = self._actions["view-zoom-fit"]
        self._fit_button.setDefaultAction(fit_action)
        fit_action.changed.connect(self._set_fit_button_icon)
        self._fit_button.pressed.connect(self._set_fit_button_icon)
        self._fit_button.released.connect(self._set_fit_button_icon)
        self._fit_button.installEventFilter(self)
        self._set_fit_button_icon()

        # `_colour_label` sits after `_units_label`, never before it: ahead of
        # the unit the bar would read "colour, px" rather than "position px,
        # colour".
        groups = (
            (self._size_label,),
            (self._position_label, self._units_label),
            # Swatch first, then the numbers it stands for: the eye reaches
            # the colour before the reading of it, which is the order the
            # swatch exists to serve.
            (self._colour_swatch, self._colour_label, self._colour_mode_button),
            (self._zoom_label, self._zoom_slider, self._fit_button),
        )
        #: Every readout, left to right, for anything that has to walk them.
        self._permanent_status_widgets = tuple(
            widget for group in groups for widget in group
        )
        #: One container for all the readouts: `QStatusBar` spaces permanent
        #: widgets 6px apart and resets that on every re-layout.
        self._status_readouts = QWidget()
        row = QHBoxLayout(self._status_readouts)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(READOUT_GAP_BETWEEN_GROUPS)
        for group in groups:
            inner = QHBoxLayout()
            inner.setContentsMargins(0, 0, 0, 0)
            inner.setSpacing(READOUT_GAP_IN_GROUP)
            for widget in group:
                inner.addWidget(widget)
            row.addLayout(inner)
        self.statusBar().addPermanentWidget(self._status_readouts)
        self.statusBar().messageChanged.connect(self._on_status_message_changed)
        # The readouts' left edge is the message's width, so their moving is
        # what makes a message on show need eliding again.
        self._status_readouts.installEventFilter(self)

    @staticmethod
    def _readout_width(label: QLabel, template: str) -> int:
        """A readout's minimum width: `template`'s advance plus `READOUT_PAD`.

        **Sized to the widest text the readout can hold** so the bar does not
        re-lay-out on every mouse move as the digit count changes, which reads
        as a flicker. The templates are real limits: every image New Image or
        Resize can make fits the size and position ones, the zoom ladder is
        finite, and the colour's worst case is the wider of its two modes
        (HSV's `359°, 100%, 100%  255` over RGB's).

        A minimum rather than a fixed width, so a loaded file larger than
        `MAX_DIMENSION` grows its label instead of clipping it.
        """
        return QFontMetrics(label.font()).horizontalAdvance(template) + READOUT_PAD

    def _fit_size_readouts(self) -> None:
        """Size and position readouts wide enough for `MAX_DIMENSION` or the
        open image, whichever is larger in each axis.

        A loaded file can exceed what New Image makes, and its last pixel's
        position would otherwise squeeze the message below its floor.
        """
        w = h = MAX_DIMENSION
        if self._document is not None:
            w = max(w, self._document.size.w)
            h = max(h, self._document.size.h)
        self._size_label.setMinimumWidth(
            self._readout_width(self._size_label, self._format_size(w, h))
        )
        self._position_label.setMinimumWidth(
            self._readout_width(
                self._position_label, self._format_position(w - 1, h - 1)
            )
        )

    def _sync_status_bar_minimum(self) -> None:
        """Make the window unable to narrow past the readouts plus a message.

        **`QMainWindow` folds in the status bar's explicit `minimumSize()`, never
        its `minimumSizeHint()`**, so without this the window narrows well past
        the width the readouts need and they paint over one another.

        The size grip is added from its own hint rather than read back from the
        bar's: the grip stays hidden until the window is first shown, so the
        bar's hint leaves it out when this runs at construction. Right of the
        readouts sit the bar's layout spacing, a 1px spacer and the grip.
        """
        bar = self.statusBar()
        grip = bar.findChild(QSizeGrip)
        chrome = 0
        if bar.isSizeGripEnabled() and grip is not None:
            chrome = (
                bar.layout().spacing()
                + STATUS_BAR_GRIP_SPACER
                + grip.sizeHint().width()
            )
        # A hidden label's resize never reaches the nested layouts, so their
        # cached hints stay stale until this forces them to be recomputed.
        row = self._status_readouts.layout()
        row.invalidate()
        row.activate()
        bar.setMinimumWidth(
            self._status_readouts.minimumSizeHint().width()
            + chrome
            + STATUS_MESSAGE_LEAD
            + STATUS_MESSAGE_GAP
            + STATUS_MESSAGE_FLOOR
        )

    # ------------------------------------------------------------------
    # Status messages
    # ------------------------------------------------------------------

    def _show_status_message(self, text: str, timeout: int = 0) -> None:
        """Put `text` in the status bar, shortened to what will actually fit.

        **`QStatusBar` clips rather than elides, and that is the defect this
        exists for.** It draws the message with a plain `drawText` into the
        rect left over beside the permanent widgets, so a message wider than
        that rect loses its tail mid-glyph with nothing to say it was cut:
        measured at the default 1100x800 window, 25 characters of the 65 in
        Cut's refusal survive and it reads as the complete sentence "Cannot
        cut from this imag". An ellipsis is the whole difference between a
        message the reader knows is truncated and one they do not.

        The timeout is passed straight through rather than reimplemented,
        which is why eliding happens here at the call site instead of
        centrally on `messageChanged`: that signal reports the text and not
        the timeout, so a handler that re-showed an elided version would
        silently turn every timed message into a permanent one.
        """
        self._status_message_full = text
        self._status_message_shown = self._elide_for_status_bar(text)
        self._status_tip_full = None
        deadline = _status_clock() + timeout / 1000.0 if timeout > 0 else None
        self._status_message_record = (text, deadline)
        self.statusBar().showMessage(self._status_message_shown, timeout)

    def event(self, event) -> bool:
        """Route a hovered `statusTip` through the eliding path.

        `QMainWindow` hands a `QStatusTipEvent` straight to
        `QStatusBar.showMessage`, which clips a long tip mid-glyph. An empty
        tip (the hover ended) still goes to Qt, so the clear runs as before.

        **Any tip over the selection readout leaves it owed**, so the clear
        puts it back. Opening a menu sends an empty tip before any real one,
        so a cancelled menu command (Feather Selection) left the bar blank.
        """
        if (
            event.type() == QEvent.StatusTip
            and getattr(self, "_status_readouts", None) is not None
        ):
            if self._selection_readout is not None and (
                self._status_message_full == self._selection_readout
            ):
                self._readout_owed = True
            if event.tip():
                self._show_status_tip(event.tip())
                return True
        return super().event(event)

    def _show_status_tip(self, tip: str) -> None:
        """Show a hovered tip elided, with no timeout, as Qt's own route does.

        **Not `_show_status_message`**: that writes the record, which makes a
        message one of ours, and a tool hint would then replace the tip
        mid-hover while a landing preview would bring it back after the
        pointer had left.
        """
        self._status_message_full = tip
        self._status_message_shown = self._elide_for_status_bar(tip)
        self._status_tip_full = tip
        self.statusBar().showMessage(self._status_message_shown)

    @property
    def status_message(self) -> str:
        """The message as composed, whatever the bar had room to draw.

        **What anything asserting on a message wants**, and the reason it is
        offered rather than left to `QStatusBar.currentMessage()`: that one
        returns the shortened form, so a check on it reads a fact about the
        window's current width as though it were a fact about the program.
        Widen the window and it passes, narrow it and the same code fails,
        with the message perfectly correct either way.
        """
        return self._status_message_full

    def _elide_for_status_bar(self, text: str) -> str:
        """`text` cut to the message area's width, with an ellipsis.

        Returns `text` untouched when the width cannot be established, which
        is the honest answer before the bar has been laid out: eliding against
        a width of zero would show nothing at all, and clipping is at least
        what the program did before.
        """
        available = self._status_message_width()
        if available <= 0:
            return text
        return QFontMetrics(self.statusBar().font()).elidedText(
            text, Qt.ElideRight, available
        )

    def _status_message_width(self) -> int:
        """Pixels the bar actually paints a message into, left of the readouts.

        **Not the readouts' left edge**: `QStatusBar` insets the message by
        `STATUS_MESSAGE_LEAD` and stops `STATUS_MESSAGE_GAP` short of them, so
        text elided to the whole edge loses its ellipsis to the clip. The
        container's edge rather than its children's, since those report
        geometry in the container's own coordinates. Read at the moment a
        message is shown rather than cached, since this number is a function
        of the window's width, and the window is resizable.
        """
        if not self._status_readouts.isVisible():
            return 0
        return max(
            0,
            self._status_readouts.geometry().left()
            - STATUS_MESSAGE_LEAD
            - STATUS_MESSAGE_GAP,
        )

    def _hook_menu_bar_row_tips(self) -> None:
        """Let every menu-bar menu's rows show a tip the bar cannot as a tooltip.

        A hover tip the bar elides cannot be read in full anywhere else: the
        bar's own tooltip carries it, but moving the pointer to the bar ends
        the hover, and Qt clears the message before the tooltip can show. A
        greyed row is worse off, since Fusion will not make a disabled row
        current and so sends no tip for it at all, which leaves its refusal
        reason unreadable however short it is.

        **Every menu, eagerly, at construction.** Hooking a menu only once it
        had sent a tip would never hook one whose rows are all greyed, the
        case with the most to say. The bar itself is watched too, so a menu
        inserted later (the Addons menu) is hooked as it arrives.
        """
        bar = self.menuBar()
        bar.setProperty(ROW_TIP_TOOLTIPS_PROPERTY, True)
        bar.installEventFilter(self)
        for action in bar.actions():
            if isinstance(action.menu(), QMenu):
                self._hook_row_tip_tooltips(action.menu())

    def _hook_row_tip_tooltips(self, menu: QMenu) -> None:
        """Watch `menu` and every submenu under it for row tooltips, once each.

        A menu showing tooltips of its own (`toolTipsVisible()`) is not
        hooked, since its rows' tooltips are already what a hover shows, but
        its submenus still are.
        """
        if menu.property(ROW_TIP_TOOLTIPS_PROPERTY):
            return
        if not menu.toolTipsVisible():
            menu.setProperty(ROW_TIP_TOOLTIPS_PROPERTY, True)
            menu.installEventFilter(self)
        for action in menu.actions():
            if isinstance(action.menu(), QMenu):
                self._hook_row_tip_tooltips(action.menu())

    def _row_tip_needs_tooltip(self, action: QAction, tip: str) -> bool:
        """Whether a hovered row's whole tip has nowhere else to be read.

        True for a disabled row, whose tip never reaches the bar, and for one
        the bar would elide at its width now. A width not yet known means the
        bar shows the tip whole, so an enabled row then needs nothing.
        """
        if not action.isEnabled():
            return True
        return (
            self._status_message_width() > 0
            and self._elide_for_status_bar(tip) != tip
        )

    def _show_row_tip_tooltip(self, menu: QMenu, event) -> bool:
        """Answer a menu's hover-delay `ToolTip` with the row's whole tip, if needed.

        **Read from the action at tooltip time**, not from the bar's last
        message: a refusal reason is rewritten as the document changes, and
        the window can be resized between the hover and the tooltip. Shown
        through `QToolTip` rather than set as the action's `toolTip`, which a
        toolbar button sharing the action shows as its name, and which could
        not follow the bar's width anyway. The row's rect makes Qt hide the
        tooltip once the pointer leaves the row.
        """
        action = menu.actionAt(event.pos())
        if action is None or action.isSeparator():
            return False
        tip = action.statusTip()
        if not tip or not self._row_tip_needs_tooltip(action, tip):
            return False
        QToolTip.showText(
            event.globalPos(),
            wrapped_text_tooltip(tip),
            menu,
            menu.actionGeometry(action),
        )
        return True

    def eventFilter(self, watched, event) -> bool:
        if event.type() in (QEvent.PaletteChange, QEvent.StyleChange, QEvent.Show,
                             QEvent.WindowActivate, QEvent.WindowDeactivate):
            if watched in self._menu_icon_actions:
                self._refresh_menu_icons(watched)
        if watched is getattr(self, "_fit_button", None) and event.type() in (
            QEvent.PaletteChange, QEvent.StyleChange, QEvent.Show, QEvent.Resize,
            QEvent.WindowActivate, QEvent.WindowDeactivate, QEvent.HoverEnter, QEvent.HoverLeave,
        ):
            self._set_fit_button_icon()
        if event.type() == QEvent.PaletteChange:
            action = self._toolbar_button_actions.get(watched)
            if action is not None:
                self._set_toolbar_button_icon(action)
        if event.type() == QEvent.ToolTip and isinstance(watched, QMenu):
            if (
                watched.property(ROW_TIP_TOOLTIPS_PROPERTY)
                and not watched.toolTipsVisible()
                and self._show_row_tip_tooltip(watched, event)
            ):
                return True
        elif event.type() in (
            QEvent.ActionAdded,
            QEvent.ActionChanged,
        ) and watched.property(ROW_TIP_TOOLTIPS_PROPERTY):
            # Changed too: `setMenu` on a row already in the menu sends only that.
            submenu = event.action().menu()
            if isinstance(submenu, QMenu):
                self._hook_row_tip_tooltips(submenu)
        if watched is self._status_readouts and event.type() in (
            QEvent.Move,
            QEvent.Resize,
        ):
            self._reelide_status_message()
        if (
            watched is getattr(self, "_zoom_label", None)
            and event.type() == QEvent.MouseButtonRelease
            and event.button() == Qt.LeftButton
            and watched.rect().contains(event.pos())
        ):
            action = self._actions.get("view-zoom-to")
            if action is not None and action.isEnabled():
                action.trigger()
            return True
        return super().eventFilter(watched, event)

    def _reelide_status_message(self) -> None:
        """Elide the message on show again against the width it has now.

        **Eliding once, at `_show_status_message`, went stale two ways**: a
        window narrowed after the message appeared clipped it mid-glyph, and a
        message shown straight after `show()` was elided against a width the
        first layout pass then took away, so its ellipsis was cut.

        Only a message this window composed or a hover tip it showed, still on
        show, is touched: a raw `showMessage` from elsewhere carries a timeout
        this window cannot see, and re-showing it would make it permanent. A
        hover tip has none (Qt clears it with an empty tip when the hover
        ends), so it is re-shown at 0. The deadline is kept as recorded, so a
        resize cannot extend a timed message.
        """
        record = self._status_message_record
        bar = self.statusBar()
        tip = self._status_tip_full
        if (
            tip is not None
            and tip == self._status_message_full
            and bar.currentMessage() == self._status_message_shown
        ):
            if self._status_message_width() <= 0:
                return
            shown = self._elide_for_status_bar(tip)
            if shown != self._status_message_shown:
                # Set before showMessage: messageChanged takes a text it
                # does not recognise for a foreign message.
                self._status_message_shown = shown
                bar.showMessage(shown)
            return
        if (
            record is None
            or record[0] != self._status_message_full
            or bar.currentMessage() != self._status_message_shown
            or self._status_message_width() <= 0
        ):
            return
        shown = self._elide_for_status_bar(record[0])
        if shown == self._status_message_shown:
            return
        deadline = record[1]
        timeout = 0 if deadline is None else _remaining_ms(deadline)
        if deadline is not None and timeout <= 0:
            bar.clearMessage()
            return
        self._status_message_shown = shown
        bar.showMessage(shown, timeout)

    def _on_status_message_changed(self, text: str) -> None:
        """Keep the full sentence reachable by hovering the message area.

        **Hung off the signal rather than off the call sites** so it also
        covers the messages this window never composes, a raw `showMessage`
        from elsewhere. The signal carries an empty string when a message
        clears or times out, so the tooltip cannot outlive the message it
        explains.

        A message that does not match what `_show_status_message` or
        `_show_status_tip` last handed over came from one of those other
        paths, so it is its own full text.

        **A clear puts a live tool's hint back**, or the selection readout a
        withdrawn hint still owes, after the reset so it gets a record of its
        own. That re-enters this slot once, with a non-empty message, which
        changes nothing and stops.
        """
        if not text:
            self._status_message_full = ""
            self._status_message_shown = ""
            self._status_tip_full = None
            self.statusBar().setToolTip("")
            if self._tool_hint:
                self._show_status_message(self._tool_hint)
            elif self._readout_owed:
                self._restore_selection_readout()
            return
        if text != self._status_message_shown:
            self._status_message_full = text
            self._status_message_shown = text
            self._status_tip_full = None
        self.statusBar().setToolTip(plain_text_tooltip(self._status_message_full))

    def _set_tool_hint(self, text: str) -> None:
        """`ToolContext.show_hint`: hold `text` as the live tool's standing line.

        Shown now only over an empty bar or one of this window's own untimed
        messages (the selection readout, the previous hint): a timed refusal
        or a hovered status tip keeps the bar, and the hint follows once
        it clears. Withdrawn, it clears the bar only if it is what the bar
        shows, and puts back the selection readout it displaced: at once, or
        once whatever covers the hint clears.
        """
        previous = self._tool_hint
        self._tool_hint = text
        record = self._status_message_record
        ours_untimed = (
            record is not None
            and record[1] is None
            and record[0] == self._status_message_full
        )
        if text:
            if not self.statusBar().currentMessage() or ours_untimed:
                self._show_status_message(text)
            return
        if not previous:
            return
        if ours_untimed and self._status_message_full == previous:
            self.statusBar().clearMessage()
            self._restore_selection_readout()
        else:
            self._readout_owed = True

    def _restore_selection_readout(self) -> None:
        self._readout_owed = False
        if self._document is not None and self._document.selection is not None:
            self._show_selection_readout(self._document.selection)

    def _on_zoom_slider_moved(self, index: int) -> None:
        if index != self.canvas.zoom_index:
            self.canvas.set_zoom_index(index)

    def zoom_to_dialog(self) -> None:
        """Pick a ladder step from a list, or type a level, and jump to it.

        **A typed level snaps to the nearest step** rather than loosening the
        ladder: every round percentage a sprite artist asks for is already a
        step, and a free scale would rule the pixel grid unevenly. A snap is
        said in the status bar so the readout is not a surprise.
        """
        if self._document is None:
            return
        items = [self._format_zoom(scale) for scale in ZOOM_STEPS]
        text, accepted = prompts.ask_zoom_level(self, items, self.canvas.zoom_index)
        if not accepted:
            return
        scale = parse_zoom_text(text)
        if scale is None:
            self._show_status_message(f"Not a zoom level: {text.strip()}", 5000)
            return
        index = nearest_index(scale)
        self.canvas.set_zoom_index(index)
        # Compared as formatted text, not by tolerance: the list offers 1/32
        # as "3.12%", which a numeric check could call a snap to itself.
        typed, shown = self._format_zoom(scale), self._format_zoom(ZOOM_STEPS[index])
        if typed != shown:
            self._show_status_message(
                f"Zoom {typed} is not a step; showing {shown}.", 5000
            )

    # ------------------------------------------------------------------
    # Recent files
    # ------------------------------------------------------------------

    def _rebuild_recent_menu(self) -> None:
        """Repopulate from settings.

        Rebuilt on every open of the submenu rather than kept in sync by hand:
        the list is pruned of files that have disappeared, and disappearing is
        something that happens while the program is running, not only between
        runs.
        """
        self._recent_menu.clear()
        paths = self._settings.recent_files() if self._settings else []
        for path in paths:
            action = self._recent_menu.addAction(path.name)
            action.setStatusTip(str(path))
            action.triggered.connect(
                lambda _checked=False, target=path: self._open_recent_command(target)
            )
        if not paths:
            if self.recent_limit == 0:
                empty = self._recent_menu.addAction("Recent files are off")
                empty.setStatusTip(RECENT_FILES_OFF_TIP)
            else:
                empty = self._recent_menu.addAction("No recent files")
                empty.setStatusTip("Files you open are listed here.")
            empty.setEnabled(False)
        self._recent_menu.addSeparator()
        self._recent_menu.addAction(self._clear_recent_action)
        # The stored list, not `recent_files()`: entries hidden at limit 0 or
        # gone from disk are still there to clear.
        self._gate_clear_recent()
        self._recent_menu.setEnabled(True)

    def _gate_clear_recent(self) -> None:
        self._gate(
            "file-clear-recent",
            self._settings is not None and self._settings.has_stored_recent(),
            "There are no recent files to clear.",
            without_document=True,
        )

    def clear_recent_files(self) -> None:
        """File > Open Recent > Clear Recent Files. No confirmation: the list
        rebuilds itself as files are opened."""
        if self._settings is None:
            return
        self._settings.clear_recent()
        # Rebuilt now, not on the next open, so the item greys even when a key fired it.
        self._rebuild_recent_menu()
        self._show_status_message("Recent files cleared.", 3000)

    # ------------------------------------------------------------------
    # Document lifecycle
    # ------------------------------------------------------------------

    @property
    def _document(self) -> Document | None:
        """The active document, or `None` with an empty set.

        A property over `self._docset` rather than a plain field: every
        existing reader (about a hundred call sites) keeps working verbatim,
        because a set with zero-or-one documents behaves exactly like the
        two fields this replaces.
        """
        active = self._docset.active
        return None if active is None else active.document

    @_document.setter
    def _document(self, value: Document) -> None:
        """Write through to the active entry, or start a bare untitled entry.

        Mirrors `_path`'s write-through when there is already an active entry.
        Required because a handful of pre-existing tests
        (tests/test_geometry_menu.py's `_open()`, several in
        tests/test_operations_menu.py) assign `window._document = doc` directly
        to set up a document-bearing window without the full `_adopt_document`
        open flow (canvas wiring, title refresh) they don't need. Inserting a
        bare `OpenDocument` is what `_adopt_document` itself does minus that
        wiring.
        """
        active = self._docset.active
        if active is None:
            self._docset.insert(OpenDocument(document=value))
        else:
            active.document = value

    @property
    def _path(self) -> Path | None:
        active = self._docset.active
        return None if active is None else active.path

    @_path.setter
    def _path(self, value: Path | None) -> None:
        """Write through to the active entry.

        Required, not optional: `_write_to` assigns `self._path = path`
        after every successful save, and a read-only property here would
        turn every Save As into an `AttributeError`.
        """
        self._docset.active.path = value

    @property
    def document(self) -> Document | None:
        return self._document

    def _entry_is_dirty(self, entry: OpenDocument) -> bool:
        """`is_clean` alone, except the active entry also asks whether its
        tool is live.

        The same asymmetry `_StripCanvas._is_dirty` encodes: a tool can only
        be live on the document actually on screen, so every other entry's
        answer is `is_clean` alone. Shared by `_may_discard_entry`'s fast
        path and `closeEvent`'s loop gate so the two cannot drift apart.
        """
        dirty = not entry.document.history.is_clean
        if entry is self._docset.active:
            dirty = dirty or self.canvas.tool_is_live
        return dirty

    def _commit_pending_delay(self) -> None:
        """Land a frame delay still typed into the Layers panel as a recorded
        edit on the active document, or do nothing if the spin is untouched.

        The spin commits on `editingFinished`, which a save or close reached
        by shortcut, menu or the window's close box never fires, since focus
        stays in the spin. Every save calls this before it writes and every
        close before it reads whether a document is dirty, so the delay is
        both written and asked about. Only the active document can hold one:
        the panel shows no other.
        """
        self.layers_panel.commit_pending_delay()

    def _may_discard_entry(self, entry: OpenDocument | None) -> bool:
        """Whether the caller may go ahead and throw `entry` away.

        Policy only; the dialog itself lives in `prompts`. Named
        `_may_discard_entry` rather than `_confirm_discard_entry` so it
        cannot be mistaken for the `confirm_discard` preference: the two
        would otherwise differ by an underscore while meaning opposite kinds
        of thing.

        **Dirty means the history stack is unclean OR a tool is live.** A
        floating piece from Move or Paste has no history item, so a guard
        reading `is_clean` alone would see a clean document, skip the prompt,
        and drop that piece with nothing able to bring it back. Generalized
        from the single-document original with two adjustments: a live tool
        only counts against `entry` when `entry` actually is the active one
        (`_entry_is_dirty` carries that asymmetry), and the SAVE branch
        activates `entry` first, through `activate_document`, because
        `save_file` reads `self._document`/`self._path`, which are properties
        over the active entry - saving a non-active entry needs switching to
        it first. During `closeEvent` that activation and the loop's own
        activation there are the same act, not two: the loop activates each
        entry before prompting, so this activation finds it already active
        and no-ops.
        """
        if entry is None:
            return True
        is_active = entry is self._docset.active
        if not self.confirm_discard:
            # Turning the prompt off opts out of being *asked*. A floating
            # piece is still committed rather than cancelled, but this is no
            # way back: every caller now closes the document, and its history
            # goes with it. Guarded on `is_active` rather than called
            # unconditionally: a tool can only be live on the document
            # actually on screen, so committing here for a non-active `entry`
            # would land whatever the *active* document's tool is holding as
            # a side effect of closing an unrelated tab.
            if is_active:
                self.canvas.commit_tool()
            return True
        if not self._entry_is_dirty(entry):
            return True

        decision = prompts.confirm_discard(self, self._docset.display_name(entry))
        if decision is prompts.Decision.CANCEL:
            # Nothing has been mutated by this point, deliberately: a floating
            # piece is still floating, because Cancel means put me back.
            return False
        if decision is prompts.Decision.SAVE:
            # Activate first, through the one funnel: `save_file` reads
            # `self._document`/`self._path`, properties over the active
            # entry, so saving a non-active entry needs switching to it
            # first. Commit next, or the floating piece is not in the pixels
            # written - only reachable when `entry` was already active
            # (nothing else can hold a live tool), so this runs after the
            # activation above rather than being folded into it.
            self.activate_document(self._docset.index_of(entry))
            self.canvas.commit_tool()
            return self.save_file()
        return True

    def _may_quit_many(self) -> bool | None:
        """The one question a quit with two or more dirty documents asks
        before any per-document prompt.

        True when every dirty document is settled (all saved, or all
        discarded after the second confirmation), False to abort the quit,
        None to fall through to the per-document loop: Review Each, one or no
        dirty document, or the discard prompt turned off.

        **Save All stops at the first refusal**, unlike the Save All command,
        which carries on: here a refused save (a cancelled Save As or loss
        prompt) means the user still has a document to deal with, so quitting
        anyway would lose it. Each entry is activated before its save for the
        reason `_may_discard_entry` gives, and the commit lands a floating
        piece on the active one first.
        """
        if not self.confirm_discard:
            return None
        dirty = [entry for entry in self._docset if self._entry_is_dirty(entry)]
        if len(dirty) < 2:
            return None
        names = [self._docset.display_name(entry) for entry in dirty]
        choice = prompts.confirm_quit_many(self, names)
        if choice is prompts.QuitChoice.REVIEW:
            return None
        if choice is prompts.QuitChoice.DISCARD_ALL:
            return prompts.confirm_discard_all(self, len(dirty))
        if choice is prompts.QuitChoice.SAVE_ALL:
            for entry in dirty:
                self.activate_document(self._docset.index_of(entry))
                self.canvas.commit_tool()
                if not self.save_file():
                    return False
            return True
        return False

    def _may_discard(self) -> bool:
        """Thin wrapper over `_may_discard_entry` for the active entry, kept
        for the callers (and tests) that still want the old zero-argument
        form."""
        return self._may_discard_entry(self._docset.active)

    def _new_file_command(self) -> None:
        # No `_may_discard` guard: New is additive now, so nothing already
        # open is at risk of being thrown away.
        from daubed.ui.new_image_dialog import NewImageDialog
        from daubed.ui.settings import NewImageAnswer

        last = self._settings.last_new_image if self._settings is not None else None
        seed_size, seed_white = self.new_image_size, self.new_image_white_background
        indexed = False
        if last is not None and (self.new_image_skip_dialog or self.new_image_open_on_last):
            # Only a truecolour answer can be replayed: an indexed one needs a
            # palette, which is never stored, so it reopens the dialog pre-filled.
            if self.new_image_skip_dialog and not last.indexed:
                self.new_file(
                    Size(*last.size), palette=None,
                    white_background=last.white_background,
                )
                return
            seed_size, seed_white, indexed = last.size, last.white_background, last.indexed
        dialog = NewImageDialog(
            Size(*seed_size), seed_white, self._docset, self, indexed=indexed
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        size = dialog.result_size()
        palette = dialog.chosen_palette()
        white = dialog.white_background()
        # Not written back to Preferences: that is the seed this opened on, and
        # an answer given here is per-image, so it goes to the last-answer keys.
        if self._settings is not None:
            self._settings.last_new_image = NewImageAnswer(
                size=(size.w, size.h), white_background=white,
                indexed=palette is not None,
            )
        self.new_file(size, palette=palette, white_background=white)

    def _open_file_command(self) -> None:
        # No `_may_discard` guard, for the same reason: Open adds a document
        # rather than replacing one, so there is nothing left to ask about.
        self.open_file()

    def _open_recent_command(self, path) -> None:
        # No `_may_discard` guard, same reason as `_open_file_command`.
        self.load_path(path)

    def _close_file_command(self) -> None:
        # Routed through `close_document` on the active entry alone, not the
        # old `close_file()`, which unconditionally emptied the whole set -
        # correct when there was ever only one document, a silent
        # discard-everything with several open. `close_file()` stays live as
        # the empty-set helper `close_document` itself falls through to.
        index = self._docset.active_index
        if index is not None:
            self.close_document(index)

    def _next_document_command(self) -> None:
        self._cycle_document(1)

    def _previous_document_command(self) -> None:
        self._cycle_document(-1)

    def _first_document_command(self) -> None:
        self._activate_end_document(last=False)

    def _last_document_command(self) -> None:
        self._activate_end_document(last=True)

    def _activate_end_document(self, last: bool) -> None:
        """First/Last Image: the ends of the open set, which is the strip's
        order, through the one switching funnel. A collapsed group's members
        are still in the set, as they are for `Ctrl+Tab`. Already there is a
        silent no-op, since `activate_document` declines an active index."""
        count = len(self._docset)
        if count < 2:
            return
        self.activate_document(count - 1 if last else 0)

    def new_file(self, size=None, *, palette=None, white_background=None) -> None:
        """Create a blank document, adding it to the open set. Indexed when
        given a palette, truecolour otherwise.

        Additive, not replacing: whatever is already open stays open, and
        the new document becomes active. Still not an undoable edit:
        opening a file records nothing either, and this is the same kind of
        act.

        Every argument defaults to `None` meaning "read the preference", so
        this stays callable with no arguments at all. Dialog-free on purpose,
        the same split as `open_file`/`load_path` and
        `load_palette`/`load_palette_path`: `_new_file_command` owns the modal,
        and a modal nothing answers aborts the test process rather than
        failing a test.
        """
        if size is None:
            size = Size(*self.new_image_size)
        if white_background is None:
            white_background = self.new_image_white_background
        document = blank_document(
            size, white_background=white_background, palette=palette
        )
        kind = "indexed image" if palette is not None else "image"
        # Before adopting, so an edge-wrap note from `_adopt_document` outranks it.
        self._show_status_message(f"New {size.w}x{size.h} {kind}.", 4000)
        self._adopt_document(document, None, append=True)
        # After the status message, never before: `_report_warnings` writes to
        # the same status bar, so reporting first would be clobbered by it.
        self._report_warnings(document)

    def open_file(self) -> None:
        start_dir = str(self._path.parent) if self._path else os.getcwd()
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image", start_dir, OPEN_FILTER
        )
        if path:
            self.load_path(path)

    def _load_each(
        self, paths, *, report_errors: bool, ask_options: bool = True
    ) -> tuple[int, list[Path], list[Path]]:
        """Open every path in `paths`, returning `(opened, failed, skipped)`.
        A skipped path is one whose load-options prompt the user cancelled
        (an SVG's size, an `.art` file's tile): it is not
        a failure, so no reporter names it under "could not open".

        The one N-path open loop, shared by a group open, a multi-file drop,
        the queued file-open events and the command line, so all four report
        the same way rather than each inventing its own rule.

        **`report_errors` is a parameter, not a hardcoded `False`.** A batch
        must not pop a modal per bad file, and under the `offscreen` platform
        an unpatched one aborts the whole pytest process rather than failing a
        test. But a single dropped file that fails to load raises
        `QMessageBox.critical` today and a status message is easy to miss, so
        a caller handling one path passes `report_errors=True` to keep that.
        """
        opened = 0
        failed: list[Path] = []
        skipped: list[Path] = []
        for path in paths:
            outcome = self._open_path(
                path, report_errors=report_errors, ask_options=ask_options
            )
            if outcome == "opened":
                opened += 1
            elif outcome == "skipped":
                skipped.append(Path(path))
            else:
                failed.append(Path(path))
        return opened, failed, skipped

    def load_path(
        self, path, *, report_errors: bool = True, ask_options: bool = True
    ) -> bool:
        """Load `path`, adding it to the open set. Returns whether it worked.

        Separate from `open_file` so tests, and the command line, can open a
        file without driving a modal dialog.

        **By default, always opens a fresh copy, even when `path` is already
        open.** Deliberate, decided 2026-08-30: this method originally
        reactivated an already-open path through `DocumentSet.find_by_path`
        instead, to avoid two `Document`s backed by one file (a silent lost
        update, both saving to the same place with no UI able to explain it).
        The user's call was to accept that risk in exchange for being able to
        open several independent copies of the same file at once, for Open,
        Open Recent, a drop and the command line alike, since all of them
        funnel through here.

        **`reopen_activates_existing` is the way back.** With that preference
        on, a path already open switches to the open entry (the earliest, if
        several copies are open) instead of loading another, and the file is
        never read. A Build Engine `.art` file is the exception: its open
        entry holds one tile, so a reopen that shows the tile picker loads the
        chosen tile as a new entry, and only one that asks nothing switches.
        A switch still returns `True`: the caller asked for the file to be
        open and it is. The consequence is that a batch through
        `_load_each` counts a reactivation as opened even though it added no
        entry. The preference governs opening only; a Save As can still land
        on a path another open entry holds.

        **`report_errors=False` suppresses the modal on a failed load.**
        `open_group` passes it, and needs to: opening a group of forty files
        with five bad ones would otherwise pop five separate `QMessageBox`es
        in a row, and under the `offscreen` platform an unpatched one aborts
        the whole pytest process rather than merely failing a test (nothing
        in `prompts.py` guards `QMessageBox.critical`, so `conftest.py` has
        no fixture that would catch it). `open_group` aggregates every
        failure into the one status message it reports itself instead.

        **`ask_options=False` opens without a prompt**, separately from
        `report_errors` because `open_group` suppresses the modal yet still
        wants an SVG's size asked. A cancelled prompt returns False with no
        report; `_load_each` tells it apart from a failure.
        """
        return (
            self._open_path(path, report_errors=report_errors, ask_options=ask_options)
            == "opened"
        )

    def _open_path(self, path, *, report_errors: bool, ask_options: bool) -> str:
        """`load_path`'s body: "opened", "failed" or "skipped" (a cancelled
        load-options prompt)."""
        path = Path(path)

        options: dict | None = None
        asked = False
        if self.reopen_activates_existing:
            already_open = self._docset.find_by_path(path)
            if already_open is not None:
                # The open entry holds one tile of an `.art` file, so ask
                # which tile first, and switch only if that asked nothing.
                if _opens_one_tile(path):
                    options = self._load_options_for(path, ask=ask_options)
                    asked = True
                if not asked or options == {}:
                    self._switch_to_open_entry(already_open)
                    return "opened"

        if not asked:
            options = self._load_options_for(path, ask=ask_options)
        if options is None:
            session_log.log(f"Open skipped: {path} (load-options prompt cancelled)")
            return "skipped"
        # The trace's op opens after the load-options prompt and closes before
        # any later prompt, so time spent answering one is never in it.
        with contextlib.ExitStack() as traced:
            traced.enter_context(perf_trace.op("open"))
            return self._load_and_adopt(path, options, traced, report_errors=report_errors)

    def _load_and_adopt(
        self, path: Path, options: dict, traced: contextlib.ExitStack, *, report_errors: bool
    ) -> str:
        """`_open_path` after its load-options prompt. `traced` holds the
        trace's open op, closed before a prompt."""
        try:
            with perf_trace.inner_phase("load"):
                document = formats.load_any(path, **options)
        except Exception as exc:
            # Deliberately broad: a malformed file can fail in the codec, in
            # zlib, or in numpy, and every one of those is the same thing to a
            # user: this file did not open. Letting it propagate would take
            # down the window over a bad file.
            traced.close()
            session_log.error(f"Open failed: {path} ({type(exc).__name__}: {exc})")
            if report_errors:
                QMessageBox.critical(
                    self,
                    "Could not open file",
                    f"{path.name}\n\n{type(exc).__name__}: {exc}",
                )
            return "failed"

        session_log.log(f"Opened {path}")
        if perf_trace.is_enabled():
            size = document.size
            perf_trace.note(f"{formats.format_name_for(path)} {size.w}x{size.h}")

        # A Doom lump codec hands back a document on a placeholder grey ramp,
        # since a lump stores no colours of its own: offer a real palette
        # before anything else looks at the document. `attached` is trivially
        # True for every other format, so the truecolour logic below stays
        # uniform rather than growing a second lump-only branch.
        needs_attach = getattr(formats.codec_for(path), "NEEDS_PALETTE_ATTACH", False)
        if needs_attach:
            # A palette prompt follows, so such an open traces its load alone.
            traced.close()
        attached = self._attach_lump_palette(document, path) if needs_attach else True

        # Converted here, before the document reaches the canvas or a panel, so
        # nothing ever sees the indexed state it is about to leave. The history
        # is cleared after it: opening is not an edit, so the document starts
        # clean with nothing to undo, and a Ctrl+Z cannot silently turn it back
        # into an indexed image. Convert to Indexed is the way back. Cleared
        # rather than dropping the top item, because a lump's Load Palette sits
        # beneath it and would undo a grey ramp onto a truecolour document.
        #
        # **A native document takes a second preference, defaulting off.** The
        # two files are not the same kind of thing: an imported image has no
        # recorded editing mode, so picking one for it is the only option,
        # while a `.daub` was saved in a mode its author chose. Converting one
        # on open means the next save writes `rgba8` over that, and where the
        # palette holds duplicate colours the way back is a first-match-wins
        # colour lookup, so the file stops storing the indices it stored
        # before. Opt-in rather than assumed, and separately from the parent so
        # the common "truecolour for imports" setting does not quietly carry
        # this with it.
        #
        # A lump still on its placeholder ramp is excluded outright: the
        # pixels are indices whose colours are not yet known, so there is
        # nothing meaningful to convert them to.
        converted = (
            self.open_indexed_as_truecolour
            and document.kind is PixelKind.INDEX8
            and not (needs_attach and not attached)
            and (
                not formats.is_native(path)
                or self.open_indexed_native_as_truecolour
            )
        )
        with perf_trace.inner_phase("convert"):
            if converted:
                commands.convert_to_rgba(document, restore_on_save=True)
                document.history.clear()
            # After the truecolour conversion, so an indexed file it just
            # converted still counts as indexed by its remembered palette.
            self._apply_tagged_profile_preference(document, native=formats.is_native(path))

        with perf_trace.inner_phase("build"):
            self._adopt_document(document, path, append=True)
        if converted:
            self._show_status_message(
                "Opened as truecolour; " + WRITEBACK_ARMED_NOTE, 8000
            )
        elif needs_attach and not attached:
            self._show_status_message(
                "Opened on a placeholder grey ramp; use Image > Palette > "
                "Load Palette to attach real colours.",
                8000,
            )
        # After the note, so a real fidelity warning outranks it rather than
        # being outranked by it.
        self._report_warnings(document)
        return "opened"

    def _apply_tagged_profile_preference(self, document: Document, *, native: bool) -> None:
        """Under the "convert" preference, convert a just-loaded truecolour
        document tagged with a convertible non-sRGB profile to sRGB, and
        clear the history after it, as the open-as-truecolour conversion
        does: opening is not an edit, so the document opens clean.

        **An indexed document is never converted here**, nor one opened as
        truecolour from an indexed file (it carries a `former_palette`): a
        palette's numbers are the asset, and rewriting them because a file
        was opened is a silent rewrite. Nor is a .daub document, whose tag
        its author saved deliberately. Their warning names the command instead.
        A tag Convert to sRGB cannot act on (unreadable, gamma or primaries
        alone) keeps its load warning and its numbers.

        The open half only: an import decides against the destination's tag
        instead (`importing.profile_on_import`, called from `_import_sources`).
        """
        if self.open_tagged_profile != "convert":
            return
        profile = document.color_profile
        if color_profile.convert_unavailable(profile) is not None:
            return
        said = color_profile.load_warning(profile)
        indexed = document.kind is not PixelKind.RGBA8 or document.former_palette is not None
        if indexed or native:
            instead = (
                color_profile.INDEXED_NOT_CONVERTED_WARNING
                if indexed
                else color_profile.NATIVE_NOT_CONVERTED_WARNING
            )
            document.warnings[:] = [w for w in document.warnings if w != said]
            document.warnings.append(instead.format(description=profile.description))
            return
        commands.convert_to_srgb(document)
        document.history.clear()
        document.warnings.append(
            color_profile.CONVERTED_ON_OPEN_WARNING.format(description=profile.description)
        )

    def _attach_lump_palette(self, document: Document, path: Path) -> bool:
        """Offer a real palette for `document`, a just-decoded Doom lump still
        on its placeholder grey ramp. Returns whether one got attached;
        `document` stays on the ramp, still a valid indexed document, when it
        was not.

        **Takes block 0 always, with no `LoadPaletteDialog` chooser.** That
        dialog's consequence text is written for a plain attach, and against
        the alpha-preserving merge below it would misreport the picture's
        reserved transparent index as becoming opaque, when the merge keeps
        it transparent on purpose. A file with several blocks is reachable
        afterward through the ordinary Image > Palette > Load Palette, where
        the dialog's wording is accurate again.
        """
        chosen = self._choose_lump_palette(f"Palette for {path.name}", path.parent)
        if chosen is None:
            return False
        merged = document.palette.with_rgb_from(chosen)
        commands.set_palette(document, merged, description="Load Palette")
        document.history.mark_clean()
        return True

    def _choose_lump_palette(self, title: str, start_dir: Path) -> Palette | None:
        """Ask for a palette file and read its block 0, or None when the
        dialog was cancelled or the file could not be read (after saying so).
        Shared by opening a lump and importing one into a truecolour image."""
        chosen_path, _ = QFileDialog.getOpenFileName(
            self, title, str(start_dir), PALETTE_OPEN_FILTER
        )
        if not chosen_path:
            return None
        try:
            palette_set = palette_io.read_palettes(chosen_path)
        except (palette_io.PaletteReadError, OSError) as exc:
            QMessageBox.critical(
                self,
                "Could not read palette",
                f"{Path(chosen_path).name}\n\n{exc}",
            )
            return None
        return palette_set.palettes[0]

    def _adopt_document(
        self, document: Document, path: Path | None, *, append: bool = False,
        name_hint: str | None = None,
    ) -> None:
        """Make `document` the window's active one, at `path` (or untitled).

        Shared by `load_path` and `new_file`, both of which pass
        `append=True`: New, Open and Open Recent are additive now, so
        nothing already open is cleared. `append=False` (the default) keeps
        the old replace behaviour; no production call site uses it since
        opening became additive, but it stays live for tests that build a `Document`
        directly and hand it straight to this method, bypassing the open
        flow entirely.

        **`self.canvas.commit_tool()` runs first, before anything else.**
        The AGENTS.md `is_live` rule: `canvas.set_document` below cancels a
        live tool unconditionally, and a floating piece has no history item
        behind it to bring it back with. Every caller used to get this for
        free, because `_may_discard` ran before `_adopt_document` and either
        committed the tool or got the user's explicit consent to lose it.
        The additive callers no longer call `_may_discard` at all, so this
        method has to guarantee it itself rather than trust the caller.
        Cheap even when nothing needs it: `commit_tool` no-ops with no live
        tool.

        **`canvas.set_document` before `self._document` is reassigned, not
        after.** `canvas.set_document` cancels any live tool first, and that
        cancel resolves its target through this window's own `_document`, so
        if the swap happened first, a live Move's restore would run against
        the *incoming* document (or find no matching layer at all) rather
        than the outgoing one whose erased hole it exists to put back. Found
        by reproducing it directly, not by inspection alone.
        """
        self.canvas.commit_tool()
        self.canvas.set_document(document, actual_size=self.open_zoom_mode == "actual")
        # Only on arrival: a document switch leaves Frame View as it was.
        if is_animation(document):
            self._frame_view_action.setChecked(True)
        if not append:
            self._docset.clear()
        entry = OpenDocument(document=document, path=path, name_hint=name_hint)
        self._docset.insert(entry)
        # An open is a switch onto an unselected image, so the extras go.
        self._docset.select_only(entry.uid)
        # Its own lines and lattice anchor, at their defaults, not the outgoing image's.
        self.canvas.set_symmetry(
            replace(self.canvas.symmetry, axes=entry.mirror_axes, anchor=entry.lattice_anchor)
        )
        self._hand_out_document(document)
        # The same tool resync a document switch runs (`_rebind_canvas_to`
        # reaches it through `_after_history_change`), so opening a file is not
        # the one swap that skips it: a Clone Stamp source set on the outgoing
        # image is dropped here, not left to reappear on returning to it.
        self._sync_selection()
        # **Only here**, never inside `PalettePanel.set_document` itself: the
        # other three call sites that re-hand this same document to the
        # panels (post-edit, undo/redo) must not silently wipe a per-image
        # sort override on every recolour. A genuinely new document is what
        # gets to override it back.
        self.palette_panel.set_sort_mode(self._stored_palette_sort_mode())
        if path is not None:
            if self._settings is not None:
                self._settings.note_recent(path)
            self._rebuild_recent_menu()
        self._refresh_title()
        # **A different image is under the pointer now, so the position the
        # colour readout remembers describes nothing.** The refresh's own
        # bounds check would catch a coordinate the new document is too small
        # to hold, but not an in-range one, and that is the worse case: it
        # reads a real pixel the pointer is not over and puts coordinates
        # beside it to match. It self-heals on the first mouse move, which is
        # exactly why it would never be noticed.
        self._cursor_pixel = None
        self._cursor_on_copy = False
        self._update_readouts()
        self._update_document_actions()
        # The editor stays open across a file swap rather than being closed by
        # one: it holds no document, so re-reading is all it needs, and a
        # panel that vanishes when you open a second file is the more
        # surprising of the two.
        self._sync_offsets_dialog()
        self._sync_image_stats_dialog()
        self._sync_sprite_check()
        self._note_edge_wrap()

    def activate_document(self, index: int) -> None:
        """Make the entry at `index` the active document. The one funnel.

        A click on the strip and `Ctrl+Tab` both have to route through here
        so the two cannot disagree about an edge, so
        this is the only place that is allowed to move `self._docset`'s
        active index once more than one document is open. The order below
        is safety-critical and mirrors `_adopt_document`'s own reasoning for
        why `commit_tool` and `canvas.set_document` are sequenced the way
        they are.

        A no-op if `index` is already active, the same guard the entry this
        method replaces used to make: without it, calling this on the entry
        already showing would still rebind the canvas below and reset the
        view to a fresh `largest_fitting` fit, discarding whatever zoom and
        scroll the user was looking at for no reason.
        """
        if index == self._docset.active_index:
            return

        # 0. A strip edit still in its settle delay lands on the outgoing
        # document now: the rebind below ends the re-tune window and drops it.
        self._flush_pending_rerun()

        # 1. Land whatever the outgoing document's tool is holding before
        # `canvas.set_document` below cancels it. `cancel_stroke` destroys a
        # live tool's floating content with no history item able to recover
        # it; committing first lands it as a real undo item instead.
        self.canvas.commit_tool()

        # 2. Save the outgoing entry's zoom and scroll off the canvas,
        # before anything else moves.
        self._remember_document_view(self._docset.active)

        # 3. Render the outgoing thumbnail now, from the compositor about to
        # be dropped, while the outgoing entry is still `self._docset.active`
        # (`document_strip.refresh` caches a thumbnail only for the active
        # entry) and while `self.canvas.compositor` is still the outgoing
        # one (the rebind below drops it).
        self._refresh_strip()

        # 4. Rebind the canvas, still before the active index moves, so the
        # internal `cancel_stroke` (a no-op after step 1) resolves against
        # the outgoing document if it resolves against anything.
        incoming = self._docset[index]
        self.canvas.set_document(incoming.document)

        # 5. Switching onto an image outside the strip's selection collapses
        # it to that image; onto a member keeps it. A sandwich that switches
        # only to come back keeps it either way.
        kept = any(entry is incoming for entry in self._docset.selection())
        self._docset.activate(index)
        if not kept and self._entry_sandwich_depth == 0:
            self._docset.select_only(incoming.uid)

        # 6-7, and the colour-sample clear: the half of the switch that has
        # nothing to do with what was switched away from, split into its own
        # method so `close_document` can reuse it. See that method's
        # docstring for why it cannot just call `activate_document` itself.
        self._rebind_canvas_to(incoming)
        # After the rebind, whose refresh logs the outgoing tool's commit.
        # A sandwich's switch is the program's, not the user's, so it is not logged.
        if self._entry_sandwich_depth == 0:
            session_log.log_state("doc", f"Switched to {self._docset.display_name(incoming)}")

    def _remember_document_view(self, entry: OpenDocument) -> None:
        entry.zoom_index = self.canvas.zoom_index
        hbar, vbar = self.canvas.horizontalScrollBar(), self.canvas.verticalScrollBar()
        entry.scroll = (hbar.value(), vbar.value())
        entry.scroll_aspect = self.canvas.pixel_aspect

    def _rebind_canvas_to(self, incoming: OpenDocument) -> None:
        """Steps 6 and 7 of `activate_document`: everything about *arriving*
        at `incoming`, none of it about whatever was left behind.

        Preconditions this does not check: `self.canvas` is already showing
        `incoming.document` (step 4) and `self._docset`'s active index
        already names it (step 5) - both true by the time `activate_document`
        reaches here, and both already true by the time `close_document`
        calls this, because `DocumentSet.remove_at` moves the active index to
        the entry that slides into a closed active entry's place as part of
        removing it.
        """
        # A different image is under the pointer now, so the position the
        # colour readout remembers describes nothing (the same reasoning
        # `_adopt_document` states for itself) - cleared before the refresh
        # sweep below reads it. Composed from `_after_history_change`, not
        # copied: every refresh it already runs after a history change is
        # exactly what a document switch needs too, so calling it here is
        # the one implementation rather than a second that could drift, per
        # `_hand_out_document`'s own docstring warning. The zoom and scroll
        # restore are the only additions, run after it: `_zoom_to`
        # (inside `set_zoom_index`) moves the scrollbars itself as part of
        # anchoring the zoom, so setting the saved values has to come last to
        # be the ones that stick.
        self._cursor_pixel = None
        self._cursor_on_copy = False
        # Before the refresh sweep, so the hover outline's twins and a tool
        # resync already see this image's own mirror lines and lattice anchor.
        self.canvas.set_symmetry(
            replace(
                self.canvas.symmetry, axes=incoming.mirror_axes, anchor=incoming.lattice_anchor
            )
        )
        self._after_history_change()
        if incoming.zoom_index is not None:
            self.canvas.set_zoom_index(incoming.zoom_index)
        if incoming.scroll is not None:
            hbar, vbar = self.canvas.horizontalScrollBar(), self.canvas.verticalScrollBar()
            horizontal, vertical = incoming.scroll
            saved = incoming.scroll_aspect
            current = self.canvas.pixel_aspect
            if saved is not None and saved != current:
                # Changed since: keep the image pixel under the viewport centre,
                # each axis rescaled by how much its own stretch moved.
                (saved_x, saved_y), (now_x, now_y) = axis_factors(saved), axis_factors(current)
                half_w = self.canvas.viewport().width() / 2
                half_h = self.canvas.viewport().height() / 2
                horizontal = round((horizontal + half_w) * float(now_x / saved_x) - half_w)
                vertical = round((vertical + half_h) * float(now_y / saved_y) - half_h)
            hbar.setValue(horizontal)
            vbar.setValue(vertical)

        # Redundant with `_update_readouts` inside `_after_history_change`
        # above (it already clears this as its first line), kept explicit
        # as its own step because a stale sample from the outgoing document
        # must never survive a switch even if that method's own clearing
        # ever moves.
        self._colour_sample = None

    def _cycle_document(self, delta: int) -> None:
        """`Ctrl+Tab` / `Ctrl+Shift+Tab`: move to the next or previous open
        document, wrapping, through the one switching funnel.

        `DocumentSet.cycle` decides the wrapped target index (and is already
        a no-op below two documents), but it moves `_active_index` directly
        with none of `activate_document`'s bookkeeping: no `commit_tool`, no
        saved zoom/scroll, no canvas rebind, no thumbnail render. Calling
        both in sequence would move the active index twice. So the target is
        read off `cycle`, the index is put back where it started with the
        public `activate`, and `activate_document` alone performs the actual
        switch.
        """
        start = self._docset.active_index
        self._docset.cycle(delta)
        target = self._docset.active_index
        if target == start:
            return
        self._docset.activate(start)
        self.activate_document(target)

    def _switch_to_open_entry(self, entry: OpenDocument) -> None:
        """Make an already-open entry active, via the one switching funnel.

        `load_path`'s answer to finding `entry.path` already in the set -
        the only "switch by entry" caller, so it converts to
        `activate_document`'s index-based signature here rather than every
        caller doing so itself. Reached only while the
        `reopen_activates_existing` preference is on.

        **The recent-files bump stays here, not in `activate_document`.**
        `load_path` is an *open* action even when it resolves to reusing an
        existing entry, so it earns a recency bump the way every other open
        path does. A bare switch (a future click or `Ctrl+Tab`) is not an
        open, and the funnel must not reorder the recent-files menu on every
        cycle through an already-open tab. Skipped, as before, when `entry`
        was already the active one and `activate_document` is a no-op:
        re-invoking Open Recent on the file already on screen changes
        nothing, so nothing needs bumping.
        """
        index = self._docset.index_of(entry)
        already_active = index == self._docset.active_index
        self.activate_document(index)
        if already_active:
            return
        if entry.path is not None:
            if self._settings is not None:
                self._settings.note_recent(entry.path)
            self._rebuild_recent_menu()

    def close_document(self, index: int) -> None:
        """Close the entry at `index`. Per plan section 5(a).

        Refused (`CANCEL`) leaves everything untouched. Otherwise the actual
        teardown is `_close_entries_unasked`'s: this is now just the guard in
        front of it, the split Close Group needed so it could ask its own
        question once for a whole group rather than routing through this
        method's own per-entry prompt.
        """
        entry = self._docset[index]
        if entry is self._docset.active:
            self._flush_pending_rerun()
            self._commit_pending_delay()
        if not self._may_discard_entry(entry):
            return
        closed_name = entry.path if entry.path is not None else self._docset.display_name(entry)
        session_log.log(f"Closed {closed_name}")
        self._close_entries_unasked({entry.uid})

    def _close_entries_unasked(self, uids: set[int]) -> None:
        """Tear down every entry in `uids`, with no prompt of its own.

        The shared teardown `close_document` and `close_group` both reduce
        to, once each has settled (however it settles it) that every entry
        named may be discarded. `uids`, never entries: `OpenDocument` is
        unhashable (`@dataclass`'s default `eq=True` sets `__hash__ = None`),
        measured directly, so a set of entries cannot exist to begin with.

        **Descending index order.** `DocumentSet.remove_at` shifts every
        later index down by one as it removes, so a forward-iterating loop
        walking indices gathered up front skips an entry every time it
        removes one ahead of where the loop still has to reach.

        **The active `uid` is read before anything is removed, not the active
        *index*.** An index the removals below are about to invalidate would
        have to be re-read anyway, and `uid` survives every removal that does
        not touch it, so there is nothing to re-read it against.

        **One compositor rebind, not up to `len(uids)` of them.** Every cache
        entry is dropped before the single rebind at the end, which is what
        keeps the two deterministic-teardown rules `close_document` used to
        state for itself true here too: the thumbnail cache never outlives
        the entry it belongs to by even one refresh cycle, and at most one
        `DocumentCompositor` is built no matter how many entries close.
        """
        active_uid = self._docset.active.uid if self._docset.active else None
        if active_uid in uids:
            # The tool's context must still point at the outgoing document.
            self.canvas.cancel_stroke()
        closing_indices = sorted(
            (index for index, entry in enumerate(self._docset) if entry.uid in uids),
            reverse=True,
        )
        for index in closing_indices:
            entry = self._docset[index]
            self._docset.remove_at(index)
            self._edit_logger.forget(entry.uid)
            self._warnings_logged.pop(entry.uid, None)
            # Deterministic-teardown rule 2: drop the cache entry by uid
            # before any compositor rebind below, not the lazy prune the
            # next `refresh` would do anyway.
            self.document_strip.discard(entry.uid)

        if len(self._docset) == 0:
            # Deterministic-teardown rule 1: the compositor is torn down by
            # rebinding through `canvas.set_document`, never by merely
            # removing every entry from the set, and `close_file` already is
            # exactly that rebind for the empty case.
            self.close_file()
        elif active_uid in uids:
            # The active entry was among those closed: `remove_at` has
            # already moved `self._docset`'s active index to whatever slides
            # into its place (its own documented behaviour), so the canvas
            # rebind and `_rebind_canvas_to` finish the switch the same way
            # `close_document` used to for a single entry.
            incoming = self._docset.active
            self.canvas.set_document(incoming.document)
            self._rebind_canvas_to(incoming)
        else:
            # Nothing closed was active, so the canvas and the active
            # document are untouched; only the strip needs to repaint
            # without the entries the cache deletes above just dropped.
            self._refresh_strip()
            # Fewer documents can still change what is enabled (Next and
            # Previous Document), and this reaches the addon change feed.
            self._update_document_actions()
            # The offsets editor may be showing one of them as its reference.
            self._sync_offsets_dialog()

    def save_file(self) -> bool:
        """Write the document back to the file it came from.

        With no path, this falls through to Save As rather than refusing. A
        document opened from a read-only format (DDS today) has a path but no
        save target either: `is_writable` catches that so Ctrl+S on one opens
        Save As instead of failing with a message about a format the user did
        not choose to save as.
        """
        if self._document is None:
            return False
        if self._path is None or not formats.is_writable(self._path):
            return self.save_file_as()
        return self._write_to(self._path)

    def save_file_as(self, *, avoid_paths: set[Path] | None = None) -> bool:
        """Write the document to a name the user picks.

        Qt's own dialog rather than a desktop portal: the portal returns a
        handle the atomic write cannot use, and atomicity is the property this
        program is least willing to trade. The dialog opens on the format of
        the document's own path, so the proposed name and the filter agree.
        """
        if self._document is None:
            return False
        entry = self._docset.active
        format_path = proposal = entry.path
        if proposal is None and entry.name_hint:
            format_path = Path.cwd() / f"{entry.name_hint}.png"
            # The generated name often matches its source, so never prefill an occupied path.
            if not os.path.lexists(format_path) and self._docset.find_by_path(format_path) is None:
                proposal = format_path
        start = str(proposal) if proposal is not None else os.getcwd()
        path, selected = ask_save_image_path(
            self, "Save image", start, SAVE_FILTER,
            formats.save_filter_for(format_path),
            keep_name=proposal is not None and formats.is_writable(proposal),
        )
        if not path:
            return False
        # A name typed without an extension takes the one the chosen filter
        # names, rather than being saved with no extension and then refused by
        # the codec lookup as a format the program does not handle.
        target = formats.ensure_extension(path, selected)
        if avoid_paths and target.resolve() in avoid_paths:
            self._refuse_bulk_close_overwrite(target)
            return False
        # The dialog only checked the name as typed, so it never asked.
        if target != Path(path) and target.exists():
            if not prompts.confirm_overwrite(self, target):
                return False
        return self._write_to(target)

    @_holds_addon_feed
    def save_all(self) -> None:
        """Write every dirty open document back to its file, in strip order.

        **Commit once, up front, before the dirty set is even read.**
        `activate_document` is a no-op on the entry already active, so it
        never reaches that entry's own `commit_tool`; a per-entry commit
        inside the loop below would write the active document's pixels
        without a floating Move/Paste piece still on top of them, then
        `mark_clean()` it and report it saved. Committing first makes the
        piece a real history item, which is what `_entry_is_dirty` already
        needs to answer true for it.

        **Then ask, once, before anything is written.** The confirmation
        lists exactly the documents the loop would save, so it has to come
        after the commit and the dirty set; with nothing dirty there is
        nothing to confirm and no prompt. Cancel writes nothing. The only
        caller is the user's own Save All command: the quit and close-group
        prompts save through `save_file` themselves, after asking their own
        question, so they never reach this second one.

        **A refusal does not stop the run.** `save_file()` returning `False`
        covers three different cases (a loss prompt cancelled, a Save As
        dialog cancelled, a write that already reported its own failure), and
        none of them says anything about the *other* open documents. Unlike
        `closeEvent`'s per-file quit prompt, where Cancel aborts one
        indivisible act, each document saved here is independent, so the loop
        keeps going and the summary counts what actually landed.

        An untitled dirty entry has no path, so `save_file` falls through to
        `save_file_as` and pops its own dialog; activating the entry first is
        what makes that dialog name the document the window is showing rather
        than one it is not. A Save As reached this way could still land on a
        path another open entry already holds, the same pre-existing
        `find_by_path` risk closing a tab can hit, and this does not close it.
        """
        if self._document is None:
            return
        self.canvas.commit_tool()
        self._flush_pending_rerun()
        self._commit_pending_delay()
        original = self._docset.active
        dirty = [entry for entry in self._docset if self._entry_is_dirty(entry)]
        if dirty and not self._confirm_save_all(dirty):
            session_log.log("Save All: cancelled")
            self._show_status_message("Save All cancelled, nothing saved")
            return

        saved = 0
        warned = 0
        with self._entry_sandwich():
            for entry in dirty:
                self.activate_document(self._docset.index_of(entry))
                before = list(self._document.warnings)
                if self.save_file():
                    saved += 1
                    if _warnings_said_by_save(before, self._document.warnings):
                        warned += 1

            self.activate_document(self._docset.index_of(original))
        session_log.log(f"Save All: {saved} of {len(dirty)} written")
        self._show_status_message(self._save_all_summary(saved, len(dirty), warned))

    def _confirm_save_all(self, dirty: list[OpenDocument]) -> bool:
        """Ask once before Save All writes, naming each document as the strip
        does. One that `save_file` would send to Save As (no path, or a format
        that cannot be written) is marked, since Save All will stop to ask
        where it goes."""
        items = [
            (
                self._docset.display_name(entry),
                entry.path is None or not formats.is_writable(entry.path),
            )
            for entry in dirty
        ]
        return prompts.confirm_save_all(self, items)

    @staticmethod
    def _save_all_summary(saved: int, total: int, warned: int) -> str:
        """The one status message Save All reports, composed rather than
        picked from a table of four fixed strings, so a fifth combination
        (a refusal alongside a warning) says something true too instead of
        falling through to whichever of the four looked closest."""
        if total == 0:
            return "Nothing to save"
        image = "image" if total == 1 else "images"
        if saved == total:
            message = f"Saved {saved} {image}"
        else:
            message = f"Saved {saved} of {total} {image}"
        if warned:
            noun = "warning" if warned == 1 else "warnings"
            article = "a " if warned == 1 else ""
            message += f", {warned} with {article}{noun}"
        return message

    @_holds_addon_feed
    def save_batch_as(self) -> None:
        """Write several open images at once, each named from one pattern.

        Save As semantics, one image at a time: every written entry moves to
        its new path, is marked clean, keeps its group and lands in Open
        Recent. **Commit up front**, as `save_all` does: the check pass below
        never activates an entry, so nothing else would land a floating
        piece on the active image before its file is written.

        **Everything is asked before anything is written**: the dialog
        (whose preview blocks every target another open image or group
        member owns, so no write can replace a file a later row still
        names), one replace-existing box, then refusals and one loss prompt
        per format family, all read from `entry.document` without activating
        it. A failure mid-batch does not stop the rest; the run ends with
        one summary.
        """
        if self._document is None:
            return
        self.canvas.commit_tool()
        self._flush_pending_rerun()
        self._commit_pending_delay()
        original = self._docset.active
        hidden = self._hidden_entry_uids()
        visible = [entry for entry in self._docset if entry.uid not in hidden]
        selected = [entry for entry in self._docset.selection() if entry.uid not in hidden]
        if len(selected) < 2:
            selected = []
        by_uid = {entry.uid: entry for entry in visible}

        def key(path) -> str:
            return name_pattern.path_key(Path(path).resolve())

        def row_for(entry: OpenDocument) -> BatchRow:
            path = entry.path
            label = self._docset.display_name(entry)
            stem = Path(path).stem if path is not None else entry.name_hint or label
            # The suffix as spelled, so `{name}` over `X.PNG` is still in place.
            own_ext = (
                Path(path).suffix
                if path is not None and formats.is_writable(path)
                else ".png"
            )
            current = str(Path(path).resolve()) if path is not None else None
            return BatchRow(BatchSource(label, stem, current), own_ext, entry.uid)

        def folder_facts(text: str) -> FolderListing:
            folder = Path(text or os.getcwd()).expanduser().resolve()
            if not folder.is_dir():
                return FolderListing(folder, problem=f"There is no folder {folder}")
            try:
                children = list(folder.iterdir())
            except OSError as exc:
                return FolderListing(folder, problem=f"Cannot read {folder}: {exc.strerror}")
            links = {
                child.name: str(child.resolve()) for child in children if child.is_symlink()
            }
            return FolderListing(folder, {child.name for child in children}, links)

        first_path = next(
            (entry.path for entry in (selected or visible) if entry.path is not None), None
        )
        folder = str(Path(first_path).resolve().parent) if first_path else os.getcwd()
        stored = (
            self._settings.batch_save_fields
            if self._settings is not None
            else BatchSaveFields()
        )
        dialog = BatchSaveDialog(
            [row_for(entry) for entry in selected],
            [row_for(entry) for entry in visible],
            fields=stored,
            folder=folder,
            folder_facts=folder_facts,
            other_entry_paths={
                key(entry.path) for entry in self._docset if entry.path is not None
            },
            group_member_paths={
                key(path) for group in self.document_groups for path in group.paths
            },
            parent=self,
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        if self._settings is not None:
            self._settings.batch_save_fields = dialog.fields()
        plan = dialog.plan()
        if not plan.ok:
            return
        pairs = [
            (by_uid[row.uid], planned)
            for row, planned in zip(dialog.rows(), plan.rows)
        ]

        replacing = [planned.target.name for _, planned in pairs if planned.replaces]
        if replacing and not prompts.confirm_replace_many(self, replacing):
            session_log.log("Save Batch As: cancelled")
            self._show_status_message("Save Batch As cancelled, nothing saved")
            return

        problems: list[str] = []
        survivors = []
        for entry, planned in pairs:
            refused = _save_refusal_message(entry.document, planned.target)
            if refused is None:
                survivors.append((entry, planned))
            else:
                session_log.warning(
                    f"Save refused: {planned.target} ({' '.join(refused.split())})"
                )
                problems.append(f"{planned.target.name}: {' '.join(refused.split())}")
        options = self._confirm_batch_losses(survivors)
        if options is None:
            session_log.log("Save Batch As: cancelled")
            self._show_status_message("Save Batch As cancelled, nothing saved")
            return

        saved = 0
        warned = 0
        with self._entry_sandwich():
            for entry, planned in survivors:
                self.activate_document(self._docset.index_of(entry))
                result = self._write_entry_to(
                    planned.target, options.get(entry.uid, {}), report=False
                )
                if result.error is None:
                    saved += 1
                    warned += bool(result.warnings)
                else:
                    problems.append(" ".join(result.error.split()))
            self.activate_document(self._docset.index_of(original))
        total = len(pairs)
        session_log.log(f"Save Batch As: {saved} of {total} written")
        summary = self._save_all_summary(saved, total, warned)
        self._show_status_message(summary)
        if problems:
            prompts.show_batch_problems(
                self, summary + ". Not saved:\n\n" + "\n".join(problems)
            )

    def _confirm_batch_losses(self, rows) -> dict[int, dict] | None:
        """Ask once per format family what the batch `rows` will lose, and
        return each entry's codec options by uid, or `None` on Cancel.

        JPEG and AVIF each get one quality dialog and WebP one lossless and
        quality dialog, each answer applied to every row of that family;
        every other row with losses shares one "Save anyway?" box. Images
        that lose the same things are listed together under one body.
        """
        families: dict[str, list] = {"jpeg": [], "avif": [], "webp": [], "other": []}
        options: dict[int, dict] = {}
        for entry, planned in rows:
            target = planned.target
            document = entry.document
            if formats.extension_of(target) in webp_doc.EXTENSIONS:
                animate = webp_doc.saves_animated(document)
                body = save_losses_body(document, target, animate)
                families["webp"].append((entry, target, body, animate))
                options[entry.uid] = {}
                continue
            codec = formats.codec_for(target)
            family = {jpeg_doc: "jpeg", avif_doc: "avif"}.get(codec, "other")
            body = save_losses_body(document, target)
            families[family].append((entry, target, body, None))
            options[entry.uid] = {}

        def message(members) -> str:
            sections: dict[str, dict[str, list[str]]] = {}
            for _, target, body, _ in members:
                if body is None:
                    continue
                groups = sections.setdefault(formats.format_name_for(target), {})
                groups.setdefault(body, []).append(target.name)
            return batch_losses_message(
                [(name, list(groups.items())) for name, groups in sections.items()]
            )

        for family, codec in (("jpeg", jpeg_doc), ("avif", avif_doc)):
            members = families[family]
            if not members:
                continue
            dialog = self._lossy_quality_dialog(codec, message(members))
            if dialog.exec_() != QDialog.Accepted:
                return None
            self._remember_save_quality(codec, dialog)
            for entry, *_ in members:
                options[entry.uid] = {"quality": dialog.quality()}

        webp_rows = families["webp"]
        if any(body is not None for _, _, body, _ in webp_rows):
            text = message(webp_rows)
            quality, remembered = self._webp_opening()
            dialog = WebpSaveDialog(lambda _animate: text, quality, self, **remembered)
            if dialog.exec_() != QDialog.Accepted:
                return None
            self._remember_webp_answer(dialog)
            # Only rows the dialog named; one that loses nothing keeps the
            # codec's defaults, as a single-file save of it would.
            for entry, _, body, animate in webp_rows:
                if body is None:
                    continue
                chosen = {"lossless": dialog.lossless(), "animated": animate}
                if not dialog.lossless():
                    chosen["quality"] = dialog.quality()
                options[entry.uid] = chosen

        others = [member for member in families["other"] if member[2] is not None]
        if others:
            answer = QMessageBox.question(
                self,
                "Save anyway?",
                message(others),
                QMessageBox.Save | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if answer != QMessageBox.Save:
                return None
        return options

    def _confirm_save_losses(self, path: Path) -> tuple[bool, dict]:
        """Ask before a save loses anything the open document is holding, or
        changes what its layers mean.

        Never reached for a refused save: `_write_to` asks `refusal_for`
        first and shows an OK-only box instead, so this Save button is only
        ever offered for a document the codec can write.

        Silent loss is exactly the class of defect this program exists to
        prevent, and it was sitting in daubED's own save path: nothing said a
        multi-layer document was about to become one layer. Asked here rather
        than in `io/` because warning needs a user to warn. The message itself
        is composed by the Qt-free `save_losses.save_losses_message`, precisely so
        the branch between native, still and animated can be tested without a
        `QMessageBox`, which aborts the whole pytest process if driven
        unpatched under the `offscreen` platform.

        Returns `(proceed, codec_options)`. `codec_options` carries `quality`
        for a JPEG or AVIF target, or `lossless`/`quality`/`animated` for a
        WebP one, so a plain-format save keeps calling its codec's plain
        two-argument `save(doc, path)` through `formats.save_any`. JPEG and AVIF ask
        beyond Save/Cancel because their `losses()` is unconditionally
        non-empty and there is a real choice (compression quality) to make
        alongside it, so they share one dialog under different titles;
        WebP asks the same way, but only reaches this dialog at all when
        there is something to confirm, since its own `losses()` is
        document-dependent like BMP's; every other format still gets the
        plain `QMessageBox`. WebP's dialog also asks whether the layers
        become animation frames, returned as `animated`, so it opens when
        either answer has something to say rather than only the default one.
        """
        if formats.extension_of(path) in webp_doc.EXTENSIONS:
            return self._confirm_webp_save(path)

        message = _save_losses_message(self._document, path)
        if message is None:
            return True, {}

        codec = formats.codec_for(path)
        if codec in (jpeg_doc, avif_doc):
            dialog = self._lossy_quality_dialog(codec, message)
            if dialog.exec_() != QDialog.Accepted:
                return False, {}
            self._remember_save_quality(codec, dialog)
            return True, {"quality": dialog.quality()}

        answer = QMessageBox.question(
            self,
            "Save anyway?",
            message,
            QMessageBox.Save | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        return answer == QMessageBox.Save, {}

    def _confirm_webp_save(self, path: Path) -> tuple[bool, dict]:
        """`_confirm_save_losses` for a `.webp` target. No dialog when neither
        a still nor an animated save has anything to say (a truecolour
        single-layer document with no delay or loop count to drop), and the
        codec's own defaults then apply; a layer stack always has something
        to say, flattened or animated."""
        document = self._document
        messages = {
            animate: _save_losses_message(document, path, animate)
            for animate in (False, True)
        }
        if messages[False] is None and messages[True] is None:
            return True, {}
        header = SAVE_LOSSES_HEADER.format(
            name=path.name, a_format=with_article(formats.format_name_for(path))
        )
        quality, remembered = self._webp_opening()
        dialog = WebpSaveDialog(
            lambda animate: messages[animate] or header,
            quality,
            self,
            offer_animation=len(document.layers) >= 2 or is_animation(document),
            animate_default=webp_doc.saves_animated(document),
            **remembered,
        )
        if dialog.exec_() != QDialog.Accepted:
            return False, {}
        self._remember_webp_answer(dialog)
        options: dict = {"lossless": dialog.lossless(), "animated": dialog.animated()}
        if not dialog.lossless():
            options["quality"] = dialog.quality()
        return True, options

    def _lossy_quality_dialog(self, codec, message: str):
        """JPEG's or AVIF's quality prompt, opening on the last quality saved
        in that format this session."""
        key = dialog_memory.SAVE_JPEG if codec is jpeg_doc else dialog_memory.SAVE_AVIF
        remembered = self._dialog_memory.recall(key)
        return JpegSaveDialog(
            message,
            remembered.quality if remembered else codec.DEFAULT_QUALITY,
            self,
            title=f"Save as {codec.FORMAT_NAME.removesuffix(' image')}",
            codec_default=codec.DEFAULT_QUALITY,
        )

    def _remember_save_quality(self, codec, dialog) -> None:
        key = dialog_memory.SAVE_JPEG if codec is jpeg_doc else dialog_memory.SAVE_AVIF
        self._dialog_memory.record(key, dialog_memory.SaveQualityAnswer(dialog.quality()))

    def _webp_opening(self) -> tuple[int, dict]:
        """WebP's opening quality, and the keywords that restore its last
        lossy choice and name the codec default for Restore Defaults."""
        remembered = self._dialog_memory.recall(dialog_memory.SAVE_WEBP)
        quality = remembered.quality if remembered else webp_doc.DEFAULT_QUALITY
        return quality, {
            "lossy_default": remembered is not None and not remembered.lossless,
            "codec_default": webp_doc.DEFAULT_QUALITY,
        }

    def _remember_webp_answer(self, dialog) -> None:
        self._dialog_memory.record(
            dialog_memory.SAVE_WEBP,
            dialog_memory.SaveQualityAnswer(dialog.quality(), dialog.lossless()),
        )

    def _show_save_refusal(self, path: Path, text: str) -> None:
        title = SAVE_REFUSED_TITLE.format(format=formats.format_name_for(path))
        prompts.show_save_refusal(self, title, text)

    def _write_to(self, path: Path) -> bool:
        # Every save reaches here with the document it writes active.
        self._flush_pending_rerun()
        self._commit_pending_delay()
        refused = _save_refusal_message(self._document, path)
        if refused is not None:
            session_log.warning(f"Save refused: {path} ({' '.join(refused.split())})")
            self._show_save_refusal(path, refused)
            return False
        proceed, codec_options = self._confirm_save_losses(path)
        if not proceed:
            return False

        result = self._write_entry_to(path, codec_options, report=True)
        if result.error is not None:
            return False
        # **One message, not two.** These were separate calls, and the "Saved"
        # one landed on the status bar immediately after the warning and
        # replaced it, so every save-time warning the program has ever
        # produced, the colour type change among them, was invisible. Folded
        # here rather than inside `_report_warnings`, which the open path also
        # calls and where there is no "Saved" half to fold into. Only what this
        # save said: a load-time warning ("this TIFF has 3 pages") is false of
        # the file just written, and was repeated after every save.
        saved = f"Saved {path.name}"
        warning = result.warnings[-1] if result.warnings else None
        if warning is None:
            self._show_status_message(saved, 4000)
        else:
            self._show_status_message(f"{saved} - {warning}", 8000)
        return True

    def _write_entry_to(
        self, path: Path, codec_options: dict, *, report: bool
    ) -> _WriteResult:
        """Write the active document to `path` and move its entry there.

        No refusal check and no prompt: the caller has asked both. With
        `report` False a failure comes back as the result's `error` instead
        of a box, so a batch can say every failure once at the end.
        """
        warnings_before = list(self._document.warnings)
        try:
            # Around the write alone: the file dialog and the losses prompt come before it.
            with perf_trace.op("save"):
                formats.save_any(self._document, path, **codec_options)
        except SaveRefusal as exc:
            # The late tier: only the flattened pixels could say this one,
            # e.g. content that has outgrown the palette it goes back into.
            session_log.warning(f"Save refused: {path} ({exc})")
            text = _save_refused_text(path, str(exc))
            if report:
                self._show_save_refusal(path, text)
            return _WriteResult(error=text)
        except Exception as exc:
            # Deliberately broad, matching the open path: a save can fail in
            # the codec, in zlib, or in the filesystem, and every one of those
            # is the same thing to a user. The atomic write means the file it
            # was replacing is still intact whichever it was.
            session_log.error(f"Save failed: {path} ({type(exc).__name__}: {exc})")
            text = f"{path.name}\n\n{type(exc).__name__}: {exc}"
            if report:
                QMessageBox.critical(self, "Could not save file", text)
            return _WriteResult(error=text)

        # **After the write, never before.** `sync_save_bit_depth` runs inside
        # the save and can promote the depth and append a warning, so a clean
        # baseline captured beforehand names a state the file does not hold.
        self._document.history.mark_clean()
        # **Read before `self._path` moves.** Membership is by path, so
        # saving a grouped document under a new name would otherwise
        # silently drop it out of its group with nothing to explain it.
        # A no-op when the old path was in no group, or on a plain Save
        # (`old_path == path`, which `replace_path` already treats as a
        # harmless self-rewrite, but the group lookup is skipped anyway
        # since there is nothing to move in that case). Also a no-op when
        # another open copy still holds the old path: it is still a member, and
        # moving the group would drop it. The active entry still holds
        # `old_path` here, so excluding it is load-bearing.
        old_path = self._path
        still_open_elsewhere = old_path is not None and any(
            entry is not self._docset.active
            and entry.path is not None
            and Path(entry.path).resolve() == Path(old_path).resolve()
            for entry in self._docset
        )
        if (
            old_path is not None
            and old_path != path
            and not still_open_elsewhere
            and self.document_groups.group_for_path(old_path) is not None
        ):
            self.document_groups.replace_path(old_path, path)
            self._save_document_groups()
        self._path = path
        if self._document.source is not None:
            self._document.source.path = str(path)
        if self._settings is not None:
            self._settings.note_recent(path)
        self._rebuild_recent_menu()
        self._refresh_title()
        self._update_document_actions()
        session_log.log(f"Saved {path} as {formats.format_name_for(path)}")
        said = _warnings_said_by_save(warnings_before, self._document.warnings)
        self._log_new_warnings(self._document)
        return _WriteResult(warnings=tuple(said))

    def close_file(self) -> None:
        # Same ordering fix as `load_path`: cancel a live tool against the
        # document that is still open before discarding the reference to it.
        self.canvas.set_document(None)
        self._docset.clear()
        self._hand_out_document(None)
        self._refresh_title()
        self._update_readouts()
        self._update_document_actions()
        self._sync_offsets_dialog()
        self._note_edge_wrap()

    def _report_warnings(self, document: Document) -> None:
        """Surface load-time warnings rather than leaving them on the object.

        Warnings accumulate silently if nothing ever reads them. A status-bar
        message is the least intrusive thing that still means they were seen.
        """
        if document.warnings:
            self._show_status_message(document.warnings[-1], 8000)
        self._log_new_warnings(document)

    def _log_new_warnings(self, document: Document) -> None:
        """Each of `document.warnings` not logged yet, as a warning line.

        By identity, as `_warnings_said_by_save` compares: a save re-states a
        warning that still holds as a fresh string, which is news from that
        save. Runs on open, every palette edit and every save."""
        entry = next((e for e in self._docset if e.document is document), None)
        if entry is None:
            return
        logged = self._warnings_logged.setdefault(entry.uid, [])
        seen = {id(w) for w in logged}
        for warning in document.warnings:
            if id(warning) not in seen:
                session_log.warning(f"{self._docset.display_name(entry)}: {warning}")
                logged.append(warning)

    def _refresh_title(self) -> None:
        """The name, and whether it matches what is on disk.

        The marker is driven by the history stack's clean pointer rather than
        by a revision counter: saving a document bumps its revision all by
        itself, so a counter would show the file as modified the instant it
        was written.

        **Also the document strip's one refresh call site.** Its own dirty
        marker reads the same `is_clean` this title's `"*"` does, and every
        path that can change either already calls this, so one call here
        covers both readers instead of a second one at each of those sites.
        Its thumbnail renders on a debounce timer, never in here: see
        `DocumentStrip.refresh`.

        **And the Layers panel's thumbnail sync, for the same reason.** A
        stroke, an undo and a palette edit all arrive here, so thumbnails
        follow each committed edit. An undo has already rebuilt the panel
        from `_hand_out_document`, so the sync is a cache hit there, or
        renders nothing if that rebuild left thumbnails for the panel's timer.
        """
        if self._document is None:
            self.setWindowTitle("daubED")
        else:
            marker = "" if self._document.history.is_clean else "*"
            # `display_name`, not `self._path.name`: two open copies of one
            # file would otherwise share a title with nothing to say which of
            # them is on screen.
            active = self._docset.active
            name = self._docset.display_name(active)
            self.setWindowTitle(f"{marker}{name} - daubED")
        self._refresh_strip(deferred=True)
        self.layers_panel.sync_thumbnails()
        # Every committed edit, palette and layer-panel edits included, lands here.
        self._sync_image_stats_dialog()
        self._sync_sprite_check()

    # ------------------------------------------------------------------
    # Layer operations
    # ------------------------------------------------------------------

    def _after_active_layer_change(self) -> None:
        """Re-grey everything that depends on which layer is active. Picking a
        row edits nothing, so no `document_changed` arrives to do it.

        The whole document sweep, not a hand-picked subset of it: a subset
        once left Raise, Lower and Merge Down greyed or live for the layer
        just left, while the Layers panel's own buttons were right."""
        self._update_document_actions()

    def _layer_selection_changed(self) -> None:
        """Re-grey and re-tip after the Layers panel's selection changed,
        and say how many layers the Layers menu will act on."""
        self._update_document_actions()
        count = len(self.layers_panel.selected_nodes())
        if count > 1:
            message = (f"{count} layers and layer groups selected"
                       if self.layers_panel.selection_has_group()
                       else LAYERS_SELECTED_MESSAGE.format(count=count))
            self._show_status_message(message, 4000)

    def select_layer_command(self, which: str) -> None:
        """Select Layer Above/Below and Top/Bottom Layer: select through the
        Layers panel, as a row click does, and record the command when a
        macro is recording. At an end, reveal a concealed row or say it is
        already selected."""
        document = self._document
        if document is None:
            return
        target = layer_target(document, which)
        if (
            target == document.active_index
            and active_group(document) is None
            and self.layers_panel.has_layer_row(target)
        ):
            end = "top" if which in ("above", "top") else "bottom"
            self._show_status_message(f"Already the {end} layer.", 3000)
        else:
            self.layers_panel.select_layer(target)
        self._macro_recorder.note_command(f"layer-select-{which}")

    def _update_document_actions(self) -> None:
        """Enable the actions that need something open.

        An action that does nothing because there is no document is the same
        defect as a menu advertising an unbuilt feature, one scope smaller.
        """
        has_document = self._document is not None
        for key in (
            "file-close",
            "file-save",
            "file-save-as",
            "file-save-all",
            "file-save-batch",
            "view-zoom-in",
            "view-zoom-out",
            "view-zoom-actual",
            "view-zoom-fit",
            "view-zoom-to",
            "view-mirror-centre",
            "view-centre",
            "layer-visibility",
            "layer-lock",
            "layer-rename",
            "image-statistics",
            "image-color-profile",
        ):
            if key in self._actions:
                self._actions[key].setEnabled(has_document)

        # Cycling needs a second document to cycle to, not merely a first
        # one open: an action that does nothing is the same defect this
        # method's own docstring names, so this is its own predicate rather
        # than two more strings folded into the `has_document` list above.
        can_cycle = len(self._docset) >= 2
        for key in (
            "file-next-document",
            "file-previous-document",
            "file-first-document",
            "file-last-document",
        ):
            self._gate(key, can_cycle, ONE_IMAGE_OPEN)
        # Live at the ends too, unlike Raise/Lower: a greyed action cannot be
        # recorded, and "Select Top Layer" is the step the next image needs.
        for key in LAYER_SELECT_COMMANDS:
            if key in self._actions:
                self._actions[key].setEnabled(has_document)

        # The Tools panel already disables its buttons with nothing open, so
        # the shortcuts have to follow it. A key that installs a tool the
        # panel is refusing to offer is one control disagreeing with another
        # about the same thing, and it is the shortcut that would win.
        # `_update_tool_actions` below is the path that decides with a document
        # open; the `_tool_offered` here only keeps this sweep honest alone.
        for name, action in self._tool_actions.items():
            action.setEnabled(has_document and self._tool_offered(name))
        # The carriers hold the cycle keys, so leaving them out would make the
        # one key that reaches four tools the single way round that gating.
        for carriers in self._cycle_actions.values():
            for carrier in carriers:
                carrier.setEnabled(has_document)
        # Its own predicate, which covers no document as well as the tool,
        # its availability and its size option.
        self._update_tool_size_actions()

        # The selection and the operation sweeps each end in a settings-window sync.
        with self._one_effect_brush_sync():
            self._update_history_actions()
            self._update_selection_actions()
            self._update_clipboard_actions()
            self._update_operation_actions()
            self._update_macro_actions()
            self._update_tool_actions()
            self._update_geometry_actions()
            self._update_layer_geometry_actions()
            self._update_strip_selection_actions()

        from daubed.ui.layers_panel import (
            DELETE_ALL_TIP,
            DELETE_TIP,
            GROUP_DEPTH_TIP,
            GROUP_TIP,
            MERGE_GROUP_TIP,
            MERGE_MANY_TIP,
            MERGE_ONE_ONLY_TIP,
            MERGE_SELECTED_ONE_TIP,
            MERGE_TIP,
            UNGROUP_REFUSAL,
            UNGROUP_TIP,
        )

        # The Layers panel's selection, by the panel's own rules, so a menu
        # row and its button grey together.
        panel = self.layers_panel
        layers = len(self._document.layers) if has_document else 0
        index = self._document.active_index if self._document else 0
        group = active_group(self._document) if has_document else None
        has_group = has_document and panel.selection_has_group()
        multi = has_document and panel.is_multi_selected()
        if action := self._actions.get("layer-group"):
            can_group = has_document and panel.can_group_selected()
            action.setEnabled(can_group)
            action.setStatusTip(GROUP_TIP if can_group or not has_document else GROUP_DEPTH_TIP)
        if action := self._actions.get("layer-ungroup"):
            action.setEnabled(group is not None)
            action.setStatusTip(UNGROUP_TIP if group is not None else UNGROUP_REFUSAL)
        if "layer-merge" in self._actions:
            # The bottom layer has nothing beneath it. The other refusal,
            # a non-Normal blend with layers under the pair, depends on
            # three layers' modes at once, so a greyed item could not say
            # which to change and the message can. Several selected is Merge
            # Selected Layers' job, so they grey this one.
            action = self._actions["layer-merge"]
            action.setEnabled(has_document and index > 0 and not multi and not has_group)
            action.setStatusTip(
                MERGE_GROUP_TIP if has_group
                else MERGE_ONE_ONLY_TIP if multi
                else "The bottom layer has nothing beneath it to merge into."
                if has_document and index == 0
                else MERGE_TIP
            )
        if "layer-merge-selected" in self._actions:
            # Greyed only with one selected; a refusal names a layer, so it is shown.
            action = self._actions["layer-merge-selected"]
            action.setEnabled(multi and not has_group)
            action.setStatusTip(
                MERGE_GROUP_TIP
                if has_group
                else MERGE_MANY_TIP.format(count=len(panel.selected_nodes()))
                if multi
                else MERGE_SELECTED_ONE_TIP
            )
        self._update_flatten_action()
        if "image-animation-properties" in self._actions:
            # Greyed on a still, so setting a count never makes one an animation.
            frames = len(frame_sequence(self._document)) if self._document else 0
            action = self._actions["image-animation-properties"]
            action.setEnabled(frames >= 2)
            action.setStatusTip(
                ANIMATION_PROPERTIES_TIP if frames >= 2 or self._document is None
                else TOO_FEW_FRAMES_REASON
            )
        # Greyed when no selected layer could move that way: a block pressed
        # against the top cannot rise, wherever its other members are.
        for key, to, end in (
            ("layer-raise", 1, "Already at the top."),
            ("layer-lower", -1, "Already at the bottom."),
            ("layer-move-top", "top", "Already at the top."),
            ("layer-move-bottom", "bottom", "Already at the bottom."),
        ):
            can_move = has_document and panel.can_move_selected(to)
            if layers == 1:
                reason = "This image has only one layer."
            elif not can_move and panel.move_refused_by_depth(to):
                reason = GROUP_DEPTH_TIP
            else:
                reason = end
            self._gate(key, can_move, reason)

        self._update_frame_actions()

        if "layer-duplicate" in self._actions:
            self._actions["layer-duplicate"].setEnabled(has_document)
        if "layer-delete" in self._actions:
            # A document with no layers has no valid state to be in, so the
            # last one is not deletable. Disabled rather than allowed-then-
            # refused: a command that raises where it could have been greyed
            # is a worse answer to the same question. Every layer selected
            # is the same case, with a way out worth saying.
            action = self._actions["layer-delete"]
            can_delete = has_document and panel.can_delete_selected()
            action.setEnabled(can_delete)
            action.setStatusTip(
                DELETE_ALL_TIP if (multi or has_group) and not can_delete
                else "An image needs at least one layer." if has_document and not can_delete
                else panel.delete_button.statusTip() if has_document else DELETE_TIP
            )
        if "layer-add" in self._actions:
            can_add = has_document and self._document.can_add_blank_layer()
            action = self._actions["layer-add"]
            action.setEnabled(can_add)
            # The reason travels with the action, so hovering a greyed Add
            # Layer explains itself rather than looking like a bug.
            action.setStatusTip(
                panel.add_button.statusTip() if group is not None
                else ADD_LAYER_TIP if can_add or not has_document else NO_TRANSPARENT_INDEX
            )
        if "layer-import" in self._actions:
            # Same gate as Add Layer, and for the same reason: importing has
            # to allocate at least one blank-canvas layer before stamping the
            # source into it, so a palette with no transparent index can do
            # neither.
            can_import = has_document and self._document.can_add_blank_layer()
            action = self._actions["layer-import"]
            action.setEnabled(can_import)
            action.setStatusTip(
                IMPORT_LAYERS_TIP
                if can_import or not has_document
                else NO_TRANSPARENT_INDEX
            )
        if "layer-import-sheet" in self._actions:
            # An import like any other once sliced, so the same gate.
            can_import = has_document and self._document.can_add_blank_layer()
            action = self._actions["layer-import-sheet"]
            action.setEnabled(can_import)
            action.setStatusTip(
                IMPORT_SHEET_TIP
                if can_import or not has_document
                else NO_TRANSPARENT_INDEX
            )
        if "image-slice-sheet" in self._actions:
            # Greyed with the reason rather than refused on click.
            action = self._actions["image-slice-sheet"]
            action.setEnabled(layers == 1)
            action.setStatusTip(
                SLICE_SHEET_TIP if layers == 1 or not has_document
                else SLICE_NEEDS_ONE_LAYER
            )
        if "image-pack-sheet" in self._actions:
            frames = len(frame_sequence(self._document)) if has_document else 0
            action = self._actions["image-pack-sheet"]
            action.setEnabled(frames >= 2)
            action.setStatusTip(
                PACK_SHEET_TIP if frames >= 2 or not has_document
                else TOO_FEW_FRAMES_REASON
            )
        if "image-make-brightmap" in self._actions:
            self._actions["image-make-brightmap"].setEnabled(has_document)

    def _update_history_actions(self) -> None:
        """Enable Undo/Redo, and put the operation's name in the label.

        "Undo Pencil" rather than "Undo" is not decoration: it is the History
        panel's data model surfacing in the menu, which is what makes that
        panel a *view* over the stack rather than a second
        model that can disagree with it.

        **Both rows answer to a tier above the stack.** A floating piece is not
        a `HistoryItem` (it was never committed), yet Ctrl+Z reverses it and
        Ctrl+Y puts it back, so an item enabled purely off `can_undo` /
        `can_redo` describes the wrong tier at exactly the moment the two
        disagree. When the press will hit the *tool*, the label also drops the
        description: "Undo Pencil" over a press that will move a floating piece
        names an item it is not going to touch.
        """
        # Every path that edits, undoes, opens, switches or closes reaches
        # here (see the panel refresh below), so playback stops here too.
        if self._playback_mark is not None and self._playback_state() != self._playback_mark:
            self.stop_playback()
        history = self._document.history if self._document else None
        # A tool step `is_live` does not show counts as the tool's tier too:
        # typed text deleted back to nothing still has typing for Ctrl+Z.
        live = self.canvas.tool_is_live or self.canvas.tool_can_step_back
        can_step_forward = self.canvas.tool_can_step_forward
        # Redo is the one that can be *refused* rather than merely unavailable:
        # a piece is floating, the stack has something in it, and spending it
        # would leave the piece unreachable. Greyed with the reason attached,
        # rather than silently doing nothing under the pointer.
        # An empty placement shows nothing, so Redo ends it like any document
        # command, typing history included (deleted-to-nothing text goes too).
        holding = self.canvas.tool_is_live or (
            self.canvas.tool_can_step_back and not self.canvas.tool_is_awaiting_input
        )
        redo_blocked = holding and not can_step_forward
        for key, available, on_tool, label, base, reason in (
            (
                "edit-undo",
                live or (history is not None and history.can_undo),
                live,
                "undo_description",
                "&Undo",
                "Nothing to undo.",
            ),
            (
                "edit-redo",
                can_step_forward
                or (not holding and history is not None and history.can_redo),
                can_step_forward,
                "redo_description",
                "&Redo",
                "Nothing to redo.",
            ),
        ):
            action = self._actions.get(key)
            if action is None:
                continue
            self._gate(key, available, reason)
            described = None if on_tool or history is None else getattr(history, label)
            action.setText(f"{base} {described}" if described else base)
        redo = self._actions.get("edit-redo")
        if redo is not None and redo_blocked:
            held = REDO_HELD_BY_TYPING if self.canvas.tool_wants_text_input else REDO_HELD_BY_PIECE
            redo.setStatusTip(held)
        self._update_across_actions()

        # **The panel refreshes here, and only here.** The Edit menu's labels
        # and the History panel's rows are the same information read from the
        # same stack, and this method is already called from every path that
        # can change it: a stroke, a panel edit, a layer operation, an undo,
        # a load and a close. A second set of call sites could only drift from
        # this one.
        self.history_panel.refresh()
        # The session log's edit lines, from here for the same reason.
        self._log_new_edits()
        # The addon change feed fires from here for the same reason.
        self._feed_addons()

    def _log_new_edits(self) -> None:
        """An `Edit:` line per history item pushed since the last refresh.

        Every open document, not only the active one: macros, multi-document
        operations, geometry and scripts edit others, and a switch commits the
        outgoing document's live tool.

        Not while an operation, macro or script runs: a script can open a
        document mid-run, and its pushes are folded or rolled back before it
        ends. The refresh after the run logs what actually stayed."""
        if self._operation_running:
            return
        several = len(self._docset) > 1
        for entry in self._docset:
            for description in self._edit_logger.observe(entry.uid, entry.document.history):
                prefix = f"{self._docset.display_name(entry)}: " if several else ""
                session_log.log(f"{prefix}Edit: {description}")

    # ------------------------------------------------------------------
    # Addon window hooks
    # ------------------------------------------------------------------

    def addon_active_uid(self) -> int | None:
        active = self._docset.active
        return None if active is None else active.uid

    def addon_put_layer(
        self, uid, name, pixels, *, below=None, above=None, description=None
    ) -> str:
        """`AddonHost.put_layer`: add or replace a named layer as one undo step.

        Every refusal runs before `commit_tool()`, so a refused call never
        lands a floating piece as a side effect.
        """
        if self.addon_feed.delivering:
            raise RuntimeError(
                "put_layer cannot run inside a change subscriber; "
                "schedule it with QTimer.singleShot(0, ...)"
            )
        try:
            entry = self._docset.active if uid is None else self._entry_for_uid(uid)
        except StopIteration:
            entry = None
        if entry is None:
            raise commands.LayerWriteRefused("closed","That document is no longer open.")
        is_active = entry is self._docset.active
        if self.is_busy() or (is_active and self.canvas.stroke_in_progress):
            raise commands.LayerWriteRefused("busy","daubED is busy; try again in a moment.")
        document = entry.document
        commands.put_layer_check(document, name, pixels, below=below, above=above)
        if is_active:
            self.canvas.commit_tool()
        result = commands.put_layer(
            document, name, pixels, below=below, above=above, description=description
        )
        if result == "unchanged":
            return result
        # Re-read: a subscriber answering the commit's event may have switched documents.
        if entry is self._docset.active:
            self._after_history_change(damage=document.history.undo_items()[-1].damage)
        else:
            self.document_strip.render_entry(entry.uid, document)
        return result

    def _feed_addons(self) -> None:
        """Tell the change feed where things stand; it decides what moved."""
        from daubed.render.compositor import document_fingerprint

        if self._addon_feed_holds:
            return
        active = self._docset.active
        state = (
            None if active is None
            else (active.uid, document_fingerprint(active.document))
        )
        self.addon_feed.observe((entry.uid for entry in self._docset), state)

    def _record_addon_failure(self, message: str, exc: BaseException) -> None:
        """Log an addon failure with its traceback and list it in Diagnostics."""
        self._addon_failures.append(message)
        session_log.error(f"Addon failed: {message}")
        session_log.log("".join(traceback.format_exception(exc)).rstrip())
        # The dialog caches its text; rebuilt on its next open, not under a reader.
        self._diagnostics_stale = True

    def run_addon_hooks(self) -> None:
        """Run every registered window hook once, each with its own host.

        On the window rather than in `app.main` so a test can run the hooks
        on a plain window. A second call does nothing.
        """
        from daubed.hooks import WINDOW_HOOKS
        from daubed.ui.addon_host import AddonHost, describe_failure

        if self._addon_hooks_ran:
            return
        self._addon_hooks_ran = True
        # A snapshot: a hook registered by another hook is not run.
        for name, hook in tuple(WINDOW_HOOKS.entries().items()):
            host = AddonHost(self, name)
            self._addon_hosts.append(host)
            try:
                hook.on_window_ready(host)
            except Exception as exc:
                self._record_addon_failure(
                    describe_failure(name, "on_window_ready", exc), exc
                )

    def add_addon_menu_action(
        self, owner: str, name: str, title: str, status_tip: str, callback
    ) -> QAction:
        """An Addons menu row with a keybind row behind it. `AddonHost`'s.

        The menu is made on the first row, so a session with no such addon
        has no empty menu. A stored binding is taken unless a live command
        already holds that key, the same rule saved macros follow.
        """
        from daubed.ui.addon_host import describe_failure

        command_id = command_registry.addon_command_id(name)
        if command_id in self._actions:
            raise ValueError(f"an Addons menu row named {name!r} already exists")
        if self._addon_menu is None:
            self._addon_menu = QMenu("A&ddons", self)
            self.menuBar().insertMenu(self._help_menu.menuAction(), self._addon_menu)
        self._merge_stored_keybinds(command_id, "Addon command", name, title)

        def run(_checked=False) -> None:
            try:
                callback()
            except Exception as exc:
                self._record_addon_failure(describe_failure(owner, f"menu {name}", exc), exc)
                self._show_status_message(f"The addon {owner} failed: {exc}", 8000)

        # A title is the addon's own text, so an ampersand in it is literal.
        action = self._add_action(
            self._addon_menu, title.replace("&", "&&"), command_id, run, status_tip
        )
        action.setMenuRole(QAction.NoRole)
        self._addon_rows.append((command_id, title))
        command_registry.set_addon_rows(self._addon_rows)
        preferences = getattr(self, "_settings_dialog", None)
        if preferences is not None:
            preferences.rebuild_keybinds_tab()
        shortcuts = getattr(self, "_shortcuts_dialog", None)
        if shortcuts is not None:
            shortcuts.refresh(self._keybinds)
        return action

    def _after_layer_change(self) -> None:
        self._invalidate_for_last_edit()
        self._refresh_title()
        self._update_document_actions()
        # The menu and the panel edit the same document, so a change through
        # one must show in the other. Rebuilding from the model rather than
        # mirroring the edit means there is no second copy of the stack to
        # fall out of step.
        self.layers_panel.set_document(self._document)

    def toggle_layer_visibility(self) -> None:
        """Show or hide every selected layer, as one undo step. Each takes the
        opposite of the active layer's state, so a mixed selection ends up
        uniform rather than staying mixed."""
        if self._document is None:
            return
        if self.layers_panel.set_selected_field(
            "visible",
            not self.layers_panel.active_node_value().visible,
            description="Layer Visibility",
        ):
            self._after_layer_change()

    def toggle_layer_lock(self) -> None:
        """Lock guards pixel writes only: tools, Cut, Erase Selection,
        Adjustments, Effects and the Layers menu's flips, rotates and offset
        refuse a locked layer, while rename, reorder and whole-image geometry
        still reach it. Every selected layer takes the opposite of the active
        layer's state, as one undo step."""
        if self._document is None:
            return
        locked = not self.layers_panel.active_node_value().locked
        if self.layers_panel.set_selected_field(
            "locked", locked, description=self.layers_panel.lock_description(locked)
        ):
            self._after_layer_change()

    def rename_layer(self) -> None:
        if self._document is None:
            return
        current = self.layers_panel.active_node_value().name
        noun = "layer group" if active_group(self._document) is not None else "layer"
        name, accepted = QInputDialog.getText(
            self, f"Rename {noun}", f"{noun.capitalize()} name:", text=current
        )
        if accepted and name:
            self.layers_panel.rename_active(name)
            self._after_layer_change()

    def raise_layer(self) -> None:
        """Up the stack, which is *up the display order*, and the model is
        stored bottom-first, so up means a higher index."""
        self._move_selected_layers(1)

    def lower_layer(self) -> None:
        self._move_selected_layers(-1)

    def move_layer_to_top(self) -> None:
        """One move, so one undo step, however far the layers travel."""
        self._move_selected_layers("top")

    def move_layer_to_bottom(self) -> None:
        self._move_selected_layers("bottom")

    def _move_selected_layers(self, to) -> None:
        """Move the selected layers through the Layers panel, as its buttons
        do, so the menu and the panel leave the same layers selected."""
        if self._document is None:
            return
        if self.layers_panel.move_selected(to):
            self._after_layer_change()

    def add_layer(self) -> None:
        """A new empty layer above the selected one, to draw on."""
        if self._document is None or not self._document.can_add_blank_layer():
            return
        commands.add_layer(self._document, self._document.blank_layer())
        self._after_layer_change()

    def duplicate_layer(self) -> None:
        """Copy each selected layer, contents and all, directly above itself.
        The copies are the selection afterwards, as after the panel's button."""
        if self._document is None:
            return
        # The copy snapshots the layer, so a live tool must land before it.
        self.canvas.commit_tool()
        if self.layers_panel.duplicate_selected():
            self._after_layer_change()

    def delete_layer(self) -> None:
        """Remove the selected layers, unless that would remove them all."""
        if self._document is None or not self.layers_panel.can_delete_selected():
            return
        # The removal snapshots the layer, so a live tool must land before it.
        self.canvas.commit_tool()
        if self.layers_panel.delete_selected():
            self._after_layer_change()

    def merge_layer_down(self) -> None:
        """Composite the selected layer onto the one below it.

        The refusal `Document.merge_down` would raise is shown rather than
        swallowed: general blend modes are not associative, so merging a pair
        with layers beneath it would not match what is on screen, and the
        message names the condition the user can change. It is asked for
        first, so a refused merge leaves a live tool live and records nothing.
        The command checks again, since a blend mode above the pair can
        magnify the merge's rounding of the pixels the tool just landed; then
        the tool's content stays as its own undo step.

        Several selected layers refuse in the status bar, as the greyed item
        says: Merge Selected Layers is the command for them.
        """
        document = self._document
        if document is None:
            return
        if self.layers_panel.selection_has_group():
            from daubed.ui.layers_panel import MERGE_GROUP_TIP

            self._show_status_message(MERGE_GROUP_TIP, 5000)
            return
        if document.active_index == 0:
            return
        if self.layers_panel.is_multi_selected():
            from daubed.ui.layers_panel import MERGE_ONE_ONLY_TIP

            self._show_status_message(MERGE_ONE_ONLY_TIP, 5000)
            return
        from daubed.ui.layers_panel import merge_wait_cursor

        with merge_wait_cursor():
            refusal = document.merge_down_refusal(document.active_index)
        if refusal:
            QMessageBox.information(self, "Cannot merge down", refusal)
            return
        # The merged layer is new, so a live tool must land before it.
        self.canvas.commit_tool()
        try:
            with merge_wait_cursor():
                commands.merge_down(document, document.active_index)
        except MergeRefused as refused:
            QMessageBox.information(self, "Cannot merge down", str(refused))
            return
        self._after_layer_change()

    def merge_selected_layers(self) -> None:
        """Merge the selected layers into one, in the top one's place, through
        the Layers panel as its Merge button does, refusals included."""
        if self._document is None:
            return
        if self.layers_panel.merge_selected():
            self._after_layer_change()

    def flatten_image(self) -> None:
        """Merge every layer into one, as one undo step.

        Unlike Merge Down there is no refusal to show: a composite of the whole
        stack is exact whatever the blend modes are. A groupless single-layer
        document records nothing: over several images it is a no-op, and alone (only
        reachable as This Image Only, since the action greys otherwise) the
        status bar says so rather than returning silently.
        """
        # The flattened layer is new, so a live tool must land before it.
        targets = self._geometry_targets("Flatten Image")
        if targets is None:
            return

        def step(document) -> bool:
            if not self._can_flatten(document):
                return False
            commands.flatten_image(document)
            return True

        self._run_geometry(
            targets,
            step,
            description="Flatten Image",
            after=self._after_layer_change,
            no_op_message=NOTHING_TO_FLATTEN,
        )

    @staticmethod
    def _can_flatten(document: Document) -> bool:
        return len(document.layers) > 1 or bool(document.layer_groups)

    def _update_flatten_action(self) -> None:
        """Flatten Image enables when any selected image has layers or groups to bake.

        The one whole-image command that does not follow the active image
        alone: it has no dialog to build against the active image, so
        following it would grey a command with work to do on the others.
        """
        if "image-flatten" not in self._actions:
            return
        entries = self._docset.selection() if self._document is not None else []
        self._gate(
            "image-flatten",
            any(self._can_flatten(entry.document) for entry in entries),
            NOTHING_TO_FLATTEN if len(entries) <= 1
            else "None of the selected images has layers to flatten.",
        )

    def import_layers(self) -> None:
        """Bring another image's layers into this document, chosen through
        the Open dialog. `_import_paths` is the shared mechanism; the
        drop-destination branch below reaches it directly with paths that
        did not come from a dialog."""
        document = self._document
        if document is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Import from File", "", OPEN_FILTER
        )
        if not path:
            return
        self._import_paths([Path(path)])

    def import_sprite_sheet(self) -> None:
        """Slice a sheet from a file and import its cells as layers.

        The sliced document is a multi-layer source like any other, so
        `_import_sources` brings the palette adaptation, the truecolour offer,
        the canvas-fit prompt and the single Import Layers history item.
        """
        document = self._document
        if document is None:
            return
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Import Sprite Sheet", "", OPEN_FILTER
        )
        if not chosen:
            return
        path = Path(chosen)
        options = self._load_options_for(path, ask=True)
        if options is None:
            return
        try:
            source = formats.load_any(path, **options)
        except Exception as exc:
            session_log.error(f"Import failed: {path} ({type(exc).__name__}: {exc})")
            QMessageBox.critical(self, "Could not import file", str(exc))
            return
        # Attached before slicing, so the slice dialog previews real colours.
        kept, on_ramp, skipped = self._attach_import_palettes(
            [source], [self._is_on_ramp(path)], [path]
        )
        if not kept:
            self._show_status_message(skipped, 8000)
            return
        sliced = self._slice_with_dialog(source, "Import Sprite Sheet", path.stem)
        if sliced is None:
            return
        refusal = self._sheet_import_refusal(sliced, document)
        if refusal is not None:
            self._show_status_message(refusal, 8000)
            return
        # The slicer shares the sheet's palette, so a ramp stays a ramp. The
        # sliced document starts with no warnings, so the sheet's are passed on,
        # and shown now too, as `_import_paths` does, in case the import stops.
        notes = _import_load_warnings(kept)
        if notes:
            self._show_status_message("; ".join(notes), 8000)
        self._import_sources([sliced], on_ramp, notes=notes)

    def slice_into_layers(self) -> None:
        """Slice the open single-layer image into a new image, one layer per
        cell. The open image is read, never edited, so nothing is recorded."""
        document = self._document
        if document is None:
            return
        # A floating piece is part of the sheet, so it lands before the read.
        self.canvas.commit_tool()
        if len(document.layers) != 1:
            return
        path = self._path
        if path is not None:
            name = path.stem
        else:
            active = self._docset.active
            name = self._docset.display_name(active) if active else "Sheet"
        sliced = self._slice_with_dialog(document, "Slice into Layers", name)
        if sliced is None:
            return
        # Before adopting, so an edge-wrap note from `_adopt_document` outranks it.
        self._show_status_message(
            f"New {sliced.size.w}x{sliced.size.h} image with "
            f"{len(sliced.layers)} layers from the sheet.",
            4000,
        )
        self._adopt_document(sliced, None, append=True)

    def pack_into_sheet(self) -> None:
        """Pack the open image's frames into a new one-layer sheet. The open
        image is read, never edited, so nothing is recorded."""
        document = self._document
        if document is None:
            return
        # A floating piece is part of a frame, so it lands before the read.
        self.canvas.commit_tool()
        if len(frame_sequence(document)) < 2:
            return
        remembered = self._settings.packer_layout if self._settings is not None else None
        dialog = SheetPackDialog(document, self, remembered=remembered)
        try:
            if dialog.exec_() != QDialog.Accepted:
                return
            layout = dialog.layout_answer()
            if self._settings is not None:
                self._settings.packer_layout = dialog.answer()
        finally:
            dialog.deleteLater()
        try:
            packed = sheet.pack_sheet(document, layout)
        except sheet.PackRefused as refusal:
            self._show_status_message(f"Cannot pack: {refusal}", 8000)
            return
        frames = len(frame_sequence(document))
        # Before adopting, so an edge-wrap note from `_adopt_document` outranks it.
        self._show_status_message(
            f"New {packed.size.w}x{packed.size.h} sheet from {frames} frames.", 4000
        )
        self._adopt_document(packed, None, append=True)

    @_holds_addon_feed
    def make_brightmap(self) -> None:
        """Read one still image or a strip selection into separate brightmaps."""
        active = self._docset.active
        if active is None:
            return
        self._flush_pending_rerun()
        self.canvas.commit_tool()
        sources = self._docset.selection()
        remembered = self._settings.brightmap_answer if self._settings is not None else None
        dialog = BrightmapDialog(
            active, sources, self, remembered=remembered,
            display_name=self._docset.display_name,
            marked_indices=lambda: self.palette_panel.strip.marked_indices,
        )
        try:
            if dialog.exec_() != QDialog.Accepted:
                return
            answer = dialog.answer()
        finally:
            dialog.deleteLater()

        # Capture labels before adding any more never-saved entries to the set.
        source_name = self._docset.display_name(active)
        eligible = []
        skipped = []
        for entry in sources:
            reason = brightmap.refusal(entry.document, answer)
            if reason:
                skipped.append(f"{self._docset.display_name(entry)}: {reason}")
            else:
                eligible.append(entry)
        if not eligible:
            self._show_status_message("; ".join(skipped), 8000)
            return
        if self._settings is not None:
            self._settings.brightmap_answer = answer

        generated = []
        for entry in eligible:
            result = brightmap.brightmap_document(entry.document, answer)
            hint = entry.path.stem if entry.path is not None else None
            self._adopt_document(result, None, append=True, name_hint=hint)
            generated.append(self._docset.active.uid)

        if len(sources) == 1:
            message = f"New {result.size.w}x{result.size.h} brightmap from {source_name}."
        else:
            self._docset.select_range(generated, add=False)
            self._refresh_image_selection()
            save = "Save Batch As keeps them" if len(generated) > 1 else "Save As keeps it"
            message = f"Made {_plural(len(generated), 'brightmap')} (unsaved: {save})"
            if skipped:
                message += "; skipped " + "; ".join(skipped)
        self._show_status_message(message, 8000 if skipped else 4000)

    def _slice_with_dialog(
        self, source: Document, title: str, name: str
    ) -> Document | None:
        """Ask how to cut `source` and slice it, or None if cancelled or
        refused. A refusal goes to the status bar, never a modal."""
        remembered = self._settings.slicer_grid if self._settings is not None else None
        try:
            dialog = SheetSliceDialog(source, title, self, remembered=remembered)
        except sheet.SliceRefused as refusal:
            self._show_status_message(f"Cannot slice: {refusal}", 8000)
            return None
        try:
            if dialog.exec_() != QDialog.Accepted:
                return None
            if self._settings is not None:
                self._settings.slicer_grid = dialog.answer()
            try:
                if dialog.detecting():
                    return sheet.slice_boxes(
                        source,
                        dialog.boxes(),
                        name=name,
                        align=dialog.align(),
                        keep=dialog.kept(),
                    )
                return sheet.slice_sheet(
                    source, dialog.grid(), name=name, skip_empty=dialog.skip_empty()
                )
            except sheet.SliceRefused as refusal:
                self._show_status_message(f"Cannot slice: {refusal}", 8000)
                return None
        finally:
            dialog.deleteLater()

    @staticmethod
    def _sheet_import_refusal(sliced: Document, document: Document) -> str | None:
        """Why importing `sliced` into `document` would overrun the undo
        budget, or None. The import allocates one document-sized layer per
        cell, and the one history item holding them must fit the budget."""
        width = max(document.size.w, sliced.size.w)
        height = max(document.size.h, sliced.size.h)
        both_indexed = document.kind is sliced.kind is PixelKind.INDEX8
        cost = len(sliced.layers) * width * height * (1 if both_indexed else 4)
        budget = history_stack.MAX_BYTES
        if cost <= budget:
            return None
        return (
            f"Cannot import: {len(sliced.layers)} layers of {width}x{height} "
            f"need about {cost >> 20} MiB, past the {budget >> 20} MiB undo "
            "budget. Slice into a new image instead."
        )

    def _import_paths(self, paths) -> None:
        """Load every path and bring their layers into the current document.

        Only the file-loading half; `_import_sources` is the shared mechanism
        both this and the image-payload drop route into.

        **A single failing path keeps its modal, a batch reports once.** The
        same rule `_load_each` carries, for the same reason: N modals in a row
        is a worse answer than one status message, and under the `offscreen`
        platform an unpatched one aborts the whole pytest process.

        **An imported layer is renamed after its file** when the source
        format cannot carry layer names of its own. Every single-image codec
        hardcodes `"Background"`, so importing three PNGs would otherwise give
        three layers with one name between them. Gated on
        `formats.keeps_layers`, never on comparing the name against
        `"Background"`: the format's own inability to hold a name is the real
        reason the codec's one means nothing, and `.daub` and `.ora` sources
        keep their authored names. The rename lands here rather than in
        `_import_sources`, which takes documents and has no path to derive a
        name from, and it happens before `plan_import` so the loss messages
        quote the new name too. It mutates a freshly-loaded source that is not
        in the open set and has no history, so it is not an unrecorded edit to
        a user's document.

        **A palette-less lump** (a codec with `NEEDS_PALETTE_ATTACH`, on its
        placeholder grey ramp) imports by index into an indexed image, and
        into a truecolour one only once a real palette is chosen, asked once
        for the whole batch (`_attach_import_palettes`).
        """
        document = self._document
        if document is None:
            return
        sources: list[Document] = []
        loaded: list[Path] = []
        failed: list[Path] = []
        for path in paths:
            path = Path(path)
            options = self._load_options_for(path, ask=True)
            if options is None:
                continue
            try:
                source = formats.load_any(path, **options)
            except Exception as exc:
                session_log.error(
                    f"Import failed: {path} ({type(exc).__name__}: {exc})"
                )
                if len(paths) == 1:
                    QMessageBox.critical(self, "Could not import file", str(exc))
                failed.append(path)
                continue
            # A tile's own layer name already carries the stem and its number.
            if (
                not formats.keeps_layers(path)
                and len(source.layers) == 1
                and not _opens_one_tile(path)
            ):
                source.layers[0].name = path.stem
            sources.append(source)
            loaded.append(path)

        notes: tuple[str, ...] = ()
        if failed and len(paths) > 1:
            notes += (f"Could not import: {_name_list(failed)}",)
        sources, on_ramp, skipped = self._attach_import_palettes(
            sources, [self._is_on_ramp(path) for path in loaded], loaded
        )
        if skipped:
            notes += (skipped,)
        notes = tuple(dict.fromkeys((*notes, *_import_load_warnings(sources))))
        # Shown now and repeated in the closing message, so an import that
        # stops early (a cancelled fit prompt) still leaves them visible.
        if notes:
            self._show_status_message("; ".join(notes), 8000)
        # `StructuralItem` refuses to record an insert of nothing, so the
        # empty case never reaches the command.
        if sources:
            self._import_sources(sources, on_ramp, notes=notes)

    @staticmethod
    def _is_on_ramp(path: Path) -> bool:
        """Whether `path`'s codec hands back a placeholder grey ramp."""
        return bool(getattr(formats.codec_for(path), "NEEDS_PALETTE_ATTACH", False))

    def _attach_import_palettes(
        self, sources: list[Document], on_ramp: list[bool], paths: list[Path]
    ) -> tuple[list[Document], list[bool], str | None]:
        """Into a truecolour image, give every ramp source a real palette,
        asked once for the batch; returns the sources left, their ramp flags
        and a status note naming any skipped. An indexed image needs nothing
        here: its own palette is the answer and the lumps import by index.

        **Cancel skips the ramp sources rather than importing them grey**:
        grey RGBA baked into a truecolour layer has no later Load Palette to
        repair it, unlike an opened lump. The palette is applied with
        `with_rgb_from`, the same alpha-keeping merge as on open, to a
        freshly-loaded source outside the open set, so it is not an edit to
        any of the user's documents.
        """
        document = self._document
        ramp = [i for i, flag in enumerate(on_ramp) if flag]
        if not ramp or document is None or document.kind is PixelKind.INDEX8:
            return sources, on_ramp, None
        names = [paths[i] for i in ramp]
        title = (
            f"Palette for {names[0].name}"
            if len(names) == 1
            else f"Palette for {len(names)} imported lumps"
        )
        chosen = self._choose_lump_palette(title, names[0].parent)
        if chosen is None:
            kept = [i for i, flag in enumerate(on_ramp) if not flag]
            return (
                [sources[i] for i in kept],
                [False] * len(kept),
                f"Skipped {_name_list(names)}: no palette attached",
            )
        for i in ramp:
            merged = sources[i].palette.with_rgb_from(chosen)
            commands.set_palette(sources[i], merged, description="Load Palette")
        return sources, [False] * len(sources), None

    def _import_image_payload(self, image: QImage) -> None:
        """Bring an image a drag carried directly (no path) into the window.

        **No destination prompt on this branch.** An image payload cannot be
        opened as a file the way a dropped path can, so there is only one
        destination and asking would be friction with a single answer.

        **With no document open, it becomes a new untitled truecolour
        document**, through the identical `_adopt_document(document, None)`
        call `new_file` already makes: a path-less document is not a new
        concept this needs to invent.
        """
        block = image_to_block(image, Point(0, 0))
        if block is None:
            return
        source = Document(
            size=block.size,
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=block.pixels, name="Imported")],
        )
        if self._document is None:
            # Before adopting, so an edge-wrap note from `_adopt_document` outranks it.
            self._show_status_message(
                f"New {source.size.w}x{source.size.h} image from the dropped "
                "picture.",
                4000,
            )
            self._adopt_document(source, None, append=True)
            return
        self._import_source(source)

    def _import_source(self, source: Document) -> None:
        """One source, through the batch mechanism. The image-payload drop has
        exactly one and never a list."""
        self._import_sources([source])

    def _import_sources(
        self,
        sources: list[Document],
        on_ramp: list[bool] | None = None,
        *,
        notes: tuple[str, ...] = (),
    ) -> None:
        """Bring every source's layers into the current document, landed flat.

        `on_ramp` runs parallel to `sources`, True for one still on a lump's
        placeholder ramp, which lands by palette index (`plan_import`'s
        `by_index`); only an indexed document can receive one. `notes` lead
        the closing status message, ahead of any losses.

        **One `add_layers` for the whole batch, in drag order**, so importing
        N files is at most three history items (convert, expand, import)
        rather than 3N. `StructuralItem.inserted` already holds a tuple of
        pairs, so N arrivals are the same item shape as one.

        **A colour refusal is all-or-nothing across the batch.** Every source
        is planned first, and the first refusal raises the truecolour offer
        once for all of them; declining imports nothing. Importing the sources
        that fit and naming the ones skipped would be a partial result that a
        single undo cannot express.

        **Landed flat, not floating.** Floating is `MoveTool`'s mechanism, one
        block on one layer, and cannot express a multi-layer `.daub`'s several
        layers at once. Repositioning afterwards is the existing Move tool's
        job.

        **Two history items when the canvas grows, one when it does not**: an
        expand and an import are deliberately separate, the same reasoning
        `paste` already rests a convert-then-adopt on. Both genuinely happened
        and each does something visible when undone on its own.

        The truecolour-conversion offer on a colour refusal reuses
        `_offer_truecolour_paste` unchanged, the same one Paste raises:
        quantising the incoming pixels is this program's founding rule in
        reverse, so the document widens instead.

        **`commit_tool()` runs before anything else touches the document.** A
        drop arriving mid-float is not a focus loss, and `focusOutEvent`
        deliberately leaves a live tool alone, so without this an import
        landing on top of an uncommitted piece would discard it silently.
        """
        document = self._document
        if document is None or not sources:
            return
        self.canvas.commit_tool()
        on_ramp = list(on_ramp) if on_ramp is not None else [False] * len(sources)
        # Before planning: a conversion changes the colours an indexed
        # destination has to match. It records into the throwaway source's
        # own history, never the destination's.
        converting = self.open_tagged_profile == "convert"
        for source, by_index in zip(sources, on_ramp):
            decided = importing.profile_on_import(
                source, document, convert=converting, by_index=by_index
            )
            if decided.convert:
                commands.convert_to_srgb(source)
                # Nothing undoes a throwaway source; free the layers it kept.
                source.history.clear()
            if decided.note is not None and decided.note not in notes:
                notes += (decided.note,)

        def plan_all():
            return [
                importing.plan_import(
                    source, document, size=document.size, by_index=by_index
                )
                for source, by_index in zip(sources, on_ramp)
            ]

        try:
            # Range first, for every ramp source, so a colour refusal from an
            # earlier source cannot route an unimportable index into the offer.
            for source, by_index in zip(sources, on_ramp):
                if by_index:
                    importing.check_by_index(source, document)
            plans = plan_all()
        except importing.ImportRefused as refusal:
            self._show_status_message(f"Cannot import: {refusal}", 8000)
            return
        except convert.ConversionRefused as refusal:
            if document.palette is None or not self._offer_truecolour_paste(refusal):
                self._show_status_message(f"Cannot import: {refusal}", 8000)
                return
            # Planned by index first only for its losses: the colour route
            # below turns paint on a transparent entry into a silent hole.
            for source, by_index in zip(sources, on_ramp):
                if by_index:
                    notes += importing.plan_import(
                        source, document, size=document.size, by_index=True
                    ).losses
            captured = document.palette
            commands.convert_to_rgba(document)
            self._after_palette_change()
            # A ramp source now lands by colour, in the colours its indices
            # had in the palette just converted away from.
            for i, by_index in enumerate(on_ramp):
                if by_index:
                    recoloured = importing.in_palette_of(sources[i], captured)
                    commands.set_palette(
                        sources[i], recoloured, description="Load Palette"
                    )
                    on_ramp[i] = False
            # Cannot refuse a second time, the same guarantee `paste` relies
            # on: every kind converts *into* truecolour for free.
            plans = plan_all()

        needed = Size(
            max(plan.needed_size.w for plan in plans),
            max(plan.needed_size.h for plan in plans),
        )
        if needed != document.size:
            # The prompt is told the *sources'* combined extent, not `needed`:
            # `needed` is already maxed against the document's own size, so
            # quoting it would name a width the incoming images do not have.
            widest = Size(
                max(source.size.w for source in sources),
                max(source.size.h for source in sources),
            )
            fit = prompts.choose_canvas_fit(
                self, document.size, widest, count=len(sources)
            )
            if fit is prompts.CanvasFit.CANCEL:
                return
            if fit is prompts.CanvasFit.EXPAND:
                geometry = geom_ops.canvas_resized(
                    document, needed, geom_ops.Anchor.TOP_LEFT
                )
                if geometry is not None:
                    commands.apply_geometry(
                        document, geometry, description="Expand Canvas"
                    )
                plans = plan_all()

        layers = [layer for plan in plans for layer in plan.layers]
        commands.add_layers(document, layers, description="Import Layers")
        self._after_history_change()
        losses: list[str] = list(notes)
        by_index = sum(on_ramp)
        if by_index:
            # Said first, so the user learns why no colour question was asked.
            losses.append(
                "Imported by palette index"
                if by_index == 1
                else f"Imported {by_index} lumps by palette index"
            )
        for plan in plans:
            for loss in plan.losses:
                if loss not in losses:
                    losses.append(loss)
        if losses:
            self._show_status_message("; ".join(losses), 8000)

    # ------------------------------------------------------------------
    # Whole-image geometry
    # ------------------------------------------------------------------

    def _geometry_targets(
        self, title: str, *, busy_ok: bool = False
    ) -> list[OpenDocument] | None:
        """The images a whole-image command runs on: the active one alone for
        a selection of one, else whatever `ask_selection_run` answers, or None
        on Cancel. Lands the active tool first, since a floating piece is
        content and Crop reads the selection only after it lands.

        None while another run holds `_operation_running` (a key pressed
        while a resize pumps events), unless the caller set it itself."""
        if self._document is None or (self._operation_running and not busy_ok):
            return None
        self.canvas.commit_tool()
        active = self._docset.active
        selected = self._docset.selection()
        if len(selected) < 2:
            return [active]
        answer = self._ask_selection_run(title, len(selected))
        if answer is None:
            return None
        return selected if answer == "all" else [active]

    def _run_geometry(
        self,
        targets: list[OpenDocument],
        step,
        *,
        description: str,
        after=None,
        no_op_message: str = "",
    ) -> list | None:
        """Run `step(document)` on each of `targets`: True when it edited,
        False for a no-op, `GeometryRefusal` for a user-worded refusal and
        `Cancelled` to stop the run there, keeping what finished. Anything
        else is a fault: alone it propagates, over several it rolls that
        image back to before its step and is named in the summary.

        One target is the single command exactly: a refusal (or a no-op with
        `no_op_message`) goes to the status bar, then `after` (else
        `_after_history_change`) refreshes. Several run each under
        `_with_entry_active`, one undo item per image with the single run's
        label, and are summarised like a macro run. `(entry, outcome)` per
        image run on, or None for the single path.
        """
        from daubed.ops.macro import MacroOutcome, roll_back, summarise_run

        if len(targets) == 1 and targets[0] is self._docset.active:
            try:
                changed = step(self._document)
            except GeometryRefusal as error:
                self._show_status_message(str(error), 5000)
                return None
            except Cancelled:
                return None
            if changed:
                (after or self._after_history_change)()
            elif no_op_message:
                self._show_status_message(no_op_message, 5000)
            return None

        marks = []

        def one(document) -> MacroOutcome:
            mark = _undo_top(document)
            marks.append((self._docset.active, mark))
            try:
                changed = step(document)
            except GeometryRefusal as error:
                return MacroOutcome(0, 0, 0, str(error))
            except Cancelled:
                return MacroOutcome(0, 0, 0, cancelled=True)
            except Exception as error:
                after_items = document.history.undo_items()
                if after_items and after_items[-1] is not mark:
                    roll_back(document, mark)
                return MacroOutcome(0, 0, 0, f"{description} failed: {error}")
            return MacroOutcome(1, 0) if changed else MacroOutcome(0, 1)

        held = self._operation_running
        self._operation_running = True
        results = []
        try:
            for entry in targets:
                # No membership guard: a geometry run never removes an entry.
                outcome = self._with_entry_active(entry, lambda: one(self._document))
                results.append((entry, outcome))
                if outcome.cancelled:
                    break
        finally:
            self._operation_running = held
        self._record_across(description, marks)
        self._after_history_change()
        short, lines = summarise_run(
            description,
            [(self._docset.display_name(entry), outcome) for entry, outcome in results],
            heading=description,
        )
        refused = next(
            (
                (entry, outcome)
                for entry, outcome in results
                if not outcome.completed and not outcome.cancelled
            ),
            None,
        )
        if refused is not None:
            # The per-image lines have no other reader on this path, so the
            # first refusal travels in the message (whole in its tooltip).
            entry, outcome = refused
            short += f". {self._docset.display_name(entry)}: {outcome.reason}"
        self.last_macro_summary = lines
        stopped = any(not o.completed and not o.cancelled for _, o in results)
        (session_log.warning if stopped else session_log.log)(short)
        self._show_status_message(short, 8000)
        return results

    def _apply_geometry_step(self, build, description: str, **kwargs):
        """A `_run_geometry` step from `build(document)`, which returns a
        `Geometry`, None for a no-op, or raises `ValueError` as a refusal.
        Only the build's `ValueError` refuses: one from the apply, after the
        push, is a fault to roll back."""

        def step(document) -> bool:
            try:
                geometry = build(document)
            except ValueError as error:
                raise GeometryRefusal(str(error)) from error
            if geometry is None:
                return False
            commands.apply_geometry(document, geometry, description=description, **kwargs)
            return True

        return step

    def _geometry_command(self, description: str, build, **kwargs) -> list | None:
        """A dialog-less whole-image command over the selection."""
        targets = self._geometry_targets(description)
        if targets is None:
            return None
        return self._run_geometry(
            targets,
            self._apply_geometry_step(build, description, **kwargs),
            description=description,
        )

    def crop_to_selection(self) -> None:
        """Cut every layer down to the selected rectangle.

        `canvas.commit_tool()` runs before `geom_ops.cropped` is ever asked
        for anything: a floating Move piece has to land first, or the crop
        would cut down a document that is about to change shape under it.
        The selection is re-checked after the commit rather than only in the
        action's enabled state, the same defensive habit `run_operation` and
        `cut()` already keep.

        Over several images the active image's selection rectangle is the
        template for all of them, clipped to each: animation frames sharing a
        size want one box, and giving each its own selection is not practical.
        """
        document = self._document
        if document is None:
            return
        targets = self._geometry_targets("Crop to Selection")
        if targets is None or document.selection is None:
            return
        template = document.selection.bounds

        def build(target):
            rect = template.intersect(target.rect)
            if rect.is_empty:
                raise ValueError(CROP_MISSES_IMAGE)
            return geom_ops.cropped(target, rect)

        self._run_geometry(
            targets,
            self._apply_geometry_step(build, "Crop to Selection"),
            description="Crop to Selection",
        )

    def trim_to_content(self) -> None:
        """Cut every layer down to the image's own non-transparent pixels.

        Same skeleton as `crop_to_selection`, including the `commit_tool()`
        first: a floating Move piece is content, so trimming before it lands
        would measure the image without it and cut the piece off. The
        all-transparent refusal reaches the status bar the way Canvas Size's
        does, since it depends on the pixels rather than on anything the
        action's enabled state could have known.
        """
        self._geometry_command("Auto-Crop", geom_ops.trimmed)

    def _resize_image_command(self) -> None:
        """Resample every layer to a size the user picks.

        The only geometry command that passes `invalidates=("resize",)`: it
        is the one that changes how many pixels represent the image, so a
        saved `pHYs` claiming the old physical size would be wrong. Crop and
        Canvas Size only change extent, never density, and pass nothing.

        **The resample runs through a progress dialog**, the one geometry
        command that does: a filtered resize of a 4000x4000 image takes
        seconds, where Crop, Canvas Size, Offset, Flip and Rotate are cheap
        slicing. A Cancel records nothing, since `geom_ops.scaled` never
        touches the document. The dialog pumps events, so this holds the same
        reentrancy guard as `run_operation`.
        """
        if self._operation_running:
            return
        self._operation_running = True
        try:
            self._resize_image()
        finally:
            self._operation_running = False

    def _resize_image(self) -> None:
        document = self._document
        if document is None:
            return
        targets = self._geometry_targets("Resize Image", busy_ok=True)
        if targets is None:
            return
        # Playback's timer keeps firing inside the modal `exec_()` and inside
        # the progress dialog's pumped events.
        self.stop_playback()
        from daubed.ui.geometry_dialog import Mode

        dialog = self._selection_geometry_dialog(document, Mode.RESIZE, targets)
        if dialog.exec_() != QDialog.Accepted:
            return
        self._dialog_memory.record(dialog_memory.RESIZE, dialog.answer())
        resample = dialog.resample_filter()

        def build(target):
            with progress.open_progress(self, "Resize Image") as reporter:
                return geom_ops.scaled(
                    target, dialog.result_size_for(target.size), resample, progress=reporter
                )

        # The apply is outside the progress and uncancellable: its `validate()`
        # pass is one `max()` per indexed layer, cheap beside the resample.
        self._run_geometry(
            targets,
            self._apply_geometry_step(build, "Resize Image", invalidates=("resize",)),
            description="Resize Image",
        )

    def _selection_geometry_dialog(self, document, mode, targets):
        """A Resize or Canvas Size dialog built against the active image.

        Over several images it is built for the narrowest kind among them, so
        every value it offers is valid on every target (an indexed image takes
        neither a filtered resample nor a colour fill), and says when their
        sizes differ, since Pixels and Percent then mean different things.
        """
        from daubed.ui.geometry_dialog import GeometryDialog, Mode

        kind = document.kind
        extra = {}
        if len(targets) > 1:
            if any(entry.document.kind is PixelKind.INDEX8 for entry in targets):
                extra["indexed_by_selection"] = kind is not PixelKind.INDEX8
                kind = PixelKind.INDEX8
            if any(entry.document.size != document.size for entry in targets):
                extra["size_note"] = SELECTION_SIZES_DIFFER
        key = dialog_memory.RESIZE if mode is Mode.RESIZE else dialog_memory.CANVAS_SIZE
        dialog = GeometryDialog(
            document.size, mode, self, kind=kind,
            remembered=self._dialog_memory.recall(key), **extra
        )
        self._suffix_selection_title(dialog, targets, "Image")
        return dialog

    def _offset_image_command(self) -> None:
        """Slide every layer by an amount the user picks, wrapping.

        Same skeleton as the other geometry call sites, `commit_tool()`
        included. No `invalidates`: a roll changes neither the pixel count
        nor the physical size, so nothing about `pHYs` goes stale.
        """
        document = self._document
        if document is None:
            return
        targets = self._geometry_targets("Offset")
        if targets is None:
            return
        from daubed.ui.offset_dialog import OffsetDialog

        dialog = OffsetDialog(
            document.size, self, several=len(targets) > 1,
            remembered=self._dialog_memory.recall(dialog_memory.OFFSET_IMAGE),
        )
        self._suffix_selection_title(dialog, targets, "Offset")
        if dialog.exec_() != QDialog.Accepted:
            return
        self._dialog_memory.record(dialog_memory.OFFSET_IMAGE, dialog.answer())
        # The same literal delta for every image, wrapping in each one's size.
        dx, dy = dialog.result_delta()
        self._run_geometry(
            targets,
            self._apply_geometry_step(
                lambda target: geom_ops.offset_wrapped(target, dx, dy), "Offset"
            ),
            description="Offset",
        )

    @staticmethod
    def _suffix_selection_title(dialog, targets, fallback: str, *, layers: int = 0) -> None:
        """Name the selection in a dialog run over several images, or over
        `layers` selected layers of one."""
        if len(targets) > 1:
            plain = _plain_title(dialog.windowTitle(), fallback)
            dialog.setWindowTitle(f"{plain} ({len(targets)} selected images)")
        elif layers > 1:
            plain = _plain_title(dialog.windowTitle(), fallback)
            dialog.setWindowTitle(f"{plain} ({layers} selected layers)")

    def _canvas_size_command(self) -> None:
        """Place existing content on a differently sized canvas.

        The padding refusal is handler-time rather than pre-emptive: it
        depends on the size the user just picked, which nothing before this
        point knows. `geom_ops.canvas_resized` asks `clipboard.empty_value`
        for the fill and lets that function's own message through unchanged,
        the same message Cut already surfaces for the same underlying
        question ("what does 'nothing here' mean in this palette") -
        reached only for the Transparent fill choice, the only one a
        `GeometryDialog` built with `kind=INDEX8` lets the user pick.
        """
        document = self._document
        if document is None:
            return
        targets = self._geometry_targets("Canvas Size")
        if targets is None:
            return
        from daubed.ui.geometry_dialog import Mode

        dialog = self._selection_geometry_dialog(document, Mode.CANVAS_SIZE, targets)
        if dialog.exec_() != QDialog.Accepted:
            return
        self._dialog_memory.record(dialog_memory.CANVAS_SIZE, dialog.answer())
        # One fill and one anchor for every image.
        fill = self._resolve_fill_choice(dialog.fill_choice())
        anchor = dialog.anchor_value()
        self._run_geometry(
            targets,
            self._apply_geometry_step(
                lambda target: geom_ops.canvas_resized(
                    target, dialog.result_size_for(target.size), anchor, fill=fill
                ),
                "Canvas Size",
            ),
            description="Canvas Size",
        )

    def _resolve_fill_choice(self, choice) -> tuple[int, int, int, int] | None:
        """A `GeometryDialog.FillChoice` as a real RGBA, or `None` for
        Transparent - `geom_ops.canvas_resized`'s own signal to fall back to
        `clipboard.empty_value` (and its refusal) rather than an override.

        Reads the Colours panel directly rather than taking a value handed
        in, since resolving Primary/Secondary is exactly what a geometry
        dialog holding no reference to that panel cannot do itself.
        """
        from daubed.ui.geometry_dialog import FillChoice

        if choice is FillChoice.TRANSPARENT:
            return None
        if choice is FillChoice.PRIMARY:
            return self.colours_panel.primary_color
        if choice is FillChoice.SECONDARY:
            return self.colours_panel.secondary_color
        if choice is FillChoice.WHITE:
            return (255, 255, 255, 255)
        if choice is FillChoice.BLACK:
            return (0, 0, 0, 255)
        raise AssertionError(f"unhandled fill choice {choice!r}")

    def flip_horizontal(self) -> None:
        self._geometry_command(
            "Flip Horizontal", lambda d: geom_ops.flipped(d, horizontal=True)
        )

    def flip_vertical(self) -> None:
        self._geometry_command(
            "Flip Vertical", lambda d: geom_ops.flipped(d, horizontal=False)
        )

    def rotate_clockwise(self) -> None:
        self._geometry_command(
            "Rotate 90 Clockwise", lambda d: geom_ops.rotated_quarter(d, clockwise=True)
        )

    def rotate_anticlockwise(self) -> None:
        self._geometry_command(
            "Rotate 90 Anticlockwise",
            lambda d: geom_ops.rotated_quarter(d, clockwise=False),
        )

    def rotate_180(self) -> None:
        self._geometry_command("Rotate 180", geom_ops.rotated_half)

    # ------------------------------------------------------------------
    # Per-layer geometry
    # ------------------------------------------------------------------

    def _selected_layer_indices(self) -> list[int]:
        """The Layers panel's selected layers, bottom-first. The panel is only
        ever handed this window's current document, so its selection is that
        document's, as every other Layers menu command assumes."""
        if self._document is None:
            return []
        return self.layers_panel.selected_indices()

    def _layer_geometry_refusal(self, indices, quarter_turn: bool) -> str:
        """Why a Layers menu flip, rotate or offset of the layers at model
        `indices` would refuse, or "".

        A locked or hidden layer refuses, in `layer_refusal`'s words, since
        this writes that layer's pixels exactly as a tool would; the
        whole-image geometry still reaches it. **One such layer refuses the
        whole command**, named first-found from the top as the panel lists
        them: a partial run would leave the user hunting which ones moved. A
        quarter turn also needs a square canvas, because the turned layer
        would not fit it otherwise.
        """
        from daubed.core.layer import layer_refusal

        document = self._document
        if document is None:
            return "Nothing is open."
        if active_group(document) is not None:
            return layer_refusal(document.active_layer, document)
        if self.layers_panel.selection_has_group():
            return "Select layers, not layer groups, to transform their pixels."
        for index in sorted(indices, reverse=True):
            reason = layer_refusal(document.layers[index], document)
            if reason:
                return reason
        size = document.size
        if quarter_turn and size.w != size.h:
            return QUARTER_TURN_NEEDS_SQUARE
        return ""

    def _update_layer_geometry_actions(self) -> None:
        """Grey the Layers menu's six flip, rotate and offset rows with their
        reason as the status tip, or restore the live tip.

        Called from `_update_document_actions`, which every lock, visibility
        and whole-image geometry change reaches (a turn can make the canvas
        non-square), and from `_after_active_layer_change` and
        `_layer_selection_changed`, since picking layers edits nothing.
        """
        quarter_turn_ids = ("layer-rotate-cw", "layer-rotate-ccw")
        has_document = self._document is not None
        indices = self._selected_layer_indices()
        for command_id, tip in LAYER_GEOMETRY_TIPS.items():
            action = self._actions.get(command_id)
            if action is None:
                continue
            reason = (
                self._layer_geometry_refusal(indices, command_id in quarter_turn_ids)
                if has_document
                else ""
            )
            action.setEnabled(has_document and not reason)
            action.setStatusTip(reason or tip)

    def _transform_selected_layers(self, transform, description: str) -> bool:
        """Flip, turn or wrap the selected layers and no others, as one undo
        step that stores no pixels. True if they changed.

        The refusals are asked again here rather than trusted from the greyed
        action, the habit `run_operation` keeps, so a stale enabled state puts
        the reason in the status bar and records nothing. They come before
        `commit_tool`, as Merge Down's does, so a refused command leaves a
        live tool live; a commit lands pixels and moves no lock, visibility
        or canvas size, so it cannot change their answer. Otherwise a live
        tool lands first, since its pixels may be bound for one of these.
        """
        document = self._document
        if document is None:
            return False
        indices = self._selected_layer_indices()
        reason = self._layer_geometry_refusal(indices, transform.is_quarter_turn)
        if reason:
            self._show_status_message(reason, 5000)
            return False
        self.canvas.commit_tool()
        if not commands.transform_layers(
            document, indices, transform, description=description
        ):
            return False
        self._after_history_change(damage=document.history.undo_items()[-1].damage)
        return True

    def flip_layer_horizontal(self) -> bool:
        from daubed.core.layer_transform import LayerTransform, TransformKind

        return self._transform_selected_layers(
            LayerTransform(TransformKind.FLIP_H), "Flip Layer Horizontal"
        )

    def flip_layer_vertical(self) -> bool:
        from daubed.core.layer_transform import LayerTransform, TransformKind

        return self._transform_selected_layers(
            LayerTransform(TransformKind.FLIP_V), "Flip Layer Vertical"
        )

    def rotate_layer_clockwise(self) -> bool:
        from daubed.core.layer_transform import LayerTransform, TransformKind

        return self._transform_selected_layers(
            LayerTransform(TransformKind.ROTATE_CW), "Rotate Layer 90 Clockwise"
        )

    def rotate_layer_anticlockwise(self) -> bool:
        from daubed.core.layer_transform import LayerTransform, TransformKind

        return self._transform_selected_layers(
            LayerTransform(TransformKind.ROTATE_CCW), "Rotate Layer 90 Anticlockwise"
        )

    def rotate_layer_180(self) -> bool:
        from daubed.core.layer_transform import LayerTransform, TransformKind

        return self._transform_selected_layers(
            LayerTransform(TransformKind.ROTATE_180), "Rotate Layer 180"
        )

    def _offset_layer_command(self) -> bool:
        """Slide the selected layers by one amount the user picks, wrapping.

        `OffsetDialog` unchanged, the Image menu's own. The refusal is asked
        before the dialog opens, so a locked layer never offers one, and the
        live tool commits only once the dialog is accepted, so a Cancel
        leaves it as it was. A roll by whole canvases records nothing.
        """
        document = self._document
        if document is None:
            return False
        reason = self._layer_geometry_refusal(
            self._selected_layer_indices(), quarter_turn=False
        )
        if reason:
            self._show_status_message(reason, 5000)
            return False
        from daubed.core.layer_transform import LayerTransform
        from daubed.ui.offset_dialog import OffsetDialog

        dialog = OffsetDialog(
            document.size, self,
            remembered=self._dialog_memory.recall(dialog_memory.OFFSET_LAYER),
        )
        if dialog.exec_() != QDialog.Accepted:
            return False
        self._dialog_memory.record(dialog_memory.OFFSET_LAYER, dialog.answer())
        dx, dy = dialog.result_delta()
        return self._transform_selected_layers(LayerTransform.roll(dx, dy), "Offset Layer")

    # ------------------------------------------------------------------
    # Palette
    # ------------------------------------------------------------------

    def _update_palette_actions(self) -> None:
        """The single place every palette command is gated.

        One predicate each, in one function, which is what makes re-homing
        them a matter of moving a `QAction` rather than moving behaviour.
        """
        document = self._document
        indexed = document is not None and document.palette is not None
        selected = self._docset.selection()
        needs_indexed = (indexed, PALETTE_NEEDS_INDEXED)
        states = {
            "palette-recolour": needs_indexed,
            # Enabled on a truecolour document only: on an indexed one the
            # pencil paints the selected palette entry, so a primary colour
            # would be a control with nothing downstream of it.
            "palette-primary": (
                document is not None and not indexed,
                "An indexed image paints with the selected palette entry.",
            ),
            # Both kinds, unlike its neighbour: each has a pair to exchange.
            # The Colours panel's own Swap button stays truecolour-only, which
            # is why the indexed half needs the key to reach it at all.
            "palette-swap": (document is not None, ""),
            "palette-to-rgba": (
                any(entry.document.palette is not None for entry in selected),
                "No selected image is indexed.",
            ),
            # A truecolour document without a remembered palette can still
            # be converted on its own, with the palette choice dialog.
            "palette-to-indexed": (
                any(entry.document.kind is PixelKind.RGBA8 for entry in selected),
                "Every selected image is already indexed.",
            ),
            # Still needs the remembered palette, unlike the conversion above:
            # the flag means "save back into the palette I came from", so it is
            # live wherever the question "indexed or truecolour on disk" is.
            "palette-save-as-indexed": (
                document is not None
                and not indexed
                and document.former_palette is not None,
                "The image is already indexed." if indexed
                else "This image was never indexed, so there is no palette to save into.",
            ),
            "palette-load": needs_indexed,
            "palette-save": needs_indexed,
            "palette-recolour-many": needs_indexed,
            "palette-sort-hue": needs_indexed,
            "palette-sort-luminance": needs_indexed,
            "palette-sort-saturation": needs_indexed,
            # Gated on the document alone, deliberately not additionally on
            # the panel's view mode: an item disabled under the indexed
            # fixture would need excusing from the disabled-set assertion, and
            # an excused entry is one that can go dead unnoticed. In Index
            # mode this is enabled and refuses with a reason.
            "palette-sort-view": needs_indexed,
        }
        for key, (enabled, reason) in states.items():
            self._gate(key, enabled, reason)
        # **`enabled and`, not the flag alone.** The flag legitimately
        # outlives an undo of the open conversion, where `kind` is the real
        # guard, so reading it by itself would leave a greyed item ticked and
        # advertise a writeback that has already been gated off.
        if "palette-save-as-indexed" in self._actions:
            self._actions["palette-save-as-indexed"].setChecked(
                states["palette-save-as-indexed"][0]
                and document.restore_indexed_on_save
            )
        # The stored default itself is never touched here: it must survive an
        # indexed -> truecolour -> indexed round trip untouched, so only the
        # menu that offers to change it is gated.
        self._palette_order_menu.setEnabled(indexed)

    def _update_operation_actions(self, *, channels_only: bool = False) -> None:
        """Enable each operation's menu item from its own `can_open`, and put
        the reason on the status tip when it refuses.

        With no document, an operation is disabled without asking it
        anything: `can_open` takes a document and has nothing to answer
        with none open, the same reasoning `layer-visibility` and its
        neighbours already gate on `has_document` above rather than a
        per-action rule.

        While several layers are selected, an operation that runs once per
        layer also greys when any other member is locked or hidden, with that
        member's reason. `availability` depends on the document's shape
        alone, never on which layer is active, so only those two checks
        differ between members; the exact per-member `can_run` runs at commit.
        A locked or hidden member is then asked `can_open` itself, so an
        operation that can open without writing a layer (Remove Background's
        Select outputs) stays open; the question is asked of such members only.
        """
        from daubed.core.layer import layer_refusal
        from daubed.ops.over_layers import layers_refusal, runs_per_layer

        document = self._document
        members = self._operation_layer_members()
        pending = self._pending_canvas_edit_refusal()
        for name, action in self._operation_actions.items():
            if channels_only and name not in CHANNEL_OPERATIONS:
                continue
            operation = self._operation(name)
            if document is None:
                action.setEnabled(False)
                action.setStatusTip(operation.status_tip)
                continue
            if operation.opens_new_image:
                # It reads the source; can_open describes the derived destination.
                action.setEnabled(True)
                action.setStatusTip(operation.status_tip)
                continue
            if pending and name in CHANNEL_OPERATIONS:
                action.setEnabled(False)
                action.setStatusTip(pending)
                continue
            availability = operation.can_open(document)
            enabled, reason = availability.enabled, availability.reason
            if enabled and len(members) > 1 and runs_per_layer(operation, document):
                # Top-first, as the run's own refusal names them.
                for index in sorted(members, reverse=True):
                    if index == document.active_index:
                        continue
                    reason = layer_refusal(
                        document.layers[index], document, check_active_group=False
                    )
                    # An operation that can open without writing a layer is not stopped by one.
                    if reason and not layers_refusal(operation, document, [index], opening=True):
                        reason = ""
                    if reason:
                        enabled = False
                        break
            action.setEnabled(enabled)
            action.setStatusTip(reason or operation.status_tip)
        wizard = self._actions.get("adjustments-recolour-wizard")
        if wizard is not None:
            reason = self.recolour_wizard_refusal(document)
            wizard.setEnabled(not reason)
            wizard.setStatusTip(reason or RECOLOUR_WIZARD_TIP)
        self._update_color_lookup_action()
        self._update_style_transfer_action()
        self._update_displace_action()
        self._update_synthesise_texture_action()
        self._update_effect_brush_settings_action()
        if not channels_only:
            self._update_repeat_effect_actions()

    def _update_channel_actions(self) -> None:
        self._update_operation_actions(channels_only=True)
        self._update_alpha_from_layer_action()
        self._update_recipe_actions()

    def _update_repeat_effect_actions(self) -> None:
        operation = self._repeat_candidate()
        members = self._operation_layer_members()
        for command, (reopen, tip) in zip(
            command_registry.EFFECTS_COMMANDS, _REPEAT_EFFECT_ACTIONS
        ):
            action = self._actions[command.id]
            if operation is None:
                text = command.label
            else:
                title = (
                    _plain_title(operation.title, operation.name).removesuffix("\u2026").rstrip()
                )
                title = title.replace("&", "&&")
                text = f"Reopen {title}..." if reopen else f"Repeat {title}"
            reason = self._repeat_refusal(operation, members, reopen=reopen)
            action.setText(text)
            action.setEnabled(not reason)
            action.setStatusTip(reason or tip)

    def _update_tool_actions(self) -> None:
        """Enable each tool's `QAction` from its own `availability`, and put
        the reason on the status tip when it refuses.

        Mirrors `_update_operation_actions` exactly, for the same reason: a
        greyed Tools-panel row and a still-live shortcut are two controls
        disagreeing about the same tool, and it is the shortcut that would
        win. `E` still selecting the Eraser on a palette with no transparent
        index is the failure this exists to catch, the keybind-editor rule
        (a shortcut must not work where its control is refused) applied to a
        tool instead of a menu item.

        With no document, `_update_document_actions`'s own sweep already
        disables every tool action; this only has more to say once one is
        open.
        """
        document = self._document
        if document is None:
            return
        from daubed.tools import TOOL_CLASSES

        for name, action in self._tool_actions.items():
            tool_class = TOOL_CLASSES[name]
            availability = tool_class.availability(document)
            action.setEnabled(availability.enabled and self._tool_offered(name))
            action.setStatusTip(
                availability.reason
                or f"Draw with the {tool_class.title.lower()} tool."
            )

    def _update_geometry_actions(self) -> None:
        """Enable the nine whole-image geometry commands.

        Eight need only a document open, gated here rather than joining the
        plain `has_document` sweep above so this stays the one place every
        geometry command's enablement lives, the same shape
        `_update_palette_actions` already takes for its own menu. Crop to
        Selection also needs a selection (or a floating Move piece, which
        lands as one), which is the one predicate that
        can change from a stroke rather than only from opening or closing a
        document, which is why `_after_stroke` calls this directly as well
        as `_update_document_actions`'s full sweep reaching it.

        **Auto-Crop stays in the plain eight** even though it can
        refuse: whether any pixel is opaque changes with every stroke and
        costs a full-canvas scan to answer, so gating on it would put that
        scan on the stroke path to grey out an item nothing else can reach.
        The handler refuses in the status bar instead.
        """
        document = self._document
        has_document = document is not None
        for key in (
            "image-trim",
            "image-resize",
            "image-canvas-size",
            "image-offset",
            "image-flip-h",
            "image-flip-v",
            "image-rotate-cw",
            "image-rotate-ccw",
            "image-rotate-180",
        ):
            if key in self._actions:
                self._actions[key].setEnabled(has_document)
        # Copy needs an origin to copy ("no offset" is not copied as a state,
        # so Apply only ever sets one); Apply needs something copied.
        self._gate(
            "image-offsets-copy",
            has_document and document.offsets is not None,
            "This image has no sprite offsets.",
        )
        self._gate(
            "image-offsets-apply",
            has_document and self._copied_offsets is not None,
            "Copy sprite offsets from an image first.",
        )
        if "image-crop" in self._actions:
            # A floating Move piece counts: its commit lands it as the selection,
            # and `crop_to_selection` commits first. A fresh Paste leaves it None.
            move = self._tools.get("move")
            floating = move is not None and move.is_live
            self._gate(
                "image-crop",
                has_document and (document.selection is not None or floating),
                SELECT_FIRST,
            )

    def recolour_palette_entry(self) -> None:
        """Give the selected palette entry a new colour.

        The whole answer to "how do I put new colours in a paletted image":
        every pixel using that index follows, the indices are untouched, and
        no conversion to truecolour happens at all. Adding a colour the
        palette does not already have is the genuinely hard case (a full
        256-entry palette has no free slot) and is not this.
        """
        document = self._document
        if document is None or document.palette is None:
            return
        index = self.palette_panel.selected_index
        red, green, blue, alpha = (int(v) for v in document.palette.entries[index])
        chosen = self._ask_for_colour(
            (red, green, blue, alpha), f"Palette entry {index}"
        )
        if chosen is None:
            return
        if commands.set_palette(
            document, document.palette.with_entry(index, chosen)
        ):
            self._after_palette_change()
            # Refreshed rather than committed: every index keeps its number, so
            # a pending indexed preview only needs drawing through the new palette.
            self._tool_options_changed()

    def load_palette(self) -> None:
        document = self._document
        if document is None or document.palette is None:
            return
        start_dir = str(self._path.parent) if self._path else os.getcwd()
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Palette", start_dir, PALETTE_OPEN_FILTER
        )
        if not path:
            return
        palette_set = self._read_palette_set(path)
        if palette_set is None:
            return
        # Always shown, even for one block with no consequences, so the
        # choice of what loading means is never skipped for the simplest files.
        remembered = self._dialog_memory.recall(dialog_memory.LOAD_PALETTE)
        dialog = LoadPaletteDialog(
            palette_set, document, self, floating_max_index=self._floating_max_index(),
            remembered=remembered,
            initial_block=remembered.block if remembered and remembered.path == path else 0,
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        self._dialog_memory.record(dialog_memory.LOAD_PALETTE, dialog.answer(path))
        self._apply_palette(
            dialog.chosen_palette(),
            mode=dialog.mode(),
            method=dialog.dither_method(),
            dither=dialog.dither_amount(),
        )

    def load_palette_path(
        self,
        path,
        block: int = 0,
        *,
        mode: str = "attach",
        method: str = "ordered",
        dither: int = 0,
    ) -> bool:
        """Load the palette at `path` onto the open document with no dialog.
        Returns whether it worked.

        Separate from `load_palette` so tests, like the command line, can
        load a palette without driving a modal, mirroring
        `load_path`/`open_file`. `block` is which palette to use when the
        file carries several. `mode` is `"attach"` (keep every index, change
        what each one means) or `"remap"` (move every pixel to the nearest
        colour in the new palette, dithered by `method`, one of
        `palette_remap.METHODS`, at `dither` percent). A refused load changes
        nothing and returns `False`.
        """
        document = self._document
        if document is None or document.palette is None:
            return False
        palette_set = self._read_palette_set(path)
        if palette_set is None:
            return False
        chosen = palette_set.palettes[min(block, len(palette_set.palettes) - 1)]
        return self._apply_palette(chosen, mode=mode, method=method, dither=dither)

    def save_palette_as(self) -> bool:
        """Export the open document's palette to a file the user picks.
        Records no history: the document is not changed."""
        document = self._document
        if document is None or document.palette is None:
            return False
        stem = self._path.stem if self._path else "palette"
        start_dir = self._path.parent if self._path else Path(os.getcwd())
        path, selected = QFileDialog.getSaveFileName(
            self, "Save Palette As", str(start_dir / stem), PALETTE_SAVE_FILTER
        )
        if not path:
            return False
        return self.save_palette_path(path, selected)

    def save_palette_path(self, path, selected_filter: str = "") -> bool:
        """Write the open document's palette to `path` with no dialog, the
        format chosen by `selected_filter` or else the extension. Returns
        whether it was written; what the format could not keep goes to the
        status bar."""
        document = self._document
        if document is None or document.palette is None:
            return False
        try:
            target, fmt = palette_io.resolve_save_target(path, selected_filter)
            name = self._path.stem if self._path else target.stem
            losses = palette_io.write_palette(
                target, document.palette, fmt, name=name
            )
        except (palette_io.PaletteWriteError, OSError) as exc:
            QMessageBox.critical(
                self, "Could not save palette", f"{Path(path).name}\n\n{exc}"
            )
            return False
        message = (
            f"Saved the palette to {target.name} as "
            f"{palette_io.save_format_name(fmt)}."
        )
        if losses:
            message += " Not kept: " + " ".join(losses)
        self._show_status_message(message, 10000)
        return True

    def _read_palette_set(self, path):
        """`palette_io.read_palettes(path)`, or `None` after telling the user
        why it could not be read."""
        try:
            return palette_io.read_palettes(path)
        except (palette_io.PaletteReadError, OSError) as exc:
            QMessageBox.critical(
                self, "Could not read palette", f"{Path(path).name}\n\n{exc}"
            )
            return None

    def _apply_palette(
        self, chosen, *, mode: str, method: str = "ordered", dither: int
    ) -> bool:
        """Attach or remap onto `chosen`, the half of a palette load both
        `load_palette` and `load_palette_path` share. Returns whether it
        worked; a refusal records nothing."""
        document = self._document
        if mode == "remap":
            return self._remap_palette(chosen, method, dither)
        if mode != "attach":
            raise ValueError(f"unknown palette load mode {mode!r}")
        # Checked here rather than only by the dialog: a caller with no
        # dialog would otherwise attach a palette too short for the image.
        # A floating Move piece counts and stays floating, since attach keeps
        # every index.
        _, refusal = consequences_for(
            document, chosen, floating_max_index=self._floating_max_index()
        )
        if refusal is not None:
            self._show_status_message(refusal, 8000)
            return False
        # Worded before the attach, which moves the depth it names.
        promotion = promotion_for(document, chosen)
        depth_before = document.save_bit_depth
        if commands.set_palette(document, chosen, description="Load Palette"):
            self._after_palette_change()
            # Refreshed, not committed, as in `recolour_palette_entry`: attach
            # keeps every index, so a pending preview only needs the new colours.
            self._tool_options_changed()
            # After `_after_palette_change`, whose load-warning report would replace it.
            if promotion is not None and document.save_bit_depth != depth_before:
                self._show_status_message(promotion, 8000)
        return True

    def _remap_palette(self, target, method: str, dither: int) -> bool:
        """Move every pixel onto `target` by nearest colour, in one history
        item. The same order of steps as `_sort_palette`, for its reasons.

        Prepared exactly once, after any live tool has landed: an error
        diffusion prepare takes seconds on a large image, so a dry run
        followed by a second prepare would double the wait. The cheap
        `precheck` stands in for the dry run, so a refused or no-op remap
        still lands nothing.
        """
        document = self._document
        try:
            # Before `commit_tool`, as in `_sort_palette`: a remap that
            # records nothing must not land a floating Move piece.
            if palette_remap.precheck(document, target) is None:
                self._show_status_message(REMAP_ALREADY_IN_PALETTE, 4000)
                return True
            if self.canvas.tool_is_live:
                self.canvas.commit_tool()
            prepared = self._prepare_remap(document, target, method, dither)
        except palette_remap.RemapRefused as refusal:
            # A landed piece can bring a stray index the precheck never saw.
            self._show_status_message(str(refusal), 8000)
            return False
        except Cancelled:
            # Every layer was built into a new array, so nothing reached the
            # document and there is nothing to undo.
            return False
        if prepared is None:
            self._show_status_message(REMAP_ALREADY_IN_PALETTE, 4000)
            return True

        strip = self.palette_panel.strip
        selected_before = strip.selected_index
        secondary_before = strip.secondary_index

        warnings = commands.remap_palette(document, prepared)
        self._after_palette_change()

        # After `_after_palette_change` and forced, as in `_sort_palette`: an
        # index can keep its number while the colour it names changes.
        strip.set_selected(int(prepared.lut[selected_before]), force=True)
        strip.set_secondary(int(prepared.lut[secondary_before]), force=True)

        if warnings:
            self._show_status_message(" ".join(warnings), 8000)
        return True

    def _prepare_remap(self, document, target, method: str, dither: int):
        """`palette_remap.remap`, behind a progress dialog when the method is
        an error diffusion, the one whose cost scales with pixels.

        Holds `_operation_running` meanwhile, as `run_operation` does: the
        modal dialog pumps events, and an operation started from one would
        edit the document under the remap still reading it.
        """
        if method not in error_diffusion.KERNELS or not dither:
            return palette_remap.remap(document, target, method=method, dither=dither)
        running_before = self._operation_running
        self._operation_running = True
        try:
            with progress.open_progress(self, "Remap Palette") as reporter:
                return palette_remap.remap(
                    document, target, method=method, dither=dither, progress=reporter
                )
        finally:
            self._operation_running = running_before

    def recolour_palette_entries(self) -> None:
        """Recolour every marked palette entry at once: Set All To one
        colour, or Shift by an HSL delta. One history item for the whole
        dialog, whichever mode was used."""
        document = self._document
        if document is None or document.palette is None:
            return
        marked = self.palette_panel.strip.marked_indices
        if not marked:
            return
        counts = palette_ops.index_counts(document)
        dialog = RecolourEntriesDialog(
            document.palette, marked, counts, self._ask_for_colour, self,
            pick=self._pick_document_colour,
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        changes = dialog.changes()
        if not changes:
            return
        if commands.set_palette(
            document,
            document.palette.with_entries(changes),
            description="Recolour Entries",
        ):
            self._after_palette_change()
            # Refreshed, not committed, as in `recolour_palette_entry`.
            self._tool_options_changed()

    def sort_palette_by_hue(self) -> None:
        self._sort_palette("hue")

    def sort_palette_by_luminance(self) -> None:
        self._sort_palette("luminance")

    def sort_palette_by_saturation(self) -> None:
        self._sort_palette("saturation")

    def sort_palette_by_view_order(self) -> None:
        """Bake whatever the Palette panel is currently showing.

        The order is recomputed from the panel's mode rather than read off the
        strip: it is the same call the strip's own rebuild makes, so the two
        are identical by construction, and the strip keeps its order private.
        """
        self._sort_palette(self.palette_panel.sort_mode)

    def _sort_palette(self, mode: str) -> None:
        """Reorder the palette for real and renumber every pixel to match."""
        document = self._document
        if document is None or document.palette is None:
            return
        order = palette_sort.sort_order(document.palette, mode)

        # **Before `commit_tool`, deliberately.** Committing first would make
        # a command that records nothing silently land the user's floating
        # Move piece as its own history item.
        if palette_reorder.reorder(document, order) is None:
            self._show_status_message("The palette is already in that order.", 4000)
            return

        # A floating piece holds indices in the old palette's space, so it is
        # landed here and gets renumbered along with everything else.
        self.canvas.commit_tool()

        strip = self.palette_panel.strip
        selected_before = strip.selected_index
        secondary_before = strip.secondary_index

        warnings = commands.reorder_palette(document, order)
        self._after_palette_change()

        # After `_after_palette_change`, because that is what hands the
        # document to the panel and therefore what calls `set_palette`, which
        # clamps these two rather than remapping them. Forced on both: the
        # number can survive a permutation while the colour it names moves,
        # and an early return on an unchanged number would leave the readout
        # naming the old RGB.
        place = palette_sort.inverse_order(order)
        strip.set_selected(int(place[selected_before]), force=True)
        strip.set_secondary(int(place[secondary_before]), force=True)

        # Back to Index, via the per-image override rather than the stored
        # default. Without this, sorting while already viewing in that mode
        # changes nothing visible and the user cannot tell whether it worked.
        # The asymmetry is deliberate: the view mode is not document state, so
        # an undo restores file order while the panel stays on Index.
        self.palette_panel.set_sort_mode(DEFAULT_SORT_MODE)

        # Directly rather than through `_report_warnings`, which shows
        # `document.warnings[-1]`: that is only accidentally the right message
        # once a repeat has been deduped away, and these messages are the
        # whole of what the user is being told. `reorder_palette` always
        # returns at least the renumbering sentence for a real reorder, so
        # there is no empty case to fall through.
        if warnings:
            self._show_status_message(" ".join(warnings), 8000)

    def _pick_colour_for_slot(self, slot: int) -> None:
        """Make `slot` active, then run the one `palette-primary` command.

        A double-clicked swatch has to edit *that* swatch, whichever one was
        already active. Setting the slot explicitly here is what makes that
        true regardless of Qt's click-then-double-click event order, rather
        than assuming the preceding single click already got there.
        """
        self.colours_panel.set_active_slot(slot)
        self._actions["palette-primary"].trigger()

    def pick_primary_colour(self) -> None:
        """Show the Colour Wheel dock and bring its tab forward.

        The dock edits the active slot live, so there is nothing to wait for.
        No `setFocus` or `activateWindow`: the canvas keeps the keyboard.
        """
        self.colour_wheel_dock.show()
        self.colour_wheel_dock.raise_()

    def swap_colours(self) -> None:
        """Exchange the pair the two mouse buttons paint with.

        Branches on the document the same way `_picked_value` does, and for
        the same reason: the pair is two palette indices on an indexed
        document and two RGBA values on a truecolour one, and those live in
        two different widgets. The truecolour half is `ColoursPanel.swap`
        unchanged: the panel's own Swap button already reaches it, and one
        behaviour with two callers beats two implementations that have to
        agree.
        """
        document = self._document
        if document is None:
            return
        if document.palette is not None:
            strip = self.palette_panel.strip
            primary, secondary = strip.selected_index, strip.secondary_index
            # Through the setters, so both emit and repaint. `force` because
            # a pair that is already equal still has to look swapped rather
            # than look ignored.
            strip.set_selected(secondary)
            strip.set_secondary(primary, force=True)
            return
        self.colours_panel.swap()

    def _ask_for_colour(self, current, title: str):
        """daubED's colour picker, with alpha. Returns the RGBA, or None if
        cancelled. Serves Recolour Entry and Recolour Entries."""
        from daubed.ui.colour_dialog import ask_colour

        return ask_colour(
            self, tuple(int(v) for v in current), title,
            swatches=self.colour_swatches(),
        )

    def convert_to_truecolour(self) -> None:
        targets = self._geometry_targets("Convert to Truecolour")
        if targets is None:
            return

        def step(document: Document) -> bool:
            if document.palette is None:
                return False
            commands.convert_to_rgba(document)
            return True

        self._run_geometry(
            targets, step, description="Convert to Truecolour", after=self._after_palette_change,
            no_op_message="This image is already truecolour.",
        )

    def set_save_back_as_indexed(self, enabled: bool) -> None:
        """Arm or clear this document's save-back-into-its-own-palette flag.

        Public and taking a plain bool, shaped like
        `set_open_indexed_as_truecolour`, so a test can drive it without a
        `QAction`.

        **Not a recorded command and not a dirtying edit.** It is not
        content, only how the next save encodes, and it legitimately outlives
        an undo of the conversion that first armed it. The guard repeats the
        action's own enabled predicate rather than trusting it: the same
        defensive habit `crop_to_selection` keeps.
        """
        document = self._document
        if (
            document is None
            or document.kind is not PixelKind.RGBA8
            or document.former_palette is None
        ):
            return
        document.restore_indexed_on_save = bool(enabled)
        self._update_palette_actions()
        note = WRITEBACK_ARMED_NOTE if enabled else WRITEBACK_DISARMED_NOTE
        state = "on" if enabled else "off"
        self._show_status_message(
            WRITEBACK_TOGGLE_PREFIX.format(state=state) + note, 8000
        )

    def convert_to_indexed(self) -> None:
        """Reduce back to the palette this document came from, or, for one
        that never had a palette, onto one the user picks.

        With a remembered palette there is no dialog: converting out and back
        is one command each way. Without one, the dialog offers the image's
        own colours, a palette file or another open indexed image. A
        cancelled dialog changes nothing, and a live tool stays live.

        **The image's own colours are rebuilt after a live tool lands**, not
        taken from the dialog: the dialog measured the image without the
        pending piece, so a shape in a new colour would pass its dry run,
        land, and then have no entry in the palette it was converted onto.
        """
        if self._document is None or self._operation_running:
            return
        if len(self._docset.selection()) > 1:
            targets = self._geometry_targets("Convert to Indexed")
            if targets is None:
                return
            if len(targets) > 1:
                self._run_geometry(
                    targets, self._restore_indexed_step, description="Convert to Indexed"
                )
                return
        document = self._document
        if document.kind is not PixelKind.RGBA8:
            self._show_status_message("This image is already indexed.", 5000)
            return
        # Asked before the dialog, since every palette it offers would refuse.
        refused = convert.nonplain_refusal(document)
        if refused is not None:
            self._refuse_indexed_conversion(refused)
            return
        palette = document.former_palette
        matching = {}
        if palette is None:
            dialog = ConvertToIndexedDialog(
                document, self._docset, self,
                hole_index=self.doom_picture_transparent_index,
                remembered=self._dialog_memory.recall(dialog_memory.CONVERT_TO_INDEXED),
            )
            if dialog.exec_() != QDialog.Accepted:
                return
            self._dialog_memory.record(dialog_memory.CONVERT_TO_INDEXED, dialog.answer())
            palette = dialog.chosen_palette()
            if palette is None:
                return
            matching = {
                "strategy": dialog.match(),
                "method": dialog.dither_method(),
                "dither": dialog.dither_amount(),
            }
            if dialog.uses_own_colours() and self.canvas.tool_is_live:
                self.canvas.commit_tool()
                try:
                    palette = convert.palette_from_colours(document)
                except convert.PaletteTooLarge as too_many:
                    # The landed piece stays as its own undoable step.
                    QMessageBox.information(
                        self,
                        "Cannot convert to indexed",
                        f"{too_many}\n\nThe piece just placed added the colours "
                        "past that limit. Undo it, or choose a palette file.",
                    )
                    return
        self.convert_to_indexed_with(palette, **matching)

    def _restore_indexed_step(self, document: Document) -> bool:
        """Batch conversion uses each image's own palette, without dialogs."""
        if document.kind is not PixelKind.RGBA8:
            return False
        try:
            if refused := convert.nonplain_refusal(document):
                raise refused
            palette = document.former_palette
            if palette is None:
                raise GeometryRefusal(
                    "This image has no palette to return to: convert it on its own to choose one."
                )
            announced = commands.convert_to_indexed(document, palette)
        except convert.ConversionRefused as refused:
            raise GeometryRefusal(str(refused).splitlines()[0]) from refused
        messages = self._indexed_conversion_messages(document, len(palette), announced)
        if messages:
            name = self._docset.display_name(self._docset.active)
            session_log.log(f"{name}: {' '.join(messages)}")
        return True

    def convert_to_indexed_with(
        self,
        palette,
        *,
        strategy: convert.MatchStrategy = convert.MatchStrategy.EXACT,
        method: str = "none",
        dither: int = 0,
    ) -> bool:
        """Convert the open truecolour document onto `palette` with no dialog.
        Returns whether it converted.

        The seam `convert_to_indexed` ends in, public so tests can convert
        without driving a modal, mirroring `load_palette_path`. Matching is
        exact unless `strategy` is `CLOSEST` (`_convert_to_indexed_closest`):
        a refusal is shown rather than swallowed, and it names a count,
        because a user who converted, painted freely and now cannot get back
        will read silence as a bug rather than as the guarantee it is.
        """
        from daubed.core.convert import ConversionRefused

        document = self._document
        if document is None or document.kind is not PixelKind.RGBA8:
            return False
        if strategy is convert.MatchStrategy.CLOSEST:
            return self._convert_to_indexed_closest(palette, method, dither)
        requested = palette if palette is not None else document.former_palette
        requested_length = len(requested) if requested is not None else None
        try:
            if self.canvas.tool_is_live:
                # A dry run first, so a refusal found before the commit leaves
                # the tool live instead of landing it as a step of its own.
                convert.to_indexed(document, palette)
                self.canvas.commit_tool()
            # Can still refuse on what the commit just landed. The landed
            # piece then stays as its own undoable step, and the box names it.
            announced = commands.convert_to_indexed(document, palette)
        except ConversionRefused as refused:
            self._refuse_indexed_conversion(refused)
            return False
        self._after_palette_change()
        # A feathered selection comes back as its 50% shape, or as none.
        self._sync_selection()
        # **Named directly rather than left to `_report_warnings`**, which
        # shows `warnings[-1]` and so only happens to be right when the
        # renumbering message was the last thing appended. A second round trip
        # is deduped away, at which point `warnings[-1]` is an older, unrelated
        # message shown as though it described the conversion just performed.
        #
        # Driven both ways, including clearing: once a pixel has been moved
        # onto the lowest of its duplicates the next trip renumbers nothing,
        # and leaving the previous trip's message up would have the status bar
        # announcing a rewrite the document just proved did not happen.
        # Clearing is safe here rather than lossy because this path says only
        # two things, both composed below from this conversion alone.
        #
        # **What the conversion announced, not the memo.**
        # `former_renumbering_warning` always describes the fallback, so with
        # each layer's pre-conversion indices remembered it stays set across a
        # round trip that renumbered nothing. Reading it here would put the
        # status bar back to announcing a rewrite the document just proved did
        # not happen, which is the exact defect this block already exists to
        # prevent.
        #
        # **An appended transparent entry is read off the result**, not added
        # to the conversion's warnings: it is nothing worth keeping in
        # `document.warnings`. Both paths report it: the remembered-palette
        # path has no dialog to have said it, and after the dialog it confirms
        # what the dialog's line promised.
        messages = self._indexed_conversion_messages(document, requested_length, announced)
        if messages:
            self._show_status_message(" ".join(messages), 8000)
        else:
            self.statusBar().clearMessage()
        return True

    @staticmethod
    def _indexed_conversion_messages(document, requested_length, announced) -> list[str]:
        messages = list(announced)
        if requested_length is not None and len(document.palette) > requested_length:
            messages.append(TRANSPARENT_ENTRY_ADDED.format(index=requested_length))
        return messages

    def _refuse_indexed_conversion(self, refused, *, nearest: bool = False) -> None:
        if isinstance(refused, convert.GroupBlendRefused):
            advice = "\n\nSet the layer group to 100% opacity and Pass Through in the Layers panel."
        elif isinstance(refused, convert.LayerBlendRefused):
            # Flatten Image refuses one layer, and on an animation it merges every
            # frame into one still, so it is offered only for a still stack.
            layers = self._document.layers
            flatten = (
                ", or run Image > Flatten Image to keep the look in one layer"
                if len(layers) > 1 and all(layer.frame is None for layer in layers)
                else ""
            )
            them = "them" if refused.others else "it"
            advice = f"\n\nSet {them} to 100% opacity and Normal in the Layers panel{flatten}."
        elif nearest:
            # Nearest colour's refusals already say what to do about them.
            advice = ""
        else:
            advice = (
                "\n\nRecolour those pixels to colours that are in the palette, "
                "or leave the image as truecolour."
            )
        QMessageBox.information(self, "Cannot convert to indexed", f"{refused}{advice}")

    def _convert_to_indexed_closest(self, palette, method: str, dither: int) -> bool:
        """`convert_to_indexed_with` under Nearest colour, in the order
        `_remap_palette` takes for its reasons: everything it can refuse is
        found by `closest_precheck` before a live tool lands, and the search
        runs exactly once, after it. Clear pixels against a full palette with
        no transparent entry take the Doom picture transparent index from
        Settings.

        A refusal only the landed piece brings shows the same box and leaves
        the piece as its own step; a cancelled error diffusion records nothing.
        """
        document = self._document
        hole = self.doom_picture_transparent_index
        try:
            plan = convert.closest_precheck(document, palette, hole)
            if self.canvas.tool_is_live:
                self.canvas.commit_tool()
                # The landed piece can change what moves, or refuse on its own.
                plan = convert.closest_precheck(document, palette, hole)
            self._run_closest_conversion(document, palette, method, dither, hole)
        except convert.ConversionRefused as refused:
            self._refuse_indexed_conversion(refused, nearest=True)
            return False
        except Cancelled:
            # The layers were built into new arrays, so nothing reached the
            # document and there is nothing to undo.
            return False
        self._after_palette_change()
        self._sync_selection()
        messages = []
        if plan.changed_pixels:
            noun = "pixel" if plan.changed_pixels == 1 else "pixels"
            messages.append(NEAREST_MOVED.format(count=f"{plan.changed_pixels:,} {noun}"))
        if plan.appended_at is not None:
            messages.append(TRANSPARENT_ENTRY_ADDED.format(index=plan.appended_at))
        if plan.hole_index is not None:
            messages.append(HOLE_MADE_TRANSPARENT.format(index=plan.hole_index))
        if messages:
            self._show_status_message(" ".join(messages), 8000)
        else:
            self.statusBar().clearMessage()
        return True

    def _run_closest_conversion(self, document, palette, method, dither, hole) -> None:
        """The conversion itself, behind a progress dialog when the method is
        an error diffusion, holding `_operation_running` meanwhile for the
        reason `_prepare_remap` gives."""
        options = {
            "strategy": convert.MatchStrategy.CLOSEST,
            "method": method,
            "dither": dither,
            "hole_index": hole,
        }
        if method not in error_diffusion.KERNELS or not dither:
            commands.convert_to_indexed(document, palette, **options)
            return
        running_before = self._operation_running
        self._operation_running = True
        try:
            with progress.open_progress(self, "Convert to Indexed") as reporter:
                commands.convert_to_indexed(document, palette, progress=reporter, **options)
        finally:
            self._operation_running = running_before

    def _after_palette_change(self) -> None:
        """A palette edit or a conversion moves everything a panel shows."""
        self.canvas.invalidate()
        self._hand_out_document(self._document)
        self._refresh_title()
        self._update_readouts()
        self._update_document_actions()
        self._report_warnings(self._document)

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def undo(self) -> None:
        """Step a live tool back, or cancel it, or failing both, undo.

        **Not more than one of these in the same press.** Cancelling a
        floating Move or Paste used to run unconditionally, followed by
        always popping the real undo stack too, so a single Ctrl+Z right
        after a Paste silently undid the previous real edit as well:
        reproduced, not assumed, before this was written this way.
        `step_back_or_cancel` already resolves to exactly one of "reverted a
        drag", "discarded the paste/lift outright" or "did neither"; only the
        last of those falls through to real history.
        """
        if self._document is None:
            return
        # A History panel jump is one op, and each undo in it adds to its phases.
        with contextlib.nullcontext() if self._rewinding else perf_trace.op("undo"):
            with perf_trace.inner_phase("history"):
                stepped = self.canvas.step_back_or_cancel()
            if stepped:
                with perf_trace.inner_phase("refresh"):
                    self._after_history_change()
                if not self._rewinding:
                    session_log.log("Undo (tool step)")
                return
            if not self._document.history.can_undo:
                return
            self._suspend_effect_brush_preview()
            with perf_trace.inner_phase("history"):
                item = self._document.history.undo(self._document)
            with perf_trace.inner_phase("refresh"):
                if item is not None:
                    self.layers_panel.reveal_active()
                self._after_history_change(damage=None if item is None else item.damage)
            if item is not None and not self._rewinding:
                session_log.log(f"Undo: {item.description}")

    def redo(self) -> None:
        """Step a live tool forward, or failing that, redo.

        `undo`'s mirror, including the one-tier-per-press rule. See there for
        why resolving to exactly one of these is what keeps a keypress from
        quietly moving two things at once.

        **A Redo no longer discards a floating piece, which is what it used to
        do.** It called `cancel_stroke` first, so Ctrl+Y threw away an
        uncommitted piece; left that way, a Redo could un-discard a piece and
        the very next one would destroy it again. So a press with a piece
        floating and nothing to step forward does nothing at all, and the
        greyed action carries the reason in its status tip.
        """
        if self._document is None:
            return
        with contextlib.nullcontext() if self._rewinding else perf_trace.op("redo"):
            with perf_trace.inner_phase("history"):
                stepped = self.canvas.step_forward()
            if stepped:
                with perf_trace.inner_phase("refresh"):
                    self._after_history_change()
                if not self._rewinding:
                    session_log.log("Redo (tool step)")
                return
            if not self._document.history.can_redo:
                return
            # Shows nothing, so it ends as it does before any other document command.
            self.canvas.end_empty_placement()
            if self.canvas.tool_is_live or self.canvas.tool_can_step_back:
                return
            self._suspend_effect_brush_preview()
            with perf_trace.inner_phase("history"):
                item = self._document.history.redo(self._document)
            with perf_trace.inner_phase("refresh"):
                if item is not None:
                    self.layers_panel.reveal_active()
                self._after_history_change(damage=None if item is None else item.damage)
            if item is not None and not self._rewinding:
                session_log.log(f"Redo: {item.description}")

    def rewind_to(self, target: int) -> None:
        """Undo or redo until `target` edits are applied.

        **Composed from `undo` and `redo` rather than reaching into the
        stack.** Those two cancel a live stroke first and refresh everything an
        item can have moved, so a click in the History panel and Ctrl+Z run
        exactly the same code. A loop that called `history.undo` directly would
        be a second implementation of rewinding, and it would be the one
        missing the half of the program that is not pixels.

        **The tool tier is resolved up front, and the redo loop would otherwise
        never terminate.** That loop turns on `len(undo_items())`, which a
        tool-level step does not move: it used to end regardless because the
        first `redo()` consumed a live tool by cancelling it, and `redo` no
        longer does that. Both halves of the tier have to go: a floating piece,
        and a step held for a Redo with nothing floating, which is the case a
        cancel alone does not reach because there is nothing live to cancel.

        A jump in the History panel is an outright discard, like Escape, so
        this is the plain `cancel_stroke` rather than the step-back one.
        """
        if self._document is None:
            return
        with perf_trace.op("history-jump"):
            self._rewind_steps(target)

    def _rewind_steps(self, target: int) -> None:
        if self.canvas.cancel_stroke():
            with perf_trace.inner_phase("refresh"):
                self._after_history_change()
        self.canvas.forget_step_history()
        history = self._document.history
        start = len(history.undo_items())
        self._rewinding = True
        try:
            while len(history.undo_items()) > target and history.can_undo:
                self.undo()
            while len(history.undo_items()) < target and history.can_redo:
                self.redo()
        finally:
            self._rewinding = False
        reached = len(history.undo_items())
        if reached != start:
            top = history.undo_description or "start"
            session_log.log(f"History: rewound to step {reached} ({top})")
        # The jump ended any re-tune window, which a click on the current row
        # leaves no undo or redo to refresh Enter for.
        self._update_selection_actions()

    def _record_across(self, description: str, marks) -> None:
        """Remember one run over several images for Undo Across Images.

        `marks` pairs each entry the run reached with its top undo item from
        before its share of the run, taken inside `_with_entry_active` after
        the commit there. An entry whose top has moved is a member, its new
        top the run's item; a refusal, a no-op or a rollback left the mark on
        top, so that image is not. Fewer than two members records nothing.
        """
        open_entries = {entry.uid for entry in self._docset}
        members = []
        for entry, mark in marks:
            if entry.uid not in open_entries:
                continue
            top = _undo_top(entry.document)
            if top is not None and top is not mark:
                members.append((entry.uid, top))
        self._across.record(description, members)

    def _record_script_across(self, outcome) -> None:
        """`_record_across` for a script or console run: each changed
        image's top is already the run's one folded item."""
        by_document = {id(entry.document): entry for entry in self._docset}
        changed = [by_document[id(d)] for d in outcome.changed if id(d) in by_document]
        self._record_across(
            outcome.label or f'Script "{outcome.title}"',
            [(entry, None) for entry in changed],
        )

    def _across_stack(self, uid):
        """The open entry `uid`'s history, or None once it is closed."""
        entry = next((entry for entry in self._docset if entry.uid == uid), None)
        return None if entry is None else entry.document.history

    def _across_name(self, uid) -> str:
        entry = next((entry for entry in self._docset if entry.uid == uid), None)
        return "an image" if entry is None else self._docset.display_name(entry)

    def _across_state(self, undo: bool):
        """`(verdict, refusal)` for Undo (`undo`) or Redo Across Images; the
        refusal is "" when a press would act now."""
        ledger = self._across
        verdict = (ledger.undo_verdict if undo else ledger.redo_verdict)(self._across_stack)
        if verdict.record is None:
            return verdict, NOTHING_TO_UNDO_ACROSS if undo else NOTHING_TO_REDO_ACROSS
        if verdict.blocked_by is not None:
            blocked = UNDO_ACROSS_BLOCKED if undo else REDO_ACROSS_BLOCKED
            return verdict, blocked.format(
                name=self._across_name(verdict.blocked_by), run=verdict.record.description
            )
        # Not `tool_is_live`: Move Selection is live at rest with nothing to land.
        if self.canvas.tool_has_uncommitted_change:
            return verdict, ACROSS_HELD_BY_PIECE
        if self._operation_running:
            return verdict, ACROSS_BUSY
        return verdict, ""

    def _update_across_actions(self) -> None:
        """Label, enable and explain Undo and Redo Across Images.

        A held tool step with nothing live greys neither: the press drops it
        first, as a History panel jump does."""
        for key, undo, base, tip in (
            ("edit-undo-across", True, UNDO_ACROSS_TEXT, UNDO_ACROSS_TIP),
            ("edit-redo-across", False, REDO_ACROSS_TEXT, REDO_ACROSS_TIP),
        ):
            action = self._actions.get(key)
            if action is None:
                continue
            verdict, refusal = self._across_state(undo)
            if verdict.can_act:
                verb = "Undo" if undo else "Redo"
                run = verdict.record.description.replace("&", "&&")
                action.setText(f"{verb} {run} on {_plural(len(verdict.keys), 'Image')}")
            else:
                action.setText(base)
            action.setEnabled(not refusal)
            action.setStatusTip(refusal or tip)

    def undo_across(self) -> None:
        """Undo the newest run over several images on every image it changed."""
        self._walk_across(undo=True)

    def redo_across(self) -> None:
        """Redo the run over several images most recently undone with
        `undo_across`, on every image it changed."""
        self._walk_across(undo=False)

    def _walk_across(self, *, undo: bool) -> None:
        """One across press: each member image's own undo (or redo), under
        `_with_entry_active` as a geometry run edits a non-active image.

        No transaction: a raise on one image is reported and the walk goes on
        to the rest, and since each member is judged by where its item sits,
        the next press retries only the image that failed. Plain Undo, Redo
        and the History panel stay per image.
        """
        verdict, refusal = self._across_state(undo)
        if refusal:
            self._show_status_message(refusal, 5000)
            return
        # A history jump on the active image, like a History panel click: an
        # open stroke would otherwise record against the pre-walk pixels.
        if self.canvas.cancel_stroke():
            self._after_history_change()
            verdict, refusal = self._across_state(undo)
            if refusal:
                self._show_status_message(refusal, 5000)
                return
        self.canvas.forget_step_history()
        entries = {entry.uid: entry for entry in self._docset}
        record = verdict.record
        walked = []
        failures = []

        def step(entry):
            history = entry.document.history
            try:
                (history.undo if undo else history.redo)(entry.document)
            except Exception as error:
                # Returned, so the sandwich still puts the original entry back.
                return error
            return None

        self._operation_running = True
        try:
            for key in verdict.keys:
                entry = entries[key]
                error = self._with_entry_active(entry, lambda entry=entry: step(entry))
                if error is not None:
                    failures.append((entry, error))
                    continue
                walked.append(entry)
        finally:
            self._operation_running = False
        if walked:
            (self._across.mark_undone if undo else self._across.mark_redone)(record)
        self._after_history_change()
        verb = "Undo" if undo else "Redo"
        short = f"{verb} across images: {record.description} ({_plural(len(walked), 'image')})"
        if failures:
            failed = "; ".join(
                f"{self._docset.display_name(entry)}: {error}" for entry, error in failures
            )
            short += f". Failed on {failed}"
            session_log.warning(short)
        else:
            session_log.log(short)
        self._show_status_message(short, 8000)

    def _after_history_change(self, damage=None) -> None:
        """Everything an undo or redo can have moved.

        Deliberately unconditional and deliberately broad for the panels: an
        item can change pixels, the layer list, the active index, the palette,
        the selection and the document kind, and working out which from here
        would be a second implementation of what the item already knows. The
        compositor's own fingerprint keeps the redraw honest.

        **Narrow for the canvas only when the item vouches for it.** `damage`
        is the applied item's own `(layer uid, rect)` claim; with one, the
        canvas recomposites that rect alone, acknowledged against the layer
        the item has just touched. Without one, or when the uid no longer
        resolves, it is the whole canvas. A pixel diff's undo on a 5000x5000
        truecolour image was otherwise one full recomposite per press, over
        200 ms for a stroke-sized change.

        **`sync_document_size` lives here, not on a geometry-only path.**
        Undo of a crop changes the size too, and this is the one hook every
        history change already reaches, geometry or not.
        """
        self._invalidate_for(damage)
        self.canvas.sync_document_size()
        self._note_edge_wrap()
        self._sync_selection()
        self._sync_offset_marker()
        self._sync_offsets_dialog()
        self._hand_out_document(self._document)
        self._update_readouts()
        # After `_update_readouts`, which blanks the cursor readouts: an undo
        # that repaints the pixel under a still pointer should leave the new
        # colour showing, not an empty box.
        self._refresh_cursor_readout()
        self._update_document_actions()
        self._refresh_title()

    def _invalidate_for(self, damage) -> None:
        """Invalidate the canvas for an applied item's `damage` claim.

        A pixel claim `(uid, rect)` narrows to that rect, acknowledged against
        the layer. A `StructuralDamage` whose every layer `is_invisible`
        acknowledges the list change and redraws nothing: Add Layer on a
        5000x5000 stack was otherwise a full recomposite of seconds for a
        picture that did not change. A `FieldDamage` (opacity, blend mode,
        visibility) redraws only the layer's coverage, which the compositor
        finds, and a `FieldsDamage` each of its layers' coverage, one
        acknowledgement per layer. Anything else is the whole canvas.
        """
        document = self._document
        if isinstance(damage, FieldsDamage):
            indices = [document.layer_index_by_uid(uid) for uid in damage.uids]
            if None in indices:
                self.canvas.invalidate()
            else:
                for index in indices:
                    self.canvas.invalidate(field_change=document.layers[index])
            return
        if isinstance(damage, FieldDamage):
            index = document.layer_index_by_uid(damage.uid)
            if index is None:
                self.canvas.invalidate()
            else:
                self.canvas.invalidate(field_change=document.layers[index])
            return
        if isinstance(damage, StructuralDamage):
            layers = damage.arrived + damage.left
            if all(layer.is_invisible(document.palette) for layer in layers):
                self.canvas.invalidate(inserted=damage.arrived, removed=damage.left)
            else:
                self.canvas.invalidate()
            return
        layer = None
        if damage is not None:
            uid, rect = damage
            index = document.layer_index_by_uid(uid)
            if index is not None:
                layer = document.layers[index]
        if layer is None:
            self.canvas.invalidate()
        else:
            # After the item's touch(), which the acknowledgement records.
            self.canvas.invalidate(rect, accounts_for=layer)

    def _invalidate_for_last_edit(self) -> None:
        """`_invalidate_for` the edit on top of the undo stack, for the menu
        and Layers panel paths, which record through a command rather than
        applying an item. If the call recorded nothing the top item is an
        older one, and its claim cannot match: the compositor's prediction
        replays it on the fingerprint of the last composite, so a stale claim
        misses and falls back to the full recomposite, never to stale pixels.
        """
        if self._document is None:
            return
        items = self._document.history.undo_items()
        self._invalidate_for(items[-1].damage if items else None)

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def select_all(self) -> None:
        if self._document is None:
            return
        commands.set_selection(
            self._document,
            Selection.all_of(self._document.size),
            description="Select All",
        )
        self._after_selection_change()

    def _select_all_command(self) -> None:
        """Edit > Select All: `select_all`, recorded into a running macro."""
        if self._document is None:
            return
        self.select_all()
        self._macro_recorder.note_command("edit-select-all")

    def _deselect_command(self) -> None:
        """Edit > Deselect: `deselect`, recorded into a running macro. Only
        reachable with nothing to clear while recording, so say so then."""
        document = self._document
        if document is None:
            return
        if document.selection is None and not self.canvas.tool_is_live:
            self._show_status_message("Nothing is selected.", 3000)
        self.deselect()
        self._macro_recorder.note_command("edit-deselect")

    def _invert_selection_command(self) -> None:
        """Edit > Invert Selection, recorded into a running macro."""
        if self._document is None:
            return
        self.canvas.commit_tool()
        self._run_selection_command("edit-invert-selection", {})

    def _select_colour_command(self) -> None:
        """Edit > Select by Colour: a colour and the wand's tolerance group."""
        self._open_selection_command(
            "edit-select-colour", self.region_command_values("edit-select-colour")
        )

    def _select_palette_range_command(self) -> None:
        """Edit > Select Palette Range: an inclusive index range."""
        self._open_selection_command(
            "edit-select-palette-range",
            self.region_command_values("edit-select-palette-range"),
        )

    def region_command_values(self, command_id: str) -> dict:
        """The values a region command's dialog opens with, from the menu or
        the macro editor's Add: this session's last ones, else
        `region_command_defaults`."""
        values = self._region_values.get(command_id)
        if values is not None:
            return dict(values)
        return self.region_command_defaults(command_id)

    def region_command_defaults(self, command_id: str) -> dict:
        """What a region command's dialog opens with when nothing is
        remembered, and what its Restore Defaults puts back: for Select by
        Colour the primary colour and the wand's current tolerance and Alpha
        mode, else the schema defaults."""
        values = self._region_defaults(command_id)
        if command_id == "edit-select-colour":
            from daubed.core.match_options import (
                ALPHA_MODE_OPTION,
                CHANNEL_LIMIT_OPTIONS,
                PER_CHANNEL_OPTION,
                TOLERANCE_OPTION,
            )
            from daubed.ops.macro_commands import COLOUR_OPTION

            values[COLOUR_OPTION] = tuple(self.colours_panel.primary_color)
            wand = self._tools.get("wand")
            if wand is None:
                from daubed.tools import TOOL_CLASSES

                wand = TOOL_CLASSES["wand"]()
                self._apply_default_options("wand", wand)
            for name in (
                ALPHA_MODE_OPTION, TOLERANCE_OPTION, PER_CHANNEL_OPTION, *CHANNEL_LIMIT_OPTIONS
            ):
                values[name] = wand.option(name)
        return values

    @staticmethod
    def _region_defaults(command_id: str) -> dict:
        from daubed.ops.macro_commands import MACRO_COMMANDS

        return {option.name: option.default for option in MACRO_COMMANDS[command_id].options}

    def _open_selection_command(self, command_id: str, values: dict) -> None:
        document = self._document
        if document is None:
            return
        from daubed.ops.macro_commands import MACRO_COMMANDS
        from daubed.ui.selection_command_dialog import SelectionCommandDialog

        self.canvas.commit_tool()
        refusal = MACRO_COMMANDS[command_id].refusal(document, values)
        if refusal:
            self._show_status_message(refusal, 8000)
            return
        dialog = SelectionCommandDialog(
            command_id, document, values, self._on_selection_preview, self,
            defaults=self.region_command_defaults(command_id),
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        values = dialog.values()
        self._region_values[command_id] = values
        self._run_selection_command(command_id, values)

    def _run_selection_command(self, command_id: str, values: dict) -> bool:
        """Run a region command through the same `MacroCommand.run` a macro
        replay calls, then record it. One that leaves nothing selected says
        why and records nothing. One that changes nothing here still records,
        as Select All does: on another image it may be the step that sets the
        region, and dropping it would let later steps reach the whole layer."""
        from daubed.ops.macro_commands import MACRO_COMMANDS, RegionEmpty

        document = self._document
        command = MACRO_COMMANDS[command_id]
        refusal = command.refusal(document, values)
        if refusal:
            self._show_status_message(refusal, 8000)
            return False
        try:
            changed = command.run(document, dict(values))
        except RegionEmpty as empty:
            self._show_status_message(f"{empty.reason}.", 8000)
            return False
        if changed:
            self._after_selection_change()
        self._macro_recorder.note_command(command_id, values)
        return changed

    def deselect(self) -> None:
        """Clear the selection. Also what Escape on the canvas asks for.

        Safe to call with nothing selected: the command declines to record a
        no-op, so a stray Escape does not fill the undo stack with steps that
        do nothing when taken.

        **A floating piece lands first.** Deselecting is a statement about
        being finished with the region, and dropping uncommitted pixels on the
        way would be a data loss the user asked for nothing of the sort.

        **That deliberately costs two undo steps, and it is not the "one
        gesture, two presses" defect it resembles.** The Move commit records
        the move; this records the deselect. Two things really did happen, and
        the first Ctrl+Z putting the moved selection back before the second
        takes the move itself is the honest reading of that. The defect the
        move avoids is different in kind: there, one drag would have produced a
        second item that *does nothing visible* when taken.
        """
        if self._document is None:
            return
        self.canvas.commit_tool()
        commands.set_selection(self._document, None, description="Deselect")
        self._after_selection_change()

    def feather_selection(self) -> None:
        """Soften the selection's edge by a radius the user picks.

        **A floating piece lands first**, as in `deselect()`, so the feather
        applies to the selection the user can see, and the land and the
        feather are two undo steps.

        Refuses, recording nothing, when the feather would leave nothing
        selected (recording that would deselect) or change nothing (Select
        All, whose every edge is the image's). A feather leaving nothing at
        50% is allowed, as in Photoshop, with Photoshop's warning.

        The dialog previews the feathered outline live (computed on the GUI
        thread, as Select by Colour's is); the final run on OK is the one
        with Cancel.

        **The blur runs through a progress dialog**, as a `long_running`
        operation does in `_apply_operation`, and under the same reentrancy
        guard. A Cancel records nothing and leaves the selection as it was.
        """
        if self._operation_running:
            return
        self._operation_running = True
        try:
            self._feather_selection()
        finally:
            self._operation_running = False

    def _feather_selection(self) -> None:
        document = self._document
        if document is None:
            return
        self.canvas.commit_tool()
        selection = document.selection
        if selection is None:
            return
        if document.palette is not None:
            self._show_status_message(FEATHER_SELECTION_INDEXED, 8000)
            return
        from daubed.ops.macro_commands import MACRO_COMMANDS, RegionEmpty
        from daubed.ui.selection_command_dialog import SelectionCommandDialog

        command_id = "edit-feather-selection"
        dialog = SelectionCommandDialog(
            command_id, document, self.region_command_values(command_id),
            self._on_selection_preview, self,
            defaults=self.region_command_defaults(command_id),
        )
        if dialog.exec_() != QDialog.Accepted:
            return
        values = dialog.values()
        self._region_values[command_id] = values
        # The same `run` a macro step replays, so the two cannot drift.
        with progress.open_progress(self, "Feather Selection") as reporter:
            try:
                changed = MACRO_COMMANDS["edit-feather-selection"].run(
                    document, values, reporter
                )
            except Cancelled:
                return
            except RegionEmpty:
                self._show_status_message(FEATHER_SELECTION_NOTHING_LEFT, 8000)
                return
        if not changed:
            self._show_status_message(FEATHER_SELECTION_NO_EDGE, 5000)
            return
        self._after_selection_change()
        self._macro_recorder.note_command("edit-feather-selection", values)
        # After the readout `_after_selection_change` pushes, or it would
        # replace this at once.
        if document.selection is not None and document.selection.pixel_count == 0:
            self._show_status_message(FEATHER_SELECTION_BELOW_HALF, 8000)

    # ------------------------------------------------------------------
    # Clipboard
    # ------------------------------------------------------------------

    def copy(self) -> bool:
        """Put the selected pixels on the clipboard. Returns whether it did.

        **Native pixels, in the document's own kind.** An indexed copy holds
        indices and the palette they mean something in, so a Copy and Paste
        inside one image is an exact index copy: no colour matching happens
        anywhere near it, which matters because a Doom palette's
        transparent index (usually 247, which repeats the black at index 0) can duplicate
        an opaque colour.

        An RGBA image also goes on the *system* clipboard, best effort, so
        other programs can receive it. That side is interop and is deliberately
        never read back in preference to the native block.

        Each Copy also joins the clipboard history (Edit ▸ Paste from History).
        """
        block = self._copy("Copy")
        if block is None:
            return False
        session_log.log(f"Copy: {block.pixels.shape[1]}x{block.pixels.shape[0]}")
        return True

    def _copy(self, verb: str) -> clipboard.PixelBlock | None:
        """`copy()`, recording `verb` ("Cut" or "Copy") on the history entry.
        Returns the block just lifted, or None if nothing was copied.

        Apart from `copy()` because that is a slot, and `triggered` would hand
        a keyword parameter its `checked` flag.
        """
        if self._document is None or self._document.selection is None:
            return None
        try:
            block = clipboard.lift(self._document, self._document.selection)
        except ValueError as error:
            self._show_status_message(str(error), 5000)
            return None
        source = self._path.name if self._path is not None else ""
        entry = self._clipboard.put(block, verb=verb, source=source)
        self._offer_to_system_clipboard(entry.block)
        self._update_clipboard_actions()
        return block

    def cut(self) -> bool:
        """Copy the selection, then fill the area with what "empty" means here.

        Refuses on an indexed palette with no transparent entry, with the
        reason in the status bar rather than silently: there is no colour
        meaning "empty" in such a palette, and index 0 is a colour like any
        other.
        """
        if self._document is None or self._document.selection is None:
            return False
        # Checked here as well as in the action's enabled state: a writable
        # layer is a precondition of the edit rather than a fact about a menu,
        # and the two answers must not be able to differ. The transparent-
        # index refusal just below is *not* mirrored in the enabled state
        # (`_update_clipboard_actions` explains why), so this branch is the
        # one a user actually reaches by clicking.
        writable, reason = self._active_layer_writable()
        if not writable:
            self._show_status_message(reason, 5000)
            return False
        try:
            value = clipboard.empty_value(self._document)
        except ValueError:
            self._show_status_message(NO_EMPTY_TO_CUT_TO, 5000)
            return False
        # The lifted block, not the holder's newest: a dedupe keeps an older
        # entry, and only the block just lifted is sure to sit where the cut is.
        block = self._copy("Cut")
        if block is None:
            return False
        layer = self._document.active_layer
        before = layer.clone_content()
        rect = clipboard.erase(layer, block, value)
        layer.touch()
        self.canvas.invalidate(rect, layer)
        commands.record_snapshot_and_selection(
            self._document,
            before,
            self._document.active_index,
            None,
            description="Cut",
        )
        self._after_stroke()
        return True

    def _floating_paste(self) -> bool:
        """Whether Move is floating a pasted piece. Only the active tool can
        be, since a tool switch lands whatever was floating."""
        tool = self._tools.get("move")
        return self._document is not None and tool is not None and tool.holds_paste

    def _floating_max_index(self) -> int | None:
        """The highest index Move's floating piece holds, lifted or pasted, or
        None. Only the active tool can float one, as `_floating_paste` says."""
        tool = self._tools.get("move")
        if self._document is None or tool is None:
            return None
        return tool.floating_max_index

    def erase_selection(self) -> bool:
        """Erase the selected pixels the way the Eraser would, keeping the selection.

        **A floating piece lands first**, as in `deselect()`, so Delete erases
        the moved pixels where they now sit: the landed piece becomes the
        selection. That costs two undo steps, one per thing that happened.

        Refuses, like Cut, on a locked or hidden layer and on a palette with
        no transparent index, the second out loud since the action is not
        greyed for it.

        **A fresh paste with nothing selected is dropped instead**, as Escape
        drops it: there is no selection to erase, and the pixels are still on
        the clipboard, so nothing is lost. Like Escape, it is not redoable.
        """
        if self._document is None:
            return False
        if self._document.selection is None:
            if not self._floating_paste():
                return False
            self.canvas.cancel_stroke()
            self._after_stroke()
            return True
        # Refusals come before the commit, so a refused Delete lands nothing.
        writable, reason = self._active_layer_writable()
        if not writable:
            self._show_status_message(reason, 5000)
            return False
        if not self._document.can_add_blank_layer():
            self._show_status_message(NO_EMPTY_TO_ERASE_TO, 5000)
            return False
        self.canvas.commit_tool()
        selection = self._document.selection
        if selection is None:
            return False

        layer = self._document.active_layer
        before = layer.clone_content()
        rect = clipboard.erase_selection(self._document, selection)
        if rect.is_empty:
            return False
        layer.touch()
        self.canvas.invalidate(rect, layer)
        commands.record_snapshot(
            self._document,
            before,
            self._document.active_index,
            description="Erase Selection",
        )
        self._after_stroke()
        return True

    def paste(self) -> bool:
        """Drop the clipboard in as a floating piece, and hand it to Move.

        **Floating rather than landed**, which is the whole answer to the
        question that once kept these three commands greyed: a paste
        with no selection had no obvious offset. A native copy keeps its
        document-space origin when it intersects this image; otherwise it
        starts at the selection's origin, or the document's. An external image
        has no copied coordinates and always uses that fallback.

        A piece already floating is committed first. Two floating pieces would
        be a second concept for no gain, and dropping the first silently would
        lose it with no history item to bring it back.

        Which of the two clipboards is read is `_prefer_native_clipboard`'s
        question. See there for why owning the system one is what decides it.
        """
        if self._document is None:
            return False
        prefer_origin = self._prefer_native_clipboard()
        if prefer_origin:
            source = self._clipboard.block
        else:
            source = image_to_block(QApplication.clipboard().image(), Point(0, 0))
        if source is None:
            return False
        return self._paste_block(source, prefer_origin=prefer_origin)

    def _paste_block(self, source, *, prefer_origin: bool = True) -> bool:
        """Float `source` in for Move, converted for this document. The half of
        Paste after choosing what to paste, shared with Paste from History."""
        if self._document is None:
            return False
        block = self._adapt_or_offer_conversion(source)
        if block is None:
            return False
        # After the conversion offer, whose prompt is the user's time, not the op's.
        with perf_trace.op("paste"):
            return self._float_pasted_block(block, prefer_origin=prefer_origin)

    def _float_pasted_block(self, block, *, prefer_origin: bool) -> bool:
        self.canvas.commit_tool()
        self.select_tool("move")
        tool = self._tools.get("move")
        context = self.canvas.tool_context()
        if tool is None or context is None:
            return False

        selection = self._document.selection
        origin = (
            selection.bounds.top_left if selection is not None else Point(0, 0)
        )
        if prefer_origin and not block.rect.intersect(self._document.rect).is_empty:
            origin = block.origin
        # A refusal is reported by the tool itself, naming the layer and why.
        with perf_trace.inner_phase("adopt"):
            adopted = tool.adopt(context, block.moved_to(origin))
        if not adopted:
            return False
        self._after_stroke()
        return True

    def paste_history_entry(self, serial: int) -> bool:
        """Paste the history entry `serial`, making it the current copy.

        **Promoted first, and offered again once it has pasted**, so the
        system clipboard, its token and a following plain Paste all agree this
        is what was last copied. The paste reads the native block, never the
        RGBA offered, so offering afterwards loses nothing, and a declined or
        refused paste leaves another program's copy on the system clipboard.
        The promotion stands either way.

        Undo is ordinary Paste's. The reorder is not an undo item: the history
        is not document state, and taking back a paste must not reshuffle it.
        """
        if self._document is None:
            return False
        try:
            entry = self._clipboard.promote(serial)
        except KeyError:
            return False
        pasted = self._paste_block(entry.block)
        if pasted:
            self._offer_to_system_clipboard(entry.block)
        self._update_clipboard_actions()
        return pasted

    def clear_clipboard_history(self) -> None:
        """Forget every held entry, and our copy on the system clipboard.

        **The system clipboard is cleared only while it still shows our copy**:
        it carries our token, or, when the token could not be read back, the
        very image we offered. Left there, a plain Paste after Clear would read
        our own RGBA copy back through colour matching, which can land a pixel
        on the wrong one of two indices sharing a colour. Anything else on it
        belongs to another program and is left alone.
        """
        self._clipboard.clear()
        if self._system_clipboard_shows_our_copy():
            QApplication.clipboard().clear()
        self._clipboard_token = None
        self._clipboard_tokenless_image = None
        self._update_clipboard_actions()

    def _system_clipboard_shows_our_copy(self) -> bool:
        """Whether the system clipboard still holds the copy we last offered."""
        token = self._clipboard_token
        if token is not None:
            return system_clipboard_token() == token
        offered = self._clipboard_tokenless_image
        if offered is None or not system_clipboard_has_image():
            return False
        # Pixels, not a changed-signal flag, whose delivery is as platform-bound as the token.
        # Premultiplied, so a round trip that zeroes invisible pixels' RGB still matches.
        target = QImage.Format_RGBA8888_Premultiplied
        current = QApplication.clipboard().image().convertToFormat(target)
        return current == offered.convertToFormat(target)

    def _build_clipboard_history_menu(self, parent: QMenu) -> None:
        """Edit ▸ Paste from History, rebuilt on every open like Open Recent.

        Its row's action carries the command id, so the keybind editor lists
        it and its key (`Ctrl+Shift+V`) pops the same menu at the canvas.
        A click or Return on a submenu row opens the submenu without emitting
        `triggered` (measured offscreen with Qt 5.15.14), so the slot runs
        only from the key.
        """
        menu = _add_submenu(parent, "Paste from &History...", PASTE_FROM_HISTORY_TIP)
        self._clipboard_history_menu = menu
        row = menu.menuAction()
        self._apply_keybind_to(row, "edit-paste-from-history")
        row.triggered.connect(self._pop_clipboard_history)
        self._actions["edit-paste-from-history"] = row
        # Parented to the window, not the menu, so a rebuild's `clear()`
        # detaches it rather than deleting it.
        self._clear_clipboard_history_action = QAction("&Clear Clipboard History", self)
        clear_action = self._clear_clipboard_history_action
        self._apply_keybind_to(clear_action, "edit-clear-clipboard-history")
        clear_action.setStatusTip(CLEAR_CLIPBOARD_HISTORY_TIP)
        clear_action.triggered.connect(self.clear_clipboard_history)
        self._actions["edit-clear-clipboard-history"] = clear_action
        menu.aboutToShow.connect(self._rebuild_clipboard_history_menu)
        self._rebuild_clipboard_history_menu()

    def _rebuild_clipboard_history_menu(self) -> None:
        """One row per held entry, newest first, then Clear.

        The newest row is ticked only while it is what plain Paste would read,
        so the menu never claims Ctrl+V pastes an entry while another
        program's image is the one it will take.
        """
        menu = self._clipboard_history_menu
        menu.clear()
        has_document = self._document is not None
        current = self._prefer_native_clipboard()
        entries = self._clipboard.entries
        live = {entry.serial for entry in entries}
        for serial in [serial for serial in self._clip_thumbnails if serial not in live]:
            del self._clip_thumbnails[serial]
        for position, entry in enumerate(entries):
            action = menu.addAction(clipboard_history_label(position, entry))
            icon = self._clip_thumbnails.get(entry.serial)
            if icon is None:
                icon = self._clip_thumbnails[entry.serial] = clip_thumbnail(entry.block)
            action.setIcon(icon)
            action.setCheckable(True)
            action.setChecked(position == 0 and current)
            action.setEnabled(has_document)
            action.setStatusTip(clipboard_history_tip(entry))
            action.triggered.connect(
                lambda _checked=False, serial=entry.serial: self.paste_history_entry(serial)
            )
        if self._clipboard.entries:
            menu.addSeparator()
        menu.addAction(self._clear_clipboard_history_action)

    def _pop_clipboard_history(self) -> None:
        """Show the history menu at the pointer when it is over the canvas,
        otherwise at the canvas's centre."""
        if self._clipboard.is_empty:
            return
        canvas = self.canvas
        local = canvas.mapFromGlobal(QCursor.pos())
        if not canvas.rect().contains(local):
            local = canvas.rect().center()
        self._clipboard_history_menu.popup(canvas.mapToGlobal(local))

    def copy_selection(self) -> bool:
        """Put the selection's *shape* on the clipboard as text, no pixels.

        Distinct from `copy()`: that puts the pixels under the selection on
        the clipboard, in this program's own kind and as RGBA for other
        programs. This puts the region itself, as the polygon-list JSON
        `core/selection_json.py` builds, so the same shape can be pasted back
        onto a different image entirely, which a pixel copy cannot do once
        the source and target differ in size or content.

        Plain `setText`, matching the other plain-text clipboard writers in
        this file (`diagnostics.py`'s and `licence.py`'s Copy buttons):
        there is no image and no daubED-native block riding along, so the
        `QMimeData` plus clipboard-token machinery `copy()` needs for its own
        image/native precedence question does not apply here.
        """
        if self._document is None or self._document.selection is None:
            return False
        selection = self._document.selection
        # The 50% shape, since the polygon-list format cannot carry a feather.
        mask = selection.filled_window(selection.bounds)
        data = mask_to_polygon_json(mask, selection.bounds)
        QApplication.clipboard().setText(json.dumps(data))
        self._update_clipboard_actions()
        return True

    def paste_selection(self) -> bool:
        """Read a selection shape back off the clipboard, honouring the same
        combine modes a selection tool's own drag does.

        **The same modifier reading `SelectionToolBase.on_press` does for a
        drag**, not a second mechanism: live keyboard modifiers at the moment
        this runs stand in for "at press", since a menu command has no drag to
        read them from partway through. `_override_from` overrides the
        shared strip mode for this one paste only and never writes back to
        it, the same one-gesture rule the tools themselves keep.
        """
        if self._document is None:
            return False
        mime = QApplication.clipboard().mimeData()
        if mime is None or not mime.hasText():
            return False
        try:
            data = json.loads(mime.text())
        except (ValueError, RecursionError):
            return False
        try:
            result = polygon_json_to_mask(data, self._document.size)
        except SelectionJsonError as error:
            self._show_status_message(f"Cannot paste selection: {error}", 5000)
            return False

        from daubed.tools.select import SelectionToolBase

        modifiers = self.canvas.translate_modifiers(QApplication.keyboardModifiers())
        mode = SelectionToolBase._override_from(modifiers) or (
            SelectionToolBase._combine_mode
        )

        self.canvas.commit_tool()
        if result is None:
            if mode is SelectionMode.REPLACE:
                commands.set_selection(self._document, None, description="Deselect")
                self._after_selection_change()
            return True
        bounds, mask = result
        region = Selection.from_mask(bounds, mask)
        commands.set_selection(
            self._document,
            combined(self._document.selection, region, mode),
            description="Paste Selection",
        )
        self._after_selection_change()
        return True

    def _adapt_or_offer_conversion(self, block):
        """`block` in whatever this document holds, or None if it cannot be.

        **The refusal this handles was unreachable until the clipboard
        precedence bug above was fixed**, which is why it arrives with that
        fix rather than after it. Pasting a screenshot or another program's
        artwork into an indexed image asks the palette for colours it does not
        have, and `indices_for_rgba` refuses rather than guessing, correctly,
        since a Doom palette's transparent index (usually 247, which repeats the
        black at index 0) can duplicate an opaque colour and a guess can punch a
        transparent hole through a sprite.

        **So the document converts, not the pixels.** Quantising the incoming
        block to the nearest palette entry is the obvious-looking alternative
        and it is this program's founding rule in reverse. Widening the
        document to truecolour keeps every pasted colour exactly, and it is
        reversible: `convert_to_rgba` remembers the palette, so Image ▸
        Convert to Indexed takes it back if the paste is later undone or
        recoloured.

        Two undo steps, matching the Deselect precedent: two things really
        happened, and each does something visible when taken.
        """
        document = self._document
        try:
            return clipboard.adapt(block, document)
        except convert.ConversionRefused as refusal:
            if document.palette is None or not self._offer_truecolour_paste(refusal):
                self._show_status_message(f"Cannot paste: {refusal}", 8000)
                return None
        # Only once accepted: a declined offer leaves a floating piece floating.
        self.canvas.commit_tool()
        commands.convert_to_rgba(document)
        self._after_palette_change()
        # Cannot refuse a second time: every kind converts *into* truecolour
        # for free, which is the direction that never has to guess.
        return clipboard.adapt(block, document)

    def _offer_truecolour_paste(self, refusal) -> bool:
        """Ask whether to widen the document so the paste can keep its colours.

        A question rather than a silent conversion: dropping the palette
        changes what the file saves as, and a user working on a sprite may
        well prefer to go and recolour the source instead. Defaults to No for
        the same reason.
        """
        return (
            QMessageBox.question(
                self,
                "Convert this image to truecolour?",
                f"{refusal}\n\nConverting this image to truecolour would let "
                "the paste keep every colour exactly. The palette is "
                "remembered, so Convert to Indexed can take it back.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        )

    def _prefer_native_clipboard(self) -> bool:
        """Whether Paste reads this program's own block or the system's.

        **The native block is a fidelity cache over the RGBA copy that went
        out beside it, not a second clipboard.** Both are written by the same
        Copy, and they describe the same picture: the native one just
        describes it without going through colour. So once the system
        clipboard stops showing that copy, the user has replaced the picture
        and the cache describes something they no longer have. Preferring it
        then pastes whatever daubED last copied instead of what they just
        copied elsewhere, which is exactly what "Copy in Krita, Paste in
        daubED" reported: the system clipboard was never read at all, because
        this program's own had something in it from an hour ago.

        The token is what says whether it is still our copy out there. See
        `CLIPBOARD_TOKEN_MIME` for why this is not `ownsClipboard()`.

        **Native still wins a tie**, and that direction matters more than it
        looks. If the system clipboard holds no image, there is nothing newer
        to prefer, and taking the lossy path on a guess is worse than being
        stale: a Doom palette's transparent index (usually 247, which repeats the
        black at index 0) can duplicate an opaque colour, so a round trip out through
        RGBA and back can land a pixel on the wrong index and punch a hole.
        Stale content is visible and undoable; that is not.
        """
        if self._clipboard.is_empty:
            return False
        if not system_clipboard_has_image():
            return True
        if self._clipboard_token is None:
            # Either the Copy never reached the system clipboard, or this
            # platform will not carry a token. Both mean we cannot tell whose
            # copy is out there, so fall back to the block we know is
            # lossless, because guessing wrong in the other direction is the
            # one that damages pixels. See `_offer_to_system_clipboard`.
            return True
        return system_clipboard_token() == self._clipboard_token

    def _offer_to_system_clipboard(self, block) -> None:
        """Put an RGBA copy where other programs can find it, best effort.

        Best effort in the literal sense: a headless or sandboxed environment may
        have no clipboard at all, and failing to reach one must not make Copy
        fail: the native block is what this program's own Paste reads.

        The token goes on beside the image, and is recorded here rather than
        generated at read time so that a Copy which failed to reach the
        clipboard leaves no token claiming it succeeded. Carries the pid so a
        second daubED cannot be mistaken for this one.
        """
        image = block_to_image(block)
        if image is None:
            return
        self._clipboard_serial += 1
        token = f"{os.getpid()}:{self._clipboard_serial}".encode()
        mime = QMimeData()
        mime.setImageData(image)
        mime.setData(CLIPBOARD_TOKEN_MIME, token)
        try:
            QApplication.clipboard().setMimeData(mime)
        except Exception:  # pragma: no cover - platform clipboard failures
            self._clipboard_token = None
            self._clipboard_tokenless_image = None
            return
        # **Verified, not assumed.** Whether a platform hands application
        # -specific MIME data back through `mimeData()` is exactly the kind of
        # thing that is true under the offscreen platform the tests use and
        # may not be true on a real desktop, the same trap `ownsClipboard()`
        # set. A token we wrote but cannot read back would be worse than no
        # token at all: every later same-document paste would compare ours
        # against None, conclude the clipboard is foreign, and take the RGBA
        # path, which is the one that can punch a hole through a sprite.
        # Storing None instead makes that case fall back to preferring the
        # native block, so an unreadable token costs interop, never fidelity.
        self._clipboard_token = token if system_clipboard_token() == token else None
        self._clipboard_tokenless_image = image if self._clipboard_token is None else None

    def _active_layer_writable(self) -> tuple[bool, str]:
        """Whether the active layer accepts pixels, and why not if it does not.

        `ToolContext.can_paint`'s question, asked from the window, which has no
        tool context to ask it through. The two answers have to agree: a Cut
        the menu offers and the tools would refuse is two controls disagreeing
        about the same layer, so both take their wording from `layer_refusal`.
        """
        from daubed.tools.base import layer_refusal

        if self._document is None:
            return False, "Nothing is open."
        reason = layer_refusal(self._document.active_layer, self._document)
        return not reason, reason

    def _update_clipboard_actions(self) -> None:
        """Cut and Copy need something selected; Paste needs something held.

        Cut additionally needs a layer it may write to, which greys it,
        matching Add Layer and Delete Layer, whose gating reasons are just as
        visible in the Layers panel (a lock icon, a hidden checkbox) as they
        are here. Copy reads rather than writes, so a locked or hidden layer
        is no reason to refuse it.

        **A missing transparent index does *not* grey Cut.** That fact lives
        in the palette, not in anything the Layers panel shows, so a greyed
        action here would be a dead end: hovering to read the tooltip is the
        only way to find out why, and a disabled `QAction` cannot be clicked
        to ask. Cut stays enabled and `cut()` refuses live, in the status bar,
        the same way a locked layer's tools would refuse if the menu let you
        try. The status tip still names the reason on hover, for whichever of
        the two problems is live: it is a hint either way, not the only path
        to the explanation.
        """
        document = self._document
        has_selection = document is not None and document.selection is not None
        self._gate("edit-copy", has_selection, SELECT_FIRST)
        if "edit-cut" in self._actions:
            writable, refusal = self._active_layer_writable()
            can_cut = has_selection and writable
            action = self._actions["edit-cut"]
            action.setEnabled(can_cut)
            # The reason travels with the action, so hovering a greyed or
            # about-to-refuse Cut explains itself rather than looking like a
            # bug either way.
            action.setStatusTip(
                CUT_TIP if document is None
                else SELECT_FIRST if not has_selection
                else refusal if not writable
                else NO_EMPTY_TO_CUT_TO if not document.can_add_blank_layer()
                else CUT_TIP
            )
        if "edit-erase-selection" in self._actions:
            # Cut's gate exactly, for Cut's reasons: greyed for a layer the
            # tools refuse, left live to refuse out loud for the palette.
            action = self._actions["edit-erase-selection"]
            writable, refusal = self._active_layer_writable()
            can_erase = (has_selection and writable) or self._floating_paste()
            action.setEnabled(can_erase)
            action.setStatusTip(
                ERASE_SELECTION_TIP if document is None or (can_erase and not has_selection)
                else SELECT_FIRST if not has_selection
                else refusal if not can_erase
                else NO_EMPTY_TO_ERASE_TO if not document.can_add_blank_layer()
                else ERASE_SELECTION_TIP
            )
        # Either clipboard makes Paste live: the native one first, or the
        # system one as a fallback, matching what `paste()` itself tries in
        # that order.
        self._gate(
            "edit-paste",
            document is not None
            and (not self._clipboard.is_empty or system_clipboard_has_image()),
            "The clipboard holds no image.",
        )
        # The history needs only something held: Clear works with nothing
        # open, and each row's own enabled state asks for a document.
        has_history = not self._clipboard.is_empty
        for key in ("edit-paste-from-history", "edit-clear-clipboard-history"):
            self._gate(
                key, has_history, "The clipboard history is empty.", without_document=True
            )
        # Copy Selection shares Copy's gate exactly: both need a selection and
        # neither cares about the layer, since selecting and copying its
        # shape both read rather than write. Paste Selection reads only the
        # system clipboard, since a selection *shape* has no native-block
        # side the way pixels do: there is only ever the one clipboard to ask.
        self._gate("edit-copy-selection", has_selection, SELECT_FIRST)
        self._gate(
            "edit-paste-selection",
            document is not None and system_clipboard_has_selection_json(),
            "The clipboard holds no selection shape.",
        )

    def _update_commit_action(self) -> None:
        """Enter's enabled state: Deselect's (a selection or a live tool), or
        an open re-tune window, which Enter ends and which can be open with
        nothing live and nothing selected. Place Text's too, lit only while
        the Text tool holds typed text.

        Apart from `_update_selection_actions` so a tool switch can refresh
        it alone: the first switch runs while the window is still being
        built, before the status bar the rest of that method reaches exists.
        """
        self._gate(
            "edit-place-text",
            self._text_is_live(),
            "Type some text with the Text tool first.",
        )
        if "edit-commit" not in self._actions:
            return
        document = self._document
        tool = self.canvas.tool
        self._gate(
            "edit-commit",
            document is not None
            and (
                self.canvas.tool_is_live
                or document.selection is not None
                or (tool is not None and tool.has_rerun)
            ),
            "Nothing is selected, floating or open to re-tune.",
        )
        self._update_channel_actions()

    def _update_selection_actions(self) -> None:
        """Select All needs a document; Deselect and Commit need a selection
        or a live tool, and Commit also an open re-tune window
        (`Tool.has_rerun`); Feather Selection needs a selection on a
        truecolour document.

        **Both are gated wider than `selection is not None` alone, and for
        the same reason.** While a Move or Paste is live, `document.selection`
        may still be `None` (a fresh Paste with nothing selected first never
        touches it, and neither does a Move that picked up the whole image
        with nothing selected), so gating on the selection alone would leave
        the action disabled at exactly the moment it exists for.
        `deselect()` already commits a live tool before clearing, which is
        what makes a floating piece something Ctrl+D genuinely has to clear,
        not nothing: the two actions must not disagree about when there is.
        """
        if "edit-select-all" in self._actions:
            self._actions["edit-select-all"].setEnabled(self._document is not None)
        can_clear = self._document is not None and (
            self.canvas.tool_is_live or self._document.selection is not None
        )
        # Live while recording even with nothing selected, or Deselect could
        # never be recorded from the state a macro starts in.
        self._gate(
            "edit-deselect",
            can_clear or (self._document is not None and self._macro_recorder.is_recording),
            NOTHING_HELD,
        )
        self._update_commit_action()
        for command_id in ("edit-invert-selection", "edit-select-colour"):
            if command_id in self._actions:
                self._actions[command_id].setEnabled(self._document is not None)
        if "edit-select-palette-range" in self._actions:
            action = self._actions["edit-select-palette-range"]
            indexed = self._document is not None and self._document.palette is not None
            action.setEnabled(indexed)
            from daubed.ops.macro_commands import PALETTE_RANGE_NEEDS_INDEXED

            action.setStatusTip(
                SELECT_PALETTE_RANGE_TIP
                if indexed or self._document is None
                else PALETTE_RANGE_NEEDS_INDEXED
            )
        if "edit-feather-selection" in self._actions:
            # Truecolour only: an indexed pixel cannot be edited by a fraction.
            action = self._actions["edit-feather-selection"]
            indexed = self._document is not None and self._document.palette is not None
            action.setEnabled(
                self._document is not None
                and self._document.selection is not None
                and not indexed
            )
            action.setStatusTip(
                FEATHER_SELECTION_INDEXED if indexed
                else SELECT_FIRST if self._document is not None and self._document.selection is None
                else FEATHER_SELECTION_TIP
            )
        # Narrower than `can_clear`: the Finish button's own job is landing a
        # live tool, and `can_clear` also lights up for a plain selection with
        # nothing live, where `commit_tool()` would be a no-op click.
        self.options_strip.set_finish_enabled(self.canvas.tool_is_live)
        # Backstop: a tool holding nothing cannot leave its hint standing.
        if self._tool_hint and not (
            self.canvas.tool_is_live or self.canvas.tool_is_awaiting_input
        ):
            self._set_tool_hint("")

    def _sync_selection(self) -> None:
        """Push the document's selection out to the canvas overlay.

        The canvas is a view: it is told what is selected, it never reads the
        document to find out. That is what lets a selection change arrive from
        a tool, from a menu, or from an undo without three ways of noticing.

        The transform frames ride along here for exactly that reason. Each is
        a view of the selection too, so an undo, a Select All and a Deselect
        all have to move them, and this is the one place all three funnel
        through, rather than three call sites that could each forget.

        **The readout is pushed before `_sync_transform_frames()`, not
        after**: while MoveBoundsTool is live, that call re-pushes
        `Rotation: 0.0°` through `_on_transform_frame` on any selection
        change, and ordering the readout first lets the more specific message
        win while that tool is active. It is also guarded on the selection
        having actually changed since it last spoke: this method runs on
        *every* stroke, via `_after_stroke`, not just on a selection change,
        so without the guard a plain pencil stroke would push a selection
        message, or clear an unrelated warning.
        """
        selection = None if self._document is None else self._document.selection
        self.canvas.set_selection(selection)
        if selection != self._last_reported_selection:
            self._show_selection_readout(selection)
            self._last_reported_selection = selection
        self._sync_transform_frames()

    def _after_selection_change(self) -> None:
        """A selection changed by something other than a tool stroke.

        Narrower than `_after_history_change` on purpose: a selection touches
        no pixel, no layer and no palette, so rebuilding every panel would be
        work with nothing to show for it. The undo labels move because the
        change was recorded, and the title's modified marker with them.
        """
        self._sync_selection()
        self._update_document_actions()
        self._refresh_title()

    # ------------------------------------------------------------------
    # Dropped files
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event) -> None:
        self._answer_drag(event)

    def dragMoveEvent(self, event) -> None:
        # Implemented rather than left to `QWidget`'s default, which ignores
        # the event: which platforms tolerate its absence differs per OS, and
        # three lines removes the question.
        self._answer_drag(event)

    def dropEvent(self, event) -> None:
        """Paths first: a file manager's drag often attaches a thumbnail image
        alongside the file URL, and the file is what the user meant."""
        mime = event.mimeData()
        paths = drops.droppable_paths(mime)
        if paths:
            event.acceptProposedAction()
            self._handle_dropped_files(paths)
            return
        image = drops.dropped_image(mime)
        if image is None:
            event.ignore()
            return
        event.acceptProposedAction()
        self._import_image_payload(image)

    def _answer_drag(self, event) -> None:
        mime = event.mimeData()
        if drops.droppable_paths(mime) or drops.dropped_image(mime) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def _handle_dropped_files(self, paths) -> None:
        """Open every droppable file, or import them all, adding either like
        every other open.

        Separate from the event handlers so tests reach the policy without
        synthesizing a `QDropEvent`, the same split `load_path` already uses
        against the Open dialog.

        **The destination prompt fires only when a document is open that can
        actually hold an import.** With nothing open, or nothing
        `can_add_blank_layer()`, Import is not on offer, so asking would be
        friction with one possible answer, and every drop falls straight
        through to today's behaviour unchanged. `import_layers`'s own gate on
        the Layers menu action asks the identical question.

        **One prompt for the whole batch, and all N land**, whichever answer
        it gets: a drag aimed at the window meant every file in it. Opening
        one of three and naming the other two was the right answer while this
        was a one-window program; multi-document shipped, so the loop
        `open_group` already runs is the answer now. No `_may_discard` guard
        on Open: a drop adds documents rather than replacing one, so there is
        nothing to ask about. Import needs no discard guard either, for the
        same reason Paste does not: nothing is being replaced, only added to.
        """
        if not paths:
            return
        paths = [Path(path) for path in paths]
        document = self._document
        if document is not None and document.can_add_blank_layer():
            destination = prompts.choose_drop_destination(
                self, [path.name for path in paths]
            )
            if destination is prompts.Destination.CANCEL:
                return
            if destination is prompts.Destination.IMPORT:
                self._import_paths(paths)
                return
        # A lone bad file keeps its modal; a batch reports once, below.
        opened, failed, skipped = self._load_each(
            paths, report_errors=len(paths) == 1
        )
        if not failed:
            if len(paths) > 1:
                # A cancelled load-options prompt is a skip, not a failure.
                count = f"{opened} of {len(paths)}" if skipped else f"{opened}"
                self._show_status_message(f"Opened {count} dropped files", 4000)
            return
        shown = ", ".join(path.name for path in failed[:5])
        if len(failed) > 5:
            shown += f", and {len(failed) - 5} more"
        if len(paths) > 1:
            self._show_status_message(
                f"Opened {opened} of {len(paths)} dropped files; "
                f"could not open: {shown}",
                8000,
            )

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        """Ask before losing work, then save the layout.

        An unwritable config directory is a real case (a locked-down account,
        a full disk, a container), and it must degrade to a message rather
        than a traceback on the way out of the program.

        The guard runs before any of that, so a refused close leaves the
        session exactly as it was: a window that stayed open must not have
        written its layout on the way to not closing.

        **Tool options are deliberately not written here.** They used to be,
        and the write was a whole-blob replace over a dict filled lazily with
        whichever tools the session happened to select, so a session that
        touched only the pencil silently discarded the wand's stored setting.
        Tool *defaults* are written when the user sets one, in the dialog, and
        a toolbar edit is session-only by design.

        **Two or more dirty documents get one question first**
        (`_may_quit_many`): Save All, Discard All (confirmed a second time),
        or Review Each, which is the per-document loop below. One dirty
        document goes straight to that loop, as does the prompt preference
        turned off.

        **The loop asks once per dirty document, in strip order.** Each
        dirty entry is activated before it is asked about, so the prompt
        always names a file the window is actually showing. Cancel on any
        entry aborts the whole quit immediately, before the layout is written.

        **The honest wrinkle**: Cancel on the third of three dirty documents
        leaves the first two already saved, if the user chose Save for them,
        not rolled back. There is no rollback: a save is an atomic write
        straight to disk. Save All has the same wrinkle when a later save is
        refused.
        """
        self._flush_pending_rerun()
        self._commit_pending_delay()
        settled = self._may_quit_many()
        if settled is False:
            event.ignore()
            return
        for index, entry in enumerate(list(self._docset) if settled is None else []):
            if not self._entry_is_dirty(entry):
                continue
            self.activate_document(index)
            if not self._may_discard_entry(entry):
                event.ignore()
                return
        # Only now: a cancelled close keeps a re-run that re-armed while busy.
        self._rerun_timer.stop()
        if self._settings is not None:
            # A drag the zero timer has not settled yet would otherwise save its
            # new target beside the old dock height.
            for keeper in self._height_keepers().values():
                keeper.settle_now()
            if not self._settings.save_window(self, self._dock_height_records()):
                self._show_status_message(
                    "Could not save the window layout: "
                    f"{self._settings.file_name} is not writable.",
                    5000,
                )
        # A parented window outlives a closed (hidden) main window otherwise.
        if self._console_window is not None:
            self._console_window.close()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Help
    # ------------------------------------------------------------------

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "About",
            f"daubED {VERSION} by {AUTHOR}\n\n"
            "A general-purpose image editor that keeps the palette, bit depth "
            "and ancillary data a file arrived with.\n\n"
            f"Copyright (C) {COPYRIGHT_YEAR} {AUTHOR}\n"
            "Licensed under the GNU General Public License v3.0 or later. ",
        )

    def show_diagnostics(self) -> None:
        """Open the diagnostics dialog, building it once and reusing it.

        Same reuse shape as `show_preferences`: the content is static
        within a session, so a second open should raise the existing window
        rather than stack a duplicate on top of it. An addon failure is the
        one change, so a failure since the last build rebuilds it.
        """
        from daubed.ui.diagnostics import build_diagnostics_dialog

        stale = getattr(self, "_diagnostics_dialog", None)
        if stale is not None and self._diagnostics_stale:
            self._diagnostics_dialog = None
            stale.deleteLater()
        self._diagnostics_stale = False
        if getattr(self, "_diagnostics_dialog", None) is None:
            self._diagnostics_dialog = build_diagnostics_dialog(
                self, VERSION, self._addon_failures
            )
        self._diagnostics_dialog.show()
        self._diagnostics_dialog.raise_()
        self._diagnostics_dialog.activateWindow()

    def show_session_log(self) -> QDialog:
        """Open the session log, built fresh each time.

        Not reused the way the diagnostics dialog above is: that one shows text
        that cannot change within a session, and this one shows a log that
        grows with every action, so a kept instance would show the session as
        it stood the first time it was opened.
        """
        from daubed.ui.diagnostics import build_session_log_dialog

        dialog = build_session_log_dialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def show_perf_trace(self) -> QDialog:
        """Open the Perf Trace window, building it once and reusing it.

        Kept like the diagnostics dialog rather than built fresh like the
        session log: its view follows the trace live while it exists, and
        recording outlives the window being closed.
        """
        from daubed.ui.perf_trace_dialog import PerfTraceDialog

        if getattr(self, "_perf_trace_dialog", None) is None:
            self._perf_trace_dialog = PerfTraceDialog(self)
        self._perf_trace_dialog.show()
        self._perf_trace_dialog.raise_()
        self._perf_trace_dialog.activateWindow()
        return self._perf_trace_dialog

    def show_shortcuts(self) -> None:
        """Open the keyboard shortcuts window, building it once and reusing
        it.

        Same reuse shape as `show_diagnostics`, except the content is not
        static: refreshed against `self._keybinds` before every show, so a
        reopened window can never show a stale key. `set_keybind` covers the
        other case, a rebind landing while this window is already open.
        """
        from daubed.ui.shortcuts_window import ShortcutsDialog

        if getattr(self, "_shortcuts_dialog", None) is None:
            self._shortcuts_dialog = ShortcutsDialog(self, self._keybinds)
        self._shortcuts_dialog.refresh(self._keybinds)
        self._shortcuts_dialog.show()
        self._shortcuts_dialog.raise_()
        self._shortcuts_dialog.activateWindow()

    def show_command_palette(self) -> None:
        """Help > Find Command: built once, its rows rebuilt on every open."""
        from daubed.ui.command_palette import CommandPalette

        if self._command_palette is None:
            self._command_palette = CommandPalette(self)
        self._command_palette.open()

    def _descriptive_tips(self) -> dict[str, str]:
        """Rows whose sweep may already have put a reason on the tip by the
        time the capture runs, with the tip each shows when it can run."""
        tips = {
            "macro-record": RECORD_MACRO_TIP,
            "macro-transfer": TRANSFER_STEPS_TIP,
            "script-console": CONSOLE_TIP,
            "adjustments-recolour-wizard": RECOLOUR_WIZARD_TIP,
            "effects-brush-settings": EFFECT_BRUSH_SETTINGS_TIP,
            "effects-style-transfer": STYLE_TRANSFER_TIP,
            "effects-displace-by-map": DISPLACE_TIP,
            "effects-synthesise-texture": SYNTHESISE_TEXTURE_TIP,
        }
        for command, (_reopen, tip) in zip(
            command_registry.EFFECTS_COMMANDS, _REPEAT_EFFECT_ACTIONS
        ):
            tips[command.id] = tip
        return tips

    def _capture_command_tips(self) -> None:
        """Record each command's own status tip and tooltip, once, so one
        differing from it later is known to be a reason (`command_refusal`).

        `_add_action` and the operation rows record their status tip as they
        are built; this fills in the rest. Macro, script and recipe rows
        record nothing: their sweeps always put a reason on the tip when they
        grey a row, so any tip on a greyed one is its reason.
        """
        known = self._descriptive_tips()
        for table in (self._command_tips, self._command_tooltips):
            for command_id in table.keys() - self._actions.keys():
                del table[command_id]
        for command_id, action in self._actions.items():
            family = command_id.startswith(_ROW_FAMILY_PREFIXES)
            if command_id not in self._command_tips:
                self._command_tips[command_id] = (
                    "" if family else known.get(command_id, action.statusTip())
                )
            if command_id not in self._command_tooltips:
                self._command_tooltips[command_id] = (
                    "" if family else known.get(command_id, action.toolTip())
                )

    def command_refusal(self, command_id: str) -> str:
        """Why `command_id` cannot run now, or "" when it can."""
        action = self._palette_action(command_id)
        if action is None or action.isEnabled():
            return ""
        # Qt's default tooltip is the text, `&` and a trailing "..." dropped.
        plain = _menu_title(action.text()).removesuffix("...")
        for tip, captured in (
            (action.statusTip(), self._command_tips.get(command_id, "")),
            (action.toolTip(), self._command_tooltips.get(command_id, "")),
        ):
            if tip and tip != captured and tip.removesuffix("...") != plain:
                return tip
        if self._document is None:
            return NO_DOCUMENT_REASON
        return GENERIC_REFUSAL

    def command_menu_path(self, command_id: str) -> str:
        """Where a command lives: `"Effects > Edges"`, or a named surface for
        the few commands no menu bar menu holds."""
        action = self._palette_action(command_id)
        if action is not None:
            bar = self.menuBar()
            for widget in action.associatedWidgets():
                if not isinstance(widget, QMenu):
                    continue
                titles = []
                menu = widget
                while menu is not None and len(titles) < 10:
                    titles.append(_menu_title(menu.title()))
                    owners = menu.menuAction().associatedWidgets()
                    if bar in owners:
                        return " > ".join(reversed(titles))
                    menu = next((w for w in owners if isinstance(w, QMenu)), None)
        for prefix, surface in _NAMED_SURFACES.items():
            if command_id.startswith(prefix):
                return surface
        return command_registry.section_of(command_id)

    def _panel_toggle_actions(self) -> dict[str, QAction]:
        """View > Panels' show/hide toggles that have no registry row."""
        owned = set(self._actions.values())
        toggles = {}
        for action in self._panels_menu.actions():
            if action.isSeparator() or action.menu() is not None or action in owned:
                continue
            owner = action.parent()
            name = owner.objectName() if owner is not None else ""
            toggles[f"{PANEL_COMMAND_PREFIX}{name or action.text()}"] = action
        return toggles

    def _palette_action(self, command_id: str) -> QAction | None:
        action = self._actions.get(command_id)
        if action is None and command_id.startswith(PANEL_COMMAND_PREFIX):
            action = self._panel_toggle_actions().get(command_id)
        return action

    def _refresh_menu_states(self) -> None:
        """What each menu's `aboutToShow` settles, so the palette sees the
        state the menu would show without the menu ever opening."""
        self._update_repeat_effect_actions()
        self._update_style_transfer_action()
        self._update_displace_action()
        self._update_synthesise_texture_action()
        # The one line of the Open Recent rebuild that matters here, without
        # its `exists()` calls, each of which can hang on a dropped share.
        self._gate_clear_recent()
        self.reload_recipes()
        self.reload_macros()
        self.reload_scripts()

    def palette_entries(self) -> list[command_search.Entry]:
        """Every row Find Command can show, in registry order, then the panel
        toggles. Built fresh on each open."""
        from daubed.tools.view import VIEW_TOOL_NAMES

        self._refresh_menu_states()
        self._capture_command_tips()
        hidden = {
            f"tool-{name}" for name in VIEW_TOOL_NAMES if not self._tool_offered(name)
        }
        rows = [
            (command.id, command.listed_label, self._actions.get(command.id))
            for command in command_registry.commands()
            if command.id not in hidden
        ]
        rows += [
            (command_id, _menu_title(action.text()), action)
            for command_id, action in self._panel_toggle_actions().items()
        ]
        entries = []
        for command_id, label, action in rows:
            if action is None:
                continue
            entries.append(
                command_search.Entry(
                    id=command_id,
                    label=label,
                    path=self.command_menu_path(command_id),
                    keys=self.keybinds_for(command_id),
                    tip=self._command_tips.get(command_id) or action.statusTip(),
                    keywords=command_search.KEYWORDS.get(command_id, ()),
                    enabled=action.isEnabled(),
                    reason=self.command_refusal(command_id),
                    checked=action.isChecked() if action.isCheckable() else None,
                )
            )
        return entries

    def recent_palette_commands(self) -> list[str]:
        """Ids last run from Find Command, most recent first."""
        if self._settings is None:
            return list(self._unsaved_recent_commands)
        return self._settings.recent_commands()

    def _note_palette_command(self, command_id: str) -> None:
        if self._settings is not None:
            self._settings.note_recent_command(command_id)
            return
        recent = [entry for entry in self._unsaved_recent_commands if entry != command_id]
        self._unsaved_recent_commands = [command_id, *recent][:MAX_RECENT_COMMANDS]

    def run_palette_command(self, command_id: str) -> bool:
        """Run a command as a menu click would, one event-loop turn later.

        Re-checked when the timer fires: `QAction.trigger()` on a disabled
        action still emits `triggered`, and the popup closing moves focus,
        which can change what is enabled in between.
        """
        action = self._palette_action(command_id)
        if action is None or not action.isEnabled():
            return False

        def fire() -> None:
            if action.isEnabled():
                self._note_palette_command(command_id)
                action.trigger()

        QTimer.singleShot(0, fire)
        return True

    def show_help_contents(self) -> None:
        """Open the help browser, building it once and reusing it.

        Same reuse shape as `show_diagnostics`: the shipped pages do not
        change within a session, so there is nothing to refresh on reopen.
        """
        from daubed.ui.help_browser import HelpBrowserDialog

        if getattr(self, "_help_browser_dialog", None) is None:
            self._help_browser_dialog = HelpBrowserDialog(self)
        self._help_browser_dialog.show()
        self._help_browser_dialog.raise_()
        self._help_browser_dialog.activateWindow()

    def show_licence(self) -> None:
        """Open the licence dialog, building it once and reusing it. Same
        reuse shape as `show_diagnostics`: static content within a session."""
        from daubed.ui.licence import build_licence_dialog

        if getattr(self, "_licence_dialog", None) is None:
            self._licence_dialog = build_licence_dialog(self)
        self._licence_dialog.show()
        self._licence_dialog.raise_()
        self._licence_dialog.activateWindow()

    # ------------------------------------------------------------------
    # Readouts
    # ------------------------------------------------------------------

    def _format_selection(self, selection: Selection) -> str:
        """`Sel. 128x128, 16384px`.

        Tighter than `_size_label`'s spaced `w x h`, and without the word
        "Selection": the message area at the default window size has no room
        for it, `Selection: 1024 x 768, 786432 px` measured wider than the
        area whichever way it was abbreviated. `Sel. 128x128, 16384px` (the
        dominant asset size in this project's own target set) fits with
        margin to spare; a selection wide enough to still overrun it elides
        via the existing status-message path rather than being reformatted
        further. A terser everyday case beats one truncated to fit a rare one.
        """
        b = selection.bounds
        return f"Sel. {b.w}x{b.h}, {selection.pixel_count}px"

    def _show_selection_readout(self, selection: Selection | None) -> None:
        """The single writer for the selection-area status message.

        Branches on `None`, not on `is_empty`: the first mouse-move of any
        drag produces a zero-width rect, which is empty but not "nothing
        selected", so a guard on emptiness would blank the readout for the
        first pixel of every drag. `Selection: 0 x 0, 0 px` is the honest
        thing to show there; `None` alone means nothing is selected.

        A `None` clears the bar only if it is still showing our own last
        readout. `_on_transform_frame` clears blind on `quad is None`, which
        would as easily wipe an 8-second save warning as it wipes a rotation
        angle; a selection readout fires on far more paths (every stroke,
        every Deselect) than a rotation drag does, so the same blind clear
        here would stomp that warning far more often.
        """
        if selection is None:
            if self._status_message_full == self._selection_readout:
                self.statusBar().clearMessage()
                self._selection_readout = None
            return
        text = self._format_selection(selection)
        self._selection_readout = text
        if not self._tool_hint:
            # A live tool's hint keeps the area; it puts this back when it goes.
            self._readout_owed = False
            self._show_status_message(text)

    def _on_selection_preview(
        self, selection: Selection | None, *, hide_existing: bool = False
    ) -> None:
        """Forward the live in-progress selection to the canvas and readout.

        On `None`, falls back to the document's committed selection rather
        than clearing. `on_release` calls `show_selection_preview(None)` and
        *then* commits, so a blind clear here would blank the readout for the
        one call between them; reading the document instead makes that
        ordering irrelevant, and makes `on_cancel` (which pushes `None` and
        commits nothing) correctly restore whatever was already selected.
        """
        self.canvas.set_selection_preview(selection, hide_existing=hide_existing)
        if selection is None:
            selection = None if self._document is None else self._document.selection
        self._show_selection_readout(selection)

    def _on_transform_frame(self, quad) -> None:
        """Forward the frame to the canvas, and show its angle while turning.

        No new `ToolContext` vocabulary needed: the `Quad` already carries the
        rotation as the angle of its top edge, so this wrapper reads it back
        out of the same callback the tool already calls on every move and on
        every teardown (cancel, commit, deselect) with `quad=None`.
        """
        self.canvas.set_transform_frame(quad)
        if quad is None:
            self.statusBar().clearMessage()
            return
        dx = quad.top_right.x - quad.top_left.x
        dy = quad.top_right.y - quad.top_left.y
        angle = math.degrees(math.atan2(dy, dx))
        self._show_status_message(f"Rotation: {angle:.1f}°")

    def _on_cursor_moved(self, x: int, y: int, inside: bool) -> None:
        """Describe the pixel under the pointer, or blank all three readouts.

        Off the image, a point on the ring of tile copies reads as the image
        pixel drawn there, greyed to say it is a copy: the colour is real, so
        the readout answers what the user is looking at.
        """
        if inside:
            self._show_cursor_pixel(x, y, on_copy=False)
            return
        wrapped = self._ring_pixel_at(x, y)
        if wrapped is None:
            self._clear_cursor_readout()
            return
        self._show_cursor_pixel(*wrapped, on_copy=True)
        self._cursor_copy_size = self._document.size

    def _ring_pixel_at(self, x: int, y: int) -> tuple[int, int] | None:
        """The image pixel the ring of tile copies shows at `(x, y)`, or None.

        **Only a point outside the image rect maps.** The canvas's leave
        sentinel is `(0, 0, False)`, and `(0, 0)` is on the image, so a mapping
        keyed on `inside` alone would show pixel `(0, 0)` greyed when the
        pointer leaves the canvas.
        """
        document = self._document
        axes = self.canvas.ring_axes
        if document is None or not any(axes):
            return None
        if document.rect.contains(Point(x, y)):
            return None
        return ring_pixel(x, y, document.size, axes=axes)

    def _show_cursor_pixel(self, x: int, y: int, on_copy: bool) -> None:
        """Put image pixel `(x, y)` in all three readouts, `on_copy` saying
        whether it was read off a tile copy."""
        self._position_label.setText(self._format_position(x, y))
        colour = self._colour_at(x, y)
        self._colour_sample = colour
        self._cursor_pixel = (x, y)
        self._cursor_on_copy = on_copy
        self._show_copy_cue(on_copy)
        self._colour_swatch.set_colour(colour)
        self._colour_label.setText(
            "" if colour is None else self._format_colour(colour)
        )

    def _clear_cursor_readout(self) -> None:
        """Blank the position, the colour and the swatch together: the pointer
        left the canvas, or is over nothing a pixel is drawn for."""
        self._position_label.setText("")
        self._colour_sample = None
        self._cursor_pixel = None
        self._cursor_on_copy = False
        self._show_copy_cue(False)
        self._colour_swatch.set_colour(None)
        self._colour_label.setText("")

    def _show_copy_cue(self, on_copy: bool) -> None:
        """Grey the position label, and say why in its tooltip, while it names
        a pixel read off a tile copy. The colour readouts stay live:
        the colour is the real pixel's."""
        self._position_label.setEnabled(not on_copy)
        tip = CURSOR_ON_COPY_TIP if on_copy else CURSOR_POSITION_TIP
        # Guarded because this runs per hover move and each set sends an event.
        if self._position_label.toolTip() != tip:
            self._position_label.setToolTip(tip)

    def _on_tiling_toggled(self, enabled: bool) -> None:
        """Hiding or reshaping the ring under a still pointer blanks a reading
        taken off a copy, which could otherwise describe a copy no longer
        drawn until the next move. False whenever the ring may have shrunk."""
        if not enabled and self._cursor_on_copy:
            self._clear_cursor_readout()

    def _refresh_cursor_readout(self) -> None:
        """Re-read the pixel under a cursor that has not moved.

        **`cursor_position_changed` fires only when the pointer or the view
        moves, and on leave**, so a stroke commit, an undo or a palette edit can
        change the pixel under a motionless pointer with no signal at all.
        Without this the readout keeps the colour that pixel used to be, and
        the swatch keeps painting it, which is a reading that looks live and
        is not.

        **The bounds check is this method's own, and it is not optional.**
        `_colour_at` treats "the cursor is inside the image" as the whole
        bounds check, which is true of the signal that normally feeds it
        because the canvas works that out per event. A stored position has no
        such guarantee: the document can be closed, replaced or resized
        smaller between the move that recorded it and the edit that gets here,
        and indexing a layer with a stale coordinate is an out-of-bounds read
        rather than a wrong colour.

        Routed back through `_show_cursor_pixel` rather than repeating what it
        does, so the position label, the sample, the swatch and the numbers
        cannot come to disagree about which pixel is being described. The
        stored copy flag goes with it, so a reading off a tile copy
        stays greyed.

        **A copy reading does not survive a change of image size.** The ring
        wraps by the image's sides, so after a rotate or a Canvas Size the
        same scene point shows another pixel, while the stored one can still
        be in bounds and read as true. Blanked rather than re-mapped: the
        view may have re-fitted too, so the pointer's scene point is not
        known either; the next move puts the right reading back.
        """
        if self._cursor_pixel is None:
            return
        x, y = self._cursor_pixel
        size = self._document.size if self._document is not None else None
        stale_copy = self._cursor_on_copy and size != self._cursor_copy_size
        if size is None or stale_copy or not (0 <= x < size.w and 0 <= y < size.h):
            # Off the image now, whatever it was when it was recorded. Said
            # through the same path a real leave takes, which blanks all three
            # readouts together.
            self._clear_cursor_readout()
            return
        self._show_cursor_pixel(x, y, self._cursor_on_copy)

    def _colour_at(self, x: int, y: int) -> tuple[int, int, int, int] | None:
        """Straight RGBA of the *active layer's* pixel at `x, y`.

        The active layer rather than the composite, through the same fork the
        eyedropper picks with, so the readout and a pick of the same pixel can
        never disagree. Reading the composite would also mean recompositing
        once per mouse move, and stealing that recomposite from `paint()`.

        Two results read like defects and are not. A transparent palette entry
        reports its stored RGB with `A 0`, so two pixels that look different on
        screen can read identically apart from the alpha number: doom.wad's
        index 247 duplicates another entry's RGB exactly. And an index past the
        end of the palette reads `0, 0, 0  0` rather than raising, because
        `lut_straight` is padded to 256 entries where `entries` stops at the
        palette's real length.

        Call only where the cursor is inside the image. That is the whole
        bounds check: `Document.validate()` refuses any layer whose size
        differs from the document's, so the document's rect bounds every
        layer's array.
        """
        document = self._document
        if document is None:
            return None
        pixels = document.active_layer.pixels
        if document.kind is PixelKind.INDEX8:
            entry = document.palette.lut_straight[int(pixels[y, x])]
            return tuple(int(channel) for channel in entry)
        return tuple(int(channel) for channel in pixels[y, x])

    def _format_colour(self, rgba: tuple[int, int, int, int]) -> str:
        """`255, 128, 64  255` or `20°, 75%, 100%  255`, in the current mode.

        The two-space gap before alpha is the one the colour panels already
        use between a colour and its alpha.

        **Alpha stays 0-255 in both modes while H/S/V get degrees and
        percent.** That mixed unit is deliberate: the Colours panel's own A
        slider is 0-255, so an alpha shown as a percentage here would disagree
        with the number the user types there.

        Percent is `round(channel / 255 * 100)`, so 254 shows as 100%. That is
        a readout rounding, not a lost value.
        """
        # Local import for the reason the panel imports elsewhere in this file
        # are local: it pulls in the colour stack the module stays cheap
        # without.
        from daubed.ui.colours_panel import rgb_to_hsv

        red, green, blue, alpha = rgba
        if self._colour_readout_mode == "hsv":
            hue, saturation, value = rgb_to_hsv(rgba)
            return (
                f"{hue}°, {round(saturation / 255 * 100)}%, "
                f"{round(value / 255 * 100)}%  {alpha}"
            )
        return f"{red}, {green}, {blue}  {alpha}"

    def _toggle_colour_readout_mode(self) -> None:
        self.set_colour_readout_mode(
            "hsv" if self._colour_readout_mode == "rgb" else "rgb"
        )

    @property
    def colour_readout_mode(self) -> str:
        """Whether the cursor colour reads as RGB or HSV."""
        return self._colour_readout_mode

    def set_colour_readout_mode(self, mode: str) -> None:
        """The one way the mode changes, so the button, the menu and the
        preferences dialog cannot come to disagree about it.

        Applies as well as persists: unlike the open-as-truecolour
        preferences, this one has an effect the user can see immediately.
        """
        if mode not in COLOUR_READOUT_MODES:
            raise ValueError(
                f"unknown colour readout mode {mode!r}; expected one of "
                f"{', '.join(COLOUR_READOUT_MODES)}"
            )
        self._colour_readout_mode = mode
        self._colour_mode_button.setText(COLOUR_READOUT_LABELS[mode])
        if self._colour_sample is not None:
            self._colour_label.setText(self._format_colour(self._colour_sample))
        if self._colour_mode_actions.get(mode) is not None:
            self._colour_mode_actions[mode].setChecked(True)
        if self._settings is not None:
            self._settings.colour_readout_mode = mode

    def _on_zoom_changed(self, scale: float) -> None:
        self._zoom_label.setText(self._zoom_readout())
        self._sync_zoom_slider()

    def _on_pixel_aspect_changed(self, _aspect) -> None:
        # The View menu is built, and pushes the stored aspect, before the
        # status bar exists.
        label = getattr(self, "_zoom_label", None)
        if label is None:
            return
        self._fit_zoom_readout()
        if getattr(self, "_document", None) is not None:
            label.setText(self._zoom_readout())
        self._sync_status_bar_minimum()

    def _fit_zoom_readout(self) -> None:
        """The zoom readout wide enough for the longest ladder step with the
        current aspect's suffix. Recomputed on a toggle rather than always
        reserving the suffix, since every pixel here comes out of the message."""
        aspect = self.canvas.pixel_aspect
        self._zoom_label.setMinimumWidth(
            max(
                self._readout_width(self._zoom_label, self._format_zoom_readout(scale, aspect))
                for scale in ZOOM_STEPS
            )
        )

    def _zoom_readout(self) -> str:
        return self._format_zoom_readout(self.canvas.scale, self.canvas.pixel_aspect)

    @classmethod
    def _format_zoom_readout(cls, scale: float, aspect: Fraction) -> str:
        """The zoom percentage, plus `(1.2 tall)` or `(1.67 wide)` while
        pixels are drawn non-square, so a remembered stretch never goes
        unexplained. The percentage is the pixel's short side."""
        text = cls._format_zoom(scale)
        shape = describe_pixel_aspect(aspect)
        return f"{text} ({shape})" if shape else text

    def _sync_zoom_slider(self) -> None:
        """Follow the canvas without echoing back into it.

        The slider drives the canvas and the canvas drives the slider, so
        without the block a wheel-zoom would set the slider, which would set
        the canvas again, and the second call arrives with the viewport
        centre as its anchor, quietly undoing the anchoring of the first.
        """
        index = self.canvas.zoom_index
        if self._zoom_slider.value() != index:
            blocked = self._zoom_slider.blockSignals(True)
            self._zoom_slider.setValue(index)
            self._zoom_slider.blockSignals(blocked)

    def _update_readouts(self) -> None:
        self._position_label.setText("")
        # The copy cue goes with the text, so a greyed label never outlives
        # the reading. `_cursor_on_copy` stays: a refresh after this puts the
        # same reading back, cue and all.
        self._show_copy_cue(False)
        # Cleared alongside the position, and given no refresh path of its own.
        # `cursor_position_changed` fires only on a move (pointer or view) and
        # on leave, so the pixel under a stationary cursor can change with no
        # signal at all; a colour left showing beside a blanked position would
        # be the worse of the two wrongs.
        self._colour_sample = None
        self._colour_swatch.set_colour(None)
        self._colour_label.setText("")
        if self._document is None:
            self._size_label.setText("")
            self._zoom_label.setText("")
        else:
            size = self._document.size
            self._size_label.setText(self._format_size(size.w, size.h))
            self._zoom_label.setText(self._zoom_readout())
        self._fit_size_readouts()
        self._sync_status_bar_minimum()
        self._sync_zoom_slider()
        self._zoom_slider.setEnabled(self._document is not None)

    @staticmethod
    def _format_size(w: int, h: int) -> str:
        return f"{w} x {h}"

    @staticmethod
    def _format_position(x: int, y: int) -> str:
        return f"{x}, {y}"

    @staticmethod
    def _format_zoom(scale: float) -> str:
        """Percent, with a decimal only where one is needed.

        The ladder's low end reaches 1/12 and 1/6, which are 8.33% and 16.67%.
        Rounding those to whole percents would print two different steps as
        the same number.
        """
        percent = scale * 100.0
        if abs(percent - round(percent)) < 0.005:
            return f"{round(percent)}%"
        return f"{percent:.2f}%"
