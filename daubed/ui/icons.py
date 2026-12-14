"""The icon seam: one place that turns a name into a QIcon.

The artwork is **drawn in code**, in `icon_art.py`, rather than vendored: a
sourced raster set costs a licensing and attribution pass, guarantees no
coverage of this program's own vocabulary, and would have to ship files that
the packaging spec, the AppImage script and an assets test all then have to
know about. A drawn set is none of those things, and multiple sizes come out
of it for free, which is what makes the tool dock's icon-size preference
cheap.

This module stayed a seam with nothing behind it for a long time, and that
cost nothing when the artwork arrived: every call site already asked for an
icon by name, so the set landed by implementing one method, with no edits to
menus, toolbars or panels.

Kept out of `theme.py` on purpose. The icon work and the density tuning are
different jobs on different schedules, and folding them into one file means
the icon work edits window-metrics code it has no business touching.
`icon_art.py` is split off from *this* file for the same reason one level
down: the vocabulary is policy, the geometry is artwork.

**Names are semantic, not filenames**: `"file-open"`, not `"document-open"`
or `"open.png"`. A provider maps them to whatever its set actually calls
things, so swapping sets is a change inside one provider rather than a rename
across the program. The names in `ICON_NAMES` are the whole vocabulary; adding
a call site means adding a name there first, which is what keeps the set of
icons a real set rather than an accumulation. The tuple itself lives in
`daubed/core/icon_names.py`, Qt-free so the operation registry can check a
name against it, and is re-exported here.

**The vocabulary stays closed even for a caller the program did not compile
in.** Letting anything contribute a name is not an extension of this module,
it is the end of it: a list that grows on its own is an accumulation, which is
the exact thing the paragraph above says the closed list buys protection from,
and an icon designer would have nothing fixed to work against. A caller with
no icon of its own names none (an empty string on an operation), and whoever
renders it skips the lookup.

**An addon that ships its own artwork names a file, not a new name.** That
is what the `addon:` prefix is for: `"addon:/abs/path/icon.png"` is a
separate, file-backed route through `operation_icon`, so the vocabulary
above still means exactly what it did. The file is checked at registration
(`core/icon_names.check_addon_icon_file`) and decoded here, and it keeps its
own colours: the drawn set takes its ink from the palette, an addon's PNG
does not, so it looks the same under Light and Dark.
"""

from __future__ import annotations

import os
from functools import lru_cache

from PyQt5.QtCore import QEvent, QRect, Qt
from PyQt5.QtGui import QColor, QIcon, QImage, QImageReader, QPainter, QPalette, QPixmap
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QMenu,
    QStyle,
    QStyleOptionMenuItem,
    QStyleOptionTabWidgetFrame,
    QStyleOptionToolButton,
    QStylePainter,
    QTabWidget,
    QToolButton,
)

from daubed import session_log
from daubed.core.icon_names import ADDON_ICON_MAX_SIDE, ADDON_ICON_PREFIX, ICON_NAMES
from daubed.ui import icon_art
from daubed.ui.themes import contrast_ratio


class IconProvider:
    """Resolves semantic names to icons.

    The base class resolves everything to a null QIcon, which Qt renders as
    "no icon" rather than as a broken-image placeholder, so a text-labelled
    toolbar built against this provider looks deliberate, not unfinished.
    """

    def icon(self, name: str) -> QIcon:
        """The icon for `name`, or a null QIcon if this provider has none.

        Raises on an unknown name rather than silently returning nothing: a
        typo'd name that renders as "no icon" is indistinguishable from the
        text-only default, so it would survive until someone installed a real
        icon set and wondered why one button stayed blank.
        """
        if name not in ICON_NAMES:
            raise KeyError(
                f"{name!r} is not a known icon name; add it to ICON_NAMES in "
                "daubed/core/icon_names.py so the vocabulary stays a complete list"
            )
        return QIcon()

    def surface_icon(self, name: str, face: QColor, active_face: QColor | None = None,
                     *, ink: QColor | None = None, selected: bool = False) -> QIcon:
        """Providers without surface-dependent artwork keep their ordinary icon."""
        return self.icon(name)

    def menu_icon(self, name: str, ink: QColor, faces: tuple[QColor, ...]) -> QIcon:
        return self.icon(name)

    def file_icon(self, path: str) -> QIcon:
        """The icon an addon ships as a PNG at absolute `path`, or a null
        QIcon. Null here: this provider supplies no artwork of any kind."""
        return QIcon()

    def tool_icon(self, name: str, ink: QColor, face: QColor, checked_face: QColor) -> QIcon:
        return self.icon(name)

    def has_icons(self) -> bool:
        """Whether this provider supplies real artwork.

        Call sites use it to choose a toolbar button style: text-only when
        there is nothing to show, icon-beside-text once there is.
        """
        return False


#: The sizes an icon is populated at. 16 is the main toolbar's, 24 and 32 are
#: the other two steps the tool dock offers.
RENDERED_SIZES = (16, 24, 32)

#: The device pixel ratios each of those is rendered at. Qt picks the one it
#: needs; without the 2x entry a 1px detail is a blurred 2px band on a HiDPI
#: display.
#:
#: Six renders land as five entries, because `QIcon` stores a pixmap under its
#: *raw* size and 16 at 2x is the same 32 physical pixels as 32 at 1x. That
#: collision is harmless here in a way it would not be for a raster set: both
#: come off the same geometry at the same pixel count, so whichever one Qt
#: keeps is the same image.
RENDERED_RATIOS = (1.0, 2.0)
_PHYSICAL_SIZES = tuple({int(size * ratio): (size, ratio) for size in RENDERED_SIZES
                         for ratio in RENDERED_RATIOS}.values())

# Fusion requests Active on a highlighted row and On when the action is checked.
_MENU_STATES = ((QIcon.Normal, QIcon.Off), (QIcon.Active, QIcon.Off),
                (QIcon.Normal, QIcon.On), (QIcon.Active, QIcon.On))


def menu_faces(menu: QMenu, action: QAction) -> tuple[QColor, ...]:
    """Sample the plain, highlighted and (if needed) recessed icon cells."""
    style = menu.style()
    opt = QStyleOptionMenuItem()
    # Menus created by addMenu(str) are C++ objects; their protected initStyleOption is unavailable.
    opt.initFrom(menu)
    size = style.pixelMetric(QStyle.PM_SmallIconSize, opt, menu)
    opt.rect = opt.menuRect = QRect(0, 0, size * 4, size + 8)
    opt.menuItemType = QStyleOptionMenuItem.Normal
    if action.isCheckable():
        group = action.actionGroup()
        opt.checkType = (QStyleOptionMenuItem.Exclusive if group is not None and group.isExclusive()
                         else QStyleOptionMenuItem.NonExclusive)
    opt.menuHasCheckableItems = any(item.isCheckable() for item in menu.actions())
    opt.maxIconWidth = size
    state = opt.state | QStyle.State_Enabled
    if opt.palette.currentColorGroup() == QPalette.Disabled:
        opt.palette.setCurrentColorGroup(
            QPalette.Active if menu.isActiveWindow() else QPalette.Inactive
        )
    # An icon reserves the cell the checked shade is painted into. Keep its ink out of the sample.
    blank = QPixmap(size, size)
    blank.fill(Qt.transparent)
    opt.icon = QIcon(blank)
    tile = QImage(1, 1, QImage.Format_RGB32)
    # Fusion centres the icon in a leading column after its fixed item margin.
    x = opt.maxIconWidth // 2 + 6
    if opt.direction == Qt.RightToLeft:
        x = opt.rect.right() - x
    states = _MENU_STATES if action.isCheckable() else _MENU_STATES[:2]
    faces = []
    for mode, toggle in states:
        opt.checked = toggle == QIcon.On
        opt.state = state
        if mode == QIcon.Active:
            opt.state |= QStyle.State_Selected
        tile.fill(opt.palette.base().color())
        painter = QPainter(tile)
        painter.translate(-x, -opt.rect.center().y())
        style.drawPrimitive(QStyle.PE_PanelMenu, opt, painter, menu)
        style.drawControl(QStyle.CE_MenuItem, opt, painter, menu)
        painter.end()
        faces.append(tile.pixelColor(0, 0))
    return tuple(faces)


def _contrasting_neutral(face: QColor) -> QColor:
    return max((QColor("black"), QColor("white")), key=lambda c: contrast_ratio(c, face))


@lru_cache(maxsize=256)
def _rim(ink: int, face: int, minimum: float = 3) -> int:
    colour, backdrop = QColor.fromRgba(ink), QColor.fromRgba(face)
    if contrast_ratio(colour, backdrop) >= minimum:
        return ink
    return _contrasting_neutral(backdrop).rgba()


class DrawnIconProvider(IconProvider):
    """Builds every icon from `icon_art`'s geometry, and caches the result.

    **The cache is keyed by value, including the ink colour**, not cleared on
    a theme switch. Same arrangement as `canvas_widget.checker_pixmap`, for
    the reason that one states: a cache keyed by value cannot go stale, where
    a clear can be forgotten. Under System the desktop palette can change
    while the theme name does not, so a name-keyed cache would be wrong
    exactly there.

    **A `QIcon` of pixmaps rather than a `QIconEngine`.** An engine was
    verified to work in this PyQt5 build and would pick up a palette change at
    paint time with no re-issue wiring, but Qt's default engine derives the
    Disabled and Active variants from the Normal pixmap for free and a custom
    one has to hand-roll both. The deciding fact is that the tool dock's icon
    size needs an explicit re-issue path regardless (changing the size means
    handing its buttons new icons), and once that path exists a theme switch
    reuses it for nothing.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple[str, int, int | None], QIcon] = {}
        self._file_cache: dict[tuple[str, int], QIcon] = {}
        self._surface_cache: dict[tuple[str, int, int, int, bool], QIcon] = {}

    @lru_cache(maxsize=256)
    def _tool_states(self, name: str, off: int, on: int) -> QIcon:
        built = QIcon()
        for state, colour in ((QIcon.Off, off), (QIcon.On, on)):
            if state == QIcon.On and on == off:
                continue
            ink = QColor.fromRgba(colour)
            for size, ratio in _PHYSICAL_SIZES:
                built.addPixmap(
                    icon_art.paint_icon(name, size, ink, ratio, rim_ink=ink), QIcon.Normal, state
                )
        return built

    def tool_icon(self, name: str, ink: QColor, face: QColor, checked_face: QColor) -> QIcon:
        return self._tool_states(
            name, _rim(ink.rgba(), face.rgba()), _rim(ink.rgba(), checked_face.rgba())
        )

    def menu_icon(self, name: str, ink: QColor, faces: tuple[QColor, ...]) -> QIcon:
        # Dense operation art has more subpixel edges; give its ink more headroom.
        minimum = 7 if name in icon_art.OPERATION_MENU_ART else 4.5
        colours = tuple(
            _contrasting_neutral(face).rgba()
            if name in icon_art.PILOT_EFFECTS and mode == QIcon.Active
            else _rim(ink.rgba(), face.rgba(), minimum)
            for (mode, _), face in zip(_MENU_STATES, faces)
        )
        return self._menu_states(name, colours)

    @lru_cache(maxsize=512)
    def _menu_states(self, name: str, colours: tuple[int, ...]) -> QIcon:
        built = QIcon()
        for (mode, state), colour in zip(_MENU_STATES, colours):
            for pixmap in self._menu_pixmaps(name, colour):
                built.addPixmap(pixmap, mode, state)
        # Leave Disabled to Qt, deriving it from Normal in the same state.
        return built

    @lru_cache(maxsize=512)
    def _menu_pixmaps(self, name: str, colour: int) -> tuple[QPixmap, ...]:
        ink = QColor.fromRgba(colour)
        return tuple(
            icon_art.paint_icon(name, size, ink, ratio, menu=True)
            for size, ratio in _PHYSICAL_SIZES
        )

    def surface_icon(self, name: str, face: QColor, active_face: QColor | None = None,
                     *, ink: QColor | None = None, selected: bool = False) -> QIcon:
        """Resolve ink against the face; `selected` is a delegate's already-selected row."""
        if ink is None:
            ink = icon_art.ink_colour()
        # Light's highlighted text meets 3:1, but not after the tiny rim is antialiased.
        rim = _rim(ink.rgba(), face.rgba(), 4.5 if selected else 3)
        active = rim if active_face is None else _rim(ink.rgba(), active_face.rgba())
        key = (name, ink.rgba(), rim, active, selected)
        built = self._surface_cache.get(key)
        if built is None:
            built = QIcon()
            for size, ratio in _PHYSICAL_SIZES:
                for mode, edge in ((QIcon.Normal, rim), (QIcon.Active, active)):
                    if mode == QIcon.Active and edge == rim:
                        continue
                    pixmap = icon_art.paint_icon(
                        name, size, ink, ratio, rim_ink=QColor.fromRgba(edge)
                    )
                    built.addPixmap(pixmap, mode)
                    # A delegate that already resolved the selected face must not get Qt's extra
                    # tint.
                    if selected and mode == QIcon.Normal:
                        built.addPixmap(pixmap, QIcon.Selected)
            self._surface_cache[key] = built
        return built

    def icon(self, name: str) -> QIcon:
        if name not in ICON_NAMES:
            raise KeyError(
                f"{name!r} is not a known icon name; add it to ICON_NAMES in "
                "daubed/core/icon_names.py so the vocabulary stays a complete list"
            )
        ink = icon_art.ink_colour()
        active = None
        if name in icon_art.PILOT_EFFECTS:
            # Fusion menus request Active, not Selected, on the highlighted row.
            palette = QApplication.palette()
            face = palette.color(QPalette.Highlight)
            # A text colour that just clears 3:1 can vanish at an antialiased edge.
            active = _contrasting_neutral(face)
        key = (name, ink.rgba(), active.rgba() if active is not None else None)
        built = self._cache.get(key)
        if built is None:
            built = QIcon()
            for size in RENDERED_SIZES:
                for ratio in RENDERED_RATIOS:
                    normal = icon_art.paint_icon(name, size, ink, ratio)
                    built.addPixmap(normal)
                    if active is not None:
                        selected = (normal if active.rgba() == ink.rgba()
                                    else icon_art.paint_icon(name, size, active, ratio))
                        built.addPixmap(selected, QIcon.Active)
            self._cache[key] = built
        return built

    def file_icon(self, path: str) -> QIcon:
        """Decode an addon's PNG, cached by path and modification time.

        **Null, with one session-log line, for a file that will not decode**:
        registration read only its header, so a truncated or corrupt body
        surfaces here, and a menu row without its icon is the right outcome.
        The failure is cached too, so a theme switch does not log it again.
        Built from the decoded image rather than `QIcon(path)`, which is
        non-null for any filename at all, existing or not.
        """
        try:
            mtime = os.stat(path).st_mtime_ns
        except OSError as exc:
            session_log.warning(f"Addon icon unreadable: {path} ({exc.strerror or exc})")
            return QIcon()
        key = (path, mtime)
        built = self._file_cache.get(key)
        if built is None:
            built = QIcon()
            reader = QImageReader(path, b"png")
            # Asked again here: the file may have been replaced since registration read it.
            declared = reader.size()
            if max(declared.width(), declared.height()) > ADDON_ICON_MAX_SIDE:
                pixmap, why = QPixmap(), f"{declared.width()}x{declared.height()}"
            else:
                pixmap = QPixmap.fromImage(reader.read())
                why = reader.errorString()
            if pixmap.isNull():
                session_log.warning(f"Addon icon did not decode: {path} ({why})")
            else:
                built.addPixmap(pixmap)
            self._file_cache[key] = built
        return built

    def has_icons(self) -> bool:
        return True


#: **The drawn set is the module default**, not something `app.py` installs.
#: Every test and the chrome-density tool build a `MainWindow` directly rather
#: than through `app.main()`, and the tool dock is icon-only, so an
#: install-at-startup arrangement would leave every window built outside the
#: real entry point showing the blank-square grid the closed vocabulary exists
#: to prevent, and would have the density tool measuring a toolbar layout no
#: user ever sees.
#:
#: Safe because nothing renders until something asks: `DrawnIconProvider`
#: builds lazily and is never called before a `QApplication` exists, the same
#: lazy-construction rule `checker_pixmap` and `Theme.palette` already follow.
_provider: IconProvider = DrawnIconProvider()


def provider() -> IconProvider:
    return _provider


def set_provider(new_provider: IconProvider) -> IconProvider:
    """Install a provider, returning the previous one.

    Returning the old one is what lets a test install a stub and put the real
    one back without reaching into module state.
    """
    global _provider
    previous = _provider
    _provider = new_provider
    return previous


def icon(name: str) -> QIcon:
    """Convenience for `provider().icon(name)`, the form call sites use."""
    return _provider.icon(name)


class DialogIconButton(QToolButton):
    """Icon-only dialog button that inks its glyph against the painted face."""

    _icon_name = ""

    def set_icon_name(self, name: str) -> None:
        self._icon_name = name
        self._reload_icon()

    def _reload_icon(self) -> None:
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        option.state &= ~(QStyle.State_MouseOver | QStyle.State_Sunken)
        icon = self._face_icon(option) if self._icon_name else QIcon()
        if self.icon().cacheKey() != icon.cacheKey():
            self.setIcon(icon)

    def _face_icon(self, option: QStyleOptionToolButton) -> QIcon:
        sample = QStyleOptionToolButton(option)
        sample.icon = QIcon()
        if not sample.state & QStyle.State_Enabled:
            sample.state |= QStyle.State_Enabled
            sample.state &= ~(QStyle.State_MouseOver | QStyle.State_Sunken)
            group = QPalette.Active if sample.state & QStyle.State_Active else QPalette.Inactive
            sample.palette.setCurrentColorGroup(group)
        pixel = QImage(1, 1, QImage.Format_RGB32)
        pixel.fill(sample.palette.window().color())
        if (sample.state & QStyle.State_AutoRaise and not sample.state &
                (QStyle.State_MouseOver | QStyle.State_Sunken | QStyle.State_On)):
            self._paint_flat_backdrop(pixel, sample.palette.currentColorGroup())
        centre = sample.rect.center()
        painter = QPainter(pixel)
        painter.translate(-centre.x(), -centre.y())
        try:
            self.style().drawComplexControl(QStyle.CC_ToolButton, sample, painter, self)
        finally:
            painter.end()
        face = pixel.pixelColor(0, 0)
        # The structural ink itself carries the edge; give its antialiasing more headroom.
        ink = QColor.fromRgba(_rim(sample.palette.buttonText().color().rgba(), face.rgba(), 7))
        return _provider.surface_icon(self._icon_name, face, ink=ink)

    def _paint_flat_backdrop(self, pixel: QImage, group: QPalette.ColorGroup) -> None:
        # A flat reset button shows its ancestor's fill, including Fusion's tab pane.
        parent = self.parentWidget()
        while parent is not None:
            if isinstance(parent, QTabWidget) and not parent.documentMode():
                style = parent.style()
                option = QStyleOptionTabWidgetFrame()
                parent.initStyleOption(option)
                option.rect = style.subElementRect(QStyle.SE_TabWidgetTabPane, option, parent)
                point = self.mapTo(parent, self.rect().center())
                painter = QPainter(pixel)
                painter.translate(-point.x(), -point.y())
                try:
                    style.drawPrimitive(QStyle.PE_FrameTabWidget, option, painter, parent)
                finally:
                    painter.end()
                return
            if parent.autoFillBackground() or parent.isWindow():
                pixel.fill(parent.palette().color(group, parent.backgroundRole()))
                return
            parent = parent.parentWidget()

    def paintEvent(self, event) -> None:
        if not self._icon_name:
            super().paintEvent(event)
            return
        # Hover and press can both change the face without changing QIcon mode.
        option = QStyleOptionToolButton()
        self.initStyleOption(option)
        option.icon = self._face_icon(option)
        painter = QStylePainter(self)
        try:
            painter.drawComplexControl(QStyle.CC_ToolButton, option)
        finally:
            painter.end()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if self._icon_name and event.type() in (QEvent.PaletteChange, QEvent.StyleChange):
            self._reload_icon()


def operation_icon(spec: str) -> QIcon:
    """The icon an `Operation.icon` string names: null for "", an addon's PNG
    for an `addon:` path, otherwise a name from the vocabulary."""
    if not spec:
        return QIcon()
    if spec.startswith(ADDON_ICON_PREFIX):
        return _provider.file_icon(spec[len(ADDON_ICON_PREFIX):])
    return _provider.icon(spec)
