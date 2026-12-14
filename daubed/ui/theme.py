"""Global look and metrics, applied once to the QApplication.

The UI requirement is compact by default: small control metrics, tight spacing,
canvas maximised, explicitly resisting Qt's default padding by setting the
metrics once, globally. This module is that one place. Every
widget in the program inherits from here rather than tuning its own padding,
because per-widget tuning is how a UI ends up with six slightly different
spacings and no way to change them together.

Fusion is chosen over the platform's native style deliberately: it renders
identically on every platform, so a density judgement made on one machine still
holds on another. A native style would make that judgement unrepeatable.

**This module picks colours now, when the user names a theme.** System,
the default, still means the desktop's own, so the original "nothing here
picks colours" position survives as the *default* rather than as an
absolute. `apply_theme`/`apply_palette` set a `QPalette` for every other theme;
the canvas furniture colours they carry live in `themes.py`, one decision
about chrome and canvas surround together, not two separately-tuned ones.

**The density judgement is now a measurement, not an opinion.** Run
`tools/chrome_density.py`: it reports each chrome band's height in font-height
units against a frozen reference table, and `--check` exits non-zero if any
band drifts. Tune here and re-run it: this file exists so that tuning is one
file rather than six slightly different paddings with no way to change them
together.
"""

from __future__ import annotations

import gc
from contextlib import contextmanager

from PyQt5.QtGui import QPalette
from PyQt5.QtWidgets import QApplication, QStyleFactory

from daubed.ui import disabled_slider, dock_grip, themes

#: Point size for UI chrome. Qt's default is the desktop font, which is tuned
#: for documents rather than for a tool palette; the reference screenshot's
#: chrome is noticeably smaller than a default Qt window's. Reduced by a point
#: rather than pinned to an absolute size, so a user who has scaled their
#: desktop font up for legibility keeps that relative choice.
FONT_POINT_SIZE_DELTA = -1

#: Minimum point size the delta may reach. Without a floor, a desktop already
#: set to a small font would end up at an unreadable one.
FONT_POINT_SIZE_FLOOR = 7

#: Compact metrics, in pixels. Starting points chosen by eye, and left alone
#: because the bands they govern measured inside tolerance untuned, unlike
#: STATUS_SLIDER_HEIGHT below, which is a measured result.
TOOLBAR_ICON_SIZE = 16
DOCK_TITLE_MARGIN = 2
LAYOUT_SPACING = 3
LAYOUT_MARGIN = 3

#: Height cap for the status bar's zoom slider. The status bar grows to its
#: tallest child, and a slider's natural height is several pixels more than a
#: label's, so an uncapped one makes the whole bar taller to hold one
#: control. Not so thin that it stops being grabbable.
STATUS_SLIDER_HEIGHT = 14

#: Qt style sheet carrying the metrics a QStyle cannot express. Kept small and
#: entirely about spacing, still no colours, now for a second reason as
#: well as the first: colours travel in a `QPalette`, and a stylesheet colour
#: would override it per-widget and defeat a theme switch.
_COMPACT_STYLESHEET = f"""
QMainWindow::separator {{ width: {DOCK_TITLE_MARGIN}px;
                          height: {DOCK_TITLE_MARGIN}px; }}
QToolBar {{ spacing: {LAYOUT_SPACING}px;
            padding: {LAYOUT_MARGIN}px;
            border: none; }}
QStatusBar {{ padding: 0px; }}
QStatusBar::item {{ border: none; }}
/* A button and a slider both stand taller than a label, and the status bar
   grows to its tallest child, so without these the bar pays for the zoom
   control twice over. Measured: 30px down to 28px, 1.67 down to 1.56 font
   heights against a reference of 1.36. */
QStatusBar QToolButton {{ padding: 0px; margin: 0px; }}
QStatusBar QSlider {{ max-height: {STATUS_SLIDER_HEIGHT}px; }}
QMenuBar {{ padding: 0px; }}
QDockWidget {{ font-weight: bold; }}
"""

#: Marks a QApplication whose font has already had the delta applied.
#:
#: The delta is *relative*, so applying it twice shrinks the font twice
#: (12pt to 11pt to 10pt), and nothing about the result looks wrong enough to
#: notice. It matters because the chrome density measurement normalizes every
#: band by the font height, so a second call would silently move the yardstick
#: rather than the thing being measured. Style and style sheet are genuinely
#: idempotent and are re-applied unconditionally; only the font needs guarding.
#:
#: A property on the application rather than module state, so it cannot
#: outlive the object it describes.
_FONT_APPLIED_PROPERTY = "daubedThemeFontApplied"


#: Marks a QApplication that has had its original palette captured, holding
#: the captured `QPalette` itself once set.
#:
#: Captured **lazily, on first override, not eagerly on every `apply_theme`
#: call.** Capturing eagerly would make "has an override ever happened" a
#: third piece of session-global state `reset_theme` would have to clear
#: separately; one property carries both facts at once; absent means never
#: overridden, present means "here is what to restore".
_DEFAULT_PALETTE_PROPERTY = "daubedDefaultPalette"


@contextmanager
def _gc_paused():
    """Defer cyclic garbage collection across a palette dispatch.

    Qt is mid-dispatch over every widget and calls back into Python
    overrides (`event`, `changeEvent`), each of which can allocate enough to
    trigger a collection. A collection there can free a Python-owned widget
    held only by a reference cycle (an unparented dialog its creator
    dropped), deleting a QWidget Qt is about to visit: measured as a
    segfault inside `setPalette`. Deferred, not forced, so a theme switch
    costs nothing extra; the prior enabled state is restored either way.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def reset_theme(app: QApplication) -> None:
    """Undo a palette override, restoring the desktop's own palette.

    The test-isolation seam: theme state lives on the session-wide
    `QApplication` the whole suite shares, so a test that overrides the
    palette and does not clean up leaves every test after it themed. Called
    from an autouse fixture at teardown. **Must not touch the font or style
    sheet**: every other test's chrome-density numbers depend on the themed
    font staying applied, and the delta is relative to whatever it is now.

    **Also clears the active-theme-name property, found missing by
    measurement.** This function predates `themes._ACTIVE_NAME_PROPERTY`
    (written when a theme was only ever a `QPalette`), and without
    this, a test that switched to Dark leaves the *name* stuck at `"dark"`
    even once the palette itself is correctly restored. The next test's
    fresh window then reads `themes.active()` as Dark from construction, so
    a live re-switch to Dark measures no change at all: both "before" and
    "after" are already Dark. Caught by running two theme-touching tests
    back to back, not by either alone.

    **Pushes the restored palette to every existing widget for the same
    reason `apply_palette` does**. See `_push_palette_to_existing_widgets`.
    """
    default = app.property(_DEFAULT_PALETTE_PROPERTY)
    if default is None:
        return
    with _gc_paused():
        app.setPalette(default)
        app.setProperty(_DEFAULT_PALETTE_PROPERTY, None)
        app.setProperty(themes._ACTIVE_NAME_PROPERTY, None)
        _push_palette_to_existing_widgets(app)


def desktop_palette(app: QApplication) -> QPalette:
    """The palette System stands for: the desktop's, captured before a theme
    first overrode it, else the live one when none has."""
    default = app.property(_DEFAULT_PALETTE_PROPERTY)
    return QPalette(default if default is not None else app.palette())


def apply_theme(app: QApplication, name: str = themes.DEFAULT.name) -> None:
    """Apply the style, font size, compact metrics and named theme's palette
    to `app`. The **startup bundler**, called once from `app.main()`.

    Safe to call again: repeat calls leave the font exactly where the first
    one put it, which matters because tests apply it to the session-scoped
    QApplication that other tests also use. **Do not route a live,
    already-running window's theme switch through this**. Use
    `apply_palette` instead. `MainWindow` is built dozens of times per test
    run, and routing that through this bundler would re-run the font delta
    and reinstall the style sheet on every test window in the suite, theming
    windows deliberately left unthemed today. An unthemed window is a point
    larger in every font and tens of pixels taller, enough to flip a
    persistence test that resizes to a boundary value.
    """
    style = QStyleFactory.create("Fusion")
    if style is not None:
        # Wrapped so each dock title gets its grip texture. This is the only
        # install site, so a window built without `apply_theme` has no grip,
        # which is what a test asserting on one has to account for. The same
        # holds for the disabled-slider dimming around it.
        app.setStyle(disabled_slider.wrap(dock_grip.wrap(style)))
    # QStyleFactory.create returns None if the platform build lacks Fusion.
    # Every mainstream PyQt5 wheel ships it, so this is a defensive branch
    # rather than an expected path, and falling back to the platform default
    # is strictly better than raising in a user's face at startup.

    if not app.property(_FONT_APPLIED_PROPERTY):
        font = app.font()
        if font.pointSize() > 0:
            # pointSize() returns -1 when the font was specified in pixels, in
            # which case there is no point size to adjust and leaving it alone
            # is the only correct move.
            target = max(
                FONT_POINT_SIZE_FLOOR, font.pointSize() + FONT_POINT_SIZE_DELTA
            )
            font.setPointSize(target)
            app.setFont(font)
        app.setProperty(_FONT_APPLIED_PROPERTY, True)

    app.setStyleSheet(_COMPACT_STYLESHEET)
    apply_palette(app, name)


def apply_palette(app: QApplication, name: str) -> None:
    """Set (or restore) `app`'s palette for the named theme, and nothing
    else, never the style, font or style sheet.

    The live-switch entry point: called from `apply_theme` at startup, and
    directly by anything switching an already-running application's theme
    (a `MainWindow` at construction, the Theme tab's grid). Kept
    narrow on purpose. See `apply_theme`'s docstring for what routing a
    live switch through the bundler would break.

    **System** (`theme.palette is None`) means *do not touch the palette at
    all* if nothing was ever captured: the literal no-change-on-upgrade
    guarantee, and what keeps a live desktop-theme change propagating. If a
    capture exists (an earlier switch away from System in this session), it
    is restored, which is the only way back.

    **Otherwise**, the desktop palette is captured if not already, then the
    theme's own palette is set.
    """
    theme = themes.by_name(name)
    app.setProperty(themes._ACTIVE_NAME_PROPERTY, theme.name)

    if theme.palette is None:
        default = app.property(_DEFAULT_PALETTE_PROPERTY)
        if default is None:
            return
        palette = default
    else:
        if app.property(_DEFAULT_PALETTE_PROPERTY) is None:
            app.setProperty(_DEFAULT_PALETTE_PROPERTY, QPalette(app.palette()))
        palette = theme.palette()

    with _gc_paused():
        app.setPalette(palette)
        _push_palette_to_existing_widgets(app)


def _push_palette_to_existing_widgets(app: QApplication) -> None:
    """Force every already-built widget to the application's current
    palette. No-op at startup, when this runs before any widget exists.

    **Measured, not assumed.** `QApplication.setPalette()` is documented to
    repaint every widget live, but on this build (at least under the
    `offscreen` QPA platform this test suite runs on) a widget with a
    parent never receives a `PaletteChange` (or `ApplicationPaletteChange`)
    event from an application-level palette change at all, not even a
    `QMainWindow`'s own direct `QLabel` child; only a genuinely top-level,
    unparented widget does. Calling `setPalette()` on each widget
    individually delivers it reliably, because that is a *widget*-level
    call, and Qt's delivery of a widget-level palette change is the part
    that is actually solid.

    **Would clobber a widget with a genuinely one-off local palette**, which
    is why this stays a blanket sweep rather than a conditional one: the only
    local `QPalette` outside this module is the theme editor's preview, and
    that dialog is modal, so no theme switch can run while it is open.
    Revisit this if a non-modal widget ever keeps a local palette.

    **`update()` as well, because a theme is more than its palette.** Two
    themes can share a palette and differ in canvas colours, and then no
    `PaletteChange` fires (measured: 0 events), so nothing else would repaint
    what draws the checkerboard.
    """
    palette = app.palette()
    for widget in app.allWidgets():
        widget.setPalette(palette)
        widget.update()
