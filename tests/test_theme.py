"""The global theme: what it sets, and that setting it twice is not setting it
twice as hard.

Appearance is unverifiable from a headless test run: these assert the
mechanism, not the look.
"""

import pytest
from PyQt5.QtGui import QFontMetrics

from daubed.ui.theme import (
    FONT_POINT_SIZE_DELTA,
    FONT_POINT_SIZE_FLOOR,
    apply_palette,
    apply_theme,
)


@pytest.fixture
def themed(qapp):
    """The session application with the theme applied.

    No teardown: the theme is deliberately global and the application is
    session-scoped, so putting the font back would fight every other test that
    wants the themed one. That is safe precisely because of the property this
    module asserts: applying it again is a no-op.
    """
    apply_theme(qapp)
    return qapp


def test_the_font_delta_is_applied_once(themed):
    """The delta is *relative*, so an unguarded second call shrinks the font
    again (12pt to 11pt to 10pt) and the result looks plausible at every
    step. The density measurement normalizes by font height, so that would move
    the yardstick instead of the thing being measured."""
    size = themed.font().pointSize()
    height = QFontMetrics(themed.font()).height()

    for _ in range(3):
        apply_theme(themed)

    assert themed.font().pointSize() == size
    assert QFontMetrics(themed.font()).height() == height


def test_the_font_is_smaller_than_the_desktop_default(themed):
    """Only meaningful for a point-sized desktop font; a pixel-sized one has no
    point size to adjust and is left alone."""
    assert FONT_POINT_SIZE_DELTA < 0
    assert themed.font().pointSize() >= FONT_POINT_SIZE_FLOOR


def test_a_style_sheet_carrying_only_metrics_is_installed(themed):
    """True under System, the default. Light and Dark set a `QPalette` and
    never a stylesheet colour, which is exactly what this assertion pins,
    and `test_the_style_sheet_carries_no_colour_under_dark_either` below is
    its Dark twin, proving it as a mechanism rather than a System-only
    coincidence."""
    sheet = themed.styleSheet()
    assert "QToolBar" in sheet
    assert "color:" not in sheet


def test_reset_theme_is_a_no_op_when_nothing_was_overridden(qapp):
    """Nothing to restore yet: a future `apply_palette` is what will set
    the capture property. Calling `reset_theme` before that must not raise
    or touch the palette."""
    from daubed.ui.theme import reset_theme

    before = qapp.palette()
    reset_theme(qapp)
    assert qapp.palette() == before


def test_reset_theme_restores_a_captured_palette(qapp):
    """The mechanism a later palette-switching entry point will drive,
    exercised directly since nothing sets the capture property yet."""
    from PyQt5.QtGui import QColor, QPalette

    from daubed.ui.theme import _DEFAULT_PALETTE_PROPERTY, reset_theme

    original = QPalette(qapp.palette())
    qapp.setProperty(_DEFAULT_PALETTE_PROPERTY, original)
    changed = QPalette(original)
    changed.setColor(QPalette.Window, QColor("#123456"))
    qapp.setPalette(changed)

    reset_theme(qapp)

    assert qapp.palette().color(QPalette.Window) == original.color(QPalette.Window)
    assert qapp.property(_DEFAULT_PALETTE_PROPERTY) is None


# ----------------------------------------------------------------------
# apply_palette: the live-switch entry point
# ----------------------------------------------------------------------


def test_setstyle_does_not_clobber_an_explicit_palette(qapp):
    """`apply_theme` sets the style before the palette, an order that is only
    safe if a later `setStyle` leaves an explicitly-set palette alone.
    Verified on this build rather than assumed from another one."""
    from PyQt5.QtGui import QColor, QPalette
    from PyQt5.QtWidgets import QStyleFactory

    from daubed.ui.theme import _DEFAULT_PALETTE_PROPERTY

    # Captured so `reset_theme_state` puts the shared app's palette back.
    qapp.setProperty(_DEFAULT_PALETTE_PROPERTY, QPalette(qapp.palette()))
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#123456"))
    qapp.setPalette(palette)
    qapp.setStyle(QStyleFactory.create("Fusion"))
    assert qapp.palette().color(QPalette.Window) == QColor("#123456")


def test_system_sets_no_palette_on_a_fresh_app(qapp):
    """The literal no-change-on-upgrade guarantee: nothing has ever
    overridden the palette, so System must not touch it either."""
    from PyQt5.QtGui import QPalette

    before = QPalette(qapp.palette())
    apply_palette(qapp, "system")
    assert qapp.palette() == before


def test_dark_then_system_restores_the_captured_palette_exactly(qapp):
    from PyQt5.QtGui import QPalette

    before = QPalette(qapp.palette())
    apply_palette(qapp, "dark")
    assert qapp.palette() != before
    apply_palette(qapp, "system")
    assert qapp.palette() == before


def test_dark_applied_twice_is_idempotent(qapp):
    from PyQt5.QtGui import QPalette

    apply_palette(qapp, "dark")
    once = QPalette(qapp.palette())
    apply_palette(qapp, "dark")
    assert qapp.palette() == once


def test_an_unknown_theme_name_resolves_to_system(qapp):
    """`by_name`'s own fallback, exercised through the entry point that
    actually reaches it."""
    from PyQt5.QtGui import QPalette

    before = QPalette(qapp.palette())
    apply_palette(qapp, "nonsense")
    assert qapp.palette() == before


def test_apply_palette_leaves_the_font_and_stylesheet_untouched(themed):
    """The whole reason `apply_palette` is a separate entry point from
    `apply_theme`, see its docstring."""
    size = themed.font().pointSize()
    sheet = themed.styleSheet()
    apply_palette(themed, "dark")
    assert themed.font().pointSize() == size
    assert themed.styleSheet() == sheet


def test_the_style_sheet_carries_no_colour_under_dark_either(themed):
    """Pins the palette approach as a *mechanism*, not a Light-theme
    coincidence: a stylesheet colour would override a QPalette per-widget and
    defeat the switch."""
    apply_palette(themed, "dark")
    assert "color:" not in themed.styleSheet()


# ----------------------------------------------------------------------
# No cyclic GC inside a palette dispatch
# ----------------------------------------------------------------------


@pytest.mark.parametrize("enabled", [True, False])
def test_no_collection_runs_inside_a_widget_override_during_a_palette_dispatch(qapp, enabled):
    """A collection there can free a cycle-held widget Qt is about to visit,
    which segfaulted a gate worker inside `setPalette`. Threshold 1 forces a
    collection on the first allocation, so an `event()` override reached from
    the dispatch collects unless the guard is in place.

    The probe records only a collection whose stack has a widget override
    between it and `theme.py`: `by_name`, `setProperty` and the guard's own
    entry all allocate before collection is paused, so a flag around the
    whole call would go red with the guard in place."""
    import gc
    import sys

    from daubed.ui.option_fields import OptionComboBox
    from daubed.ui.theme import reset_theme

    combo = OptionComboBox()
    combo.addItems(["one", "two"])
    hits = []

    def probe(phase, info):
        if phase != "start":
            return
        frame = sys._getframe(1)
        seen_override = False
        while frame is not None:
            code = frame.f_code
            if code.co_name in ("event", "changeEvent"):
                seen_override = True
            elif code.co_filename.endswith("theme.py") and code.co_name in (
                "apply_palette",
                "reset_theme",
            ):
                if seen_override:
                    hits.append(code.co_name)
                return
            frame = frame.f_back

    threshold = gc.get_threshold()
    was_enabled = gc.isenabled()
    (gc.enable if enabled else gc.disable)()
    gc.callbacks.append(probe)
    gc.set_threshold(1)
    try:
        apply_palette(qapp, "dark")
        after_apply = gc.isenabled()
        reset_theme(qapp)
        after_reset = gc.isenabled()
    finally:
        gc.set_threshold(*threshold)
        gc.callbacks.remove(probe)
        (gc.enable if was_enabled else gc.disable)()
        combo.deleteLater()

    assert hits == []
    assert after_apply is enabled
    assert after_reset is enabled
