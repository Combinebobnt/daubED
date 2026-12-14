"""The density gate: chrome band heights in font-height units.

The UI requirement is a maximised canvas with compact chrome around it. This
asserts that as numbers rather than trusting an eye, because an eye is not
repeatable across readers, monitors or days.

Two separable claims, and both are needed:

- the *test* asserts widget geometry, which is cheap and exact and needs no
  image at all;
- the *tool* asserts that geometry is what actually gets painted, via the
  structure-vs-render cross-check, which is what stops the geometry being a
  fiction.

The reference numbers are frozen constants in `tools/chrome_density.py` rather
than re-derived here. The screenshot they came from is proprietary and cannot
ship in this repo, so a check that needed it present would be inert for anyone
who cloned this.
"""

import numpy as np
import pytest

from daubed.ui.theme import apply_theme
from tools.chrome_density import (
    BAND_TOLERANCE,
    CANVAS_FLOOR,
    INK_CONTRAST,
    MEASURED_BANDS,
    background_colour,
    build_pinned_window,
    ink_bands,
    ink_rows,
    measure,
    reference_band_ratios,
    runs_of,
    uniform_rows,
)

#: The bands the window ships. The tool-options strip is deferred until there
#: are tool options to put in it, so this is deliberately a subset of the
#: reference's bands, and whatever adds the strip must extend this.
EXPECTED_BANDS = ["menu_bar", "options_strip", "status_bar", "toolbar"]


@pytest.fixture
def pinned(qapp):
    apply_theme(qapp)
    window = build_pinned_window()
    yield window
    window.close()
    window.deleteLater()


@pytest.fixture
def report(pinned):
    return measure(pinned)


# ----------------------------------------------------------------------
# Detectors
# ----------------------------------------------------------------------


def _rows(*colours, background=(0x2B, 0x2B, 0x2B)):
    """A background-filled 8-pixel-wide image, one row per colour, each with
    a single cell set to it.

    Width 8, not 1: a 1-pixel-wide row is uniform by construction, so a
    contrast-*relative* detector has no background of its own to deviate
    from and reads everything as ink-free regardless of colour.
    """
    rows = [[background] * 8 for _ in colours]
    for row, colour in zip(rows, colours):
        row[3] = colour
    return np.array(rows, dtype=np.uint8)


def test_background_colour_is_the_modal_rgb():
    """Modal, not median or mean: chrome is a large flat area with sparse
    glyphs, which is what a mode finds."""
    pixels = np.array(
        [[(0x50, 0x50, 0x50)] * 6 + [(0xFF, 0xFF, 0xFF)] * 2], dtype=np.uint8
    )
    assert background_colour(pixels) == (0x50, 0x50, 0x50)


def test_ink_rows_finds_pixels_that_deviate_from_the_background():
    pixels = _rows((0x2B, 0x2B, 0x2B), (0xE8, 0xE8, 0xE8))
    assert list(ink_rows(pixels)) == [False, True]


def test_ink_rows_requires_deviation_past_the_contrast():
    background = (0x2B, 0x2B, 0x2B)
    at_the_line = tuple(c + INK_CONTRAST for c in background)
    past_the_line = tuple(c + INK_CONTRAST + 1 for c in background)
    pixels = _rows(at_the_line, past_the_line, background=background)
    assert list(ink_rows(pixels)) == [False, True]


def test_a_saturated_glyph_counts_as_ink():
    """A colourful icon deviates from a neutral background just as much as a
    dark glyph does, and now counts as ink, meaning the band was really
    painted. The retired absolute-darkness rule required every channel to be
    dark, which read a saturated icon as not-text."""
    pixels = _rows((0x2B, 0x2B, 0xE8))
    assert list(ink_rows(pixels)) == [True]


def test_the_positive_control_for_contrast_relative_detection():
    """Verified by reverting `ink_rows` to the retired absolute `<= threshold`
    form and confirming this goes red: a flat 0x2B row (darker than the
    retired 0x40 threshold) used to read as ink regardless of content, and a
    lighter glyph on it used to read as not-ink."""
    flat = np.full((1, 8, 3), 0x2B, dtype=np.uint8)
    glyph = flat.copy()
    glyph[0, 3] = (0xE8, 0xE8, 0xE8)
    assert not ink_rows(flat).any()
    assert ink_rows(glyph).all()


def test_uniform_rows_marks_flat_rows_only():
    pixels = np.array(
        [[(9, 9, 9), (9, 9, 9)], [(9, 9, 9), (8, 9, 9)]], dtype=np.uint8
    )
    assert list(uniform_rows(pixels)) == [True, False]


def test_runs_of_collects_contiguous_trues_including_a_trailing_run():
    flags = np.array([False, True, True, False, True])
    assert runs_of(flags) == [(1, 3), (4, 5)]


def test_ink_bands_are_half_open_runs_of_ink_rows():
    background = (0x2B, 0x2B, 0x2B)
    pixels = _rows(
        background, (0xE8, 0xE8, 0xE8), (0xE8, 0xE8, 0xE8), background,
        (0xE8, 0xE8, 0xE8), background=background,
    )
    assert ink_bands(pixels) == [(1, 3), (4, 5)]


# ----------------------------------------------------------------------
# The gate
# ----------------------------------------------------------------------


def test_the_expected_set_of_bands_is_present(report):
    """Asserted as a *set*, not just as heights. Every other assertion here is
    a bound on a number, and a band that failed to build produces no number to
    bound, so without this, losing the toolbar entirely would read as the
    chrome getting more compact."""
    assert report["band_set"] == EXPECTED_BANDS


@pytest.mark.parametrize("band", EXPECTED_BANDS)
def test_each_band_is_within_tolerance_of_the_reference(report, band):
    """Two-sided and per band, never against the sum. An upper bound alone
    passes a band that failed to build; a sum passes "toolbar missing plus
    status bar at double height"."""
    measured = report["bands"][band]
    assert measured["within_tolerance"], (
        f"{band} is {measured['fh']:.2f} fh, outside "
        f"{measured['target_fh']:.2f} +/- {BAND_TOLERANCE:.0%}"
    )


def test_the_canvas_viewport_holds_most_of_the_window(report):
    """The one assertion that directly encodes the design goal. It is a floor,
    so it can only fail by the chrome growing. The band-set assertion above
    catches the opposite failure."""
    assert report["canvas_fraction"] >= CANVAS_FLOOR


def test_the_canvas_is_not_bounded_by_the_reference_band(report):
    """The reference pays for a tool-options strip this window does not have, so
    a canvas taller than its 37 fh is the goal rather than a deviation."""
    assert "within_tolerance" not in report["bands"]["canvas"]
    assert report["bands"]["canvas"]["fh"] > reference_band_ratios()["canvas"]


def test_qt_geometry_agrees_with_what_gets_painted(report):
    """The bridge between the cheap assertion and the real one. A band Qt
    reports but never paints, or ink landing where no widget claims to be,
    makes every structural number above a fiction."""
    assert report["cross_check"] == []


def test_the_normalizer_is_the_font_and_not_the_chrome(report):
    """Normalizing by menu-bar height would let the gate be passed by making
    the menu bar taller. Font height is DPI-invariant, window-size-invariant
    and untouched by the metrics under test."""
    assert report["font_height"] > 0
    assert report["font_height"] != report["bands"]["menu_bar"]["px"]


# ----------------------------------------------------------------------
# The negative control
# ----------------------------------------------------------------------


def test_the_gate_fails_when_the_chrome_is_inflated(pinned):
    """Both shipped bands pass untuned, so a green gate proves the harness
    *runs*, not that it *discriminates*, and catching a bad normalizer early
    is the whole reason this was built first.

    The style sheet is set on the window rather than on the application, so the
    inflation cannot leak into the session-scoped QApplication that every other
    Qt test shares.
    """
    before = measure(pinned)
    assert before["bands"]["menu_bar"]["within_tolerance"]

    pinned.setStyleSheet("QMenuBar { padding-top: 40px; padding-bottom: 40px; }")
    after = measure(pinned)

    assert after["bands"]["menu_bar"]["px"] > before["bands"]["menu_bar"]["px"]
    assert not after["bands"]["menu_bar"]["within_tolerance"]


def test_the_gate_catches_chrome_that_matches_its_own_background(pinned):
    """The failure the render cross-check exists to catch: Qt reports a band's geometry, but
    nothing was painted differently from its background. Unlike
    `setVisible(False)`, the widget stays visible and reported: the band
    drops out of the check only from painting no ink, which is the point.

    Stylesheet is set on the *window*, never the app, so it cannot leak into
    the session-scoped QApplication every other Qt test shares, same
    precaution as the inflation control above. The Dark half of this control
    lands once the theme registry exists.
    """
    pinned.setStyleSheet("QMenuBar { color: palette(window); }")
    report = measure(pinned)
    assert any(p.startswith("menu_bar:") for p in report["cross_check"])


def test_the_gate_catches_chrome_that_matches_its_own_background_under_dark(
    qapp, pinned
):
    """The Dark half of the control above: the same mechanism has to catch a
    genuinely unpainted band under dark chrome too, not only under the light
    chrome the absolute-threshold bug was measured against: that gap is the
    whole reason the cross-check compares against the band's own background."""
    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "dark")
    pinned.setStyleSheet("QMenuBar { color: palette(window); }")
    report = measure(pinned)
    assert any(p.startswith("menu_bar:") for p in report["cross_check"])


def test_every_shipped_band_has_a_reference_target():
    """A band measured against no target is a number nobody is reading."""
    ratios = reference_band_ratios()
    assert all(band in ratios for band in MEASURED_BANDS)


def test_real_dark_chrome_agrees_with_its_own_geometry(qapp, pinned):
    """The other side of the two controls above: genuinely painted Dark
    chrome must **not** trip the same check that catches unpainted chrome.
    Band heights are palette-independent (Fusion metrics read no colours),
    so this is the assertion that `--check --theme dark` exits 0 rests on."""
    from daubed.ui.theme import apply_palette

    apply_palette(qapp, "dark")
    report = measure(pinned)
    assert report["cross_check"] == []
