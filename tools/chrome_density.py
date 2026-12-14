#!/usr/bin/env python3
"""Chrome density harness: the "is the chrome compact?" judgement, as numbers.

The UI requirement is that the canvas is maximised and the chrome around it
stays out of the way. That is a visual judgement, and a visual judgement made
by eye against a screenshot is not repeatable: it drifts with the reader, the
monitor and the day. This turns it into a measurement.

It does four things:

1. **Detects horizontal bands in an image**: `ink_bands()` (contiguous runs
   of rows containing dark pixels) and `uniform_rows()`. The same two functions
   run over a reference screenshot (`--reference`) and over daubED's own
   `window.grab()`, so the two sides are measured the same way rather than one
   by hand and one by code.
2. **Measures daubED structurally**: menu bar, toolbar, status bar and canvas
   heights straight from Qt, at a pinned window size, document and zoom level.
3. **Cross-checks structure against render**: asserts the band boundaries Qt
   reports are where ink actually lands in the grab. This is the bridge that
   lets the *test* assert cheap exact widget geometry while still knowing that
   geometry is what gets painted.
4. **Reports in normalized units** beside the frozen reference table below.

**Normalized by font height, not by menu-bar height.** Menu bar height is one
of the things the theme tunes, so normalizing by it would let the gate be
passed by making the menu bar taller. `QFontMetrics(app.font()).height()` is
DPI-invariant, window-size-invariant, and untouched by the metrics under test.

Usage:
    python3 tools/chrome_density.py [--json] [--reference PATH] [--check]

`--reference` is optional and takes a screenshot of any editor to measure the
same way; without it only daubED is measured, against the frozen table.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from daubed.core.document import Document  # noqa: E402
from daubed.core.geometry import Size  # noqa: E402
from daubed.core.layer import Layer, PixelKind  # noqa: E402
from daubed.core.palette import Palette  # noqa: E402

# ----------------------------------------------------------------------
# The frozen reference table
# ----------------------------------------------------------------------

#: Band heights in pixels, measured once from a 1710x1341 screenshot of a
#: mature raster editor at its default layout, using the detectors below.
#: Frozen here as numbers rather than re-derived on every run: the screenshot
#: is proprietary artwork and cannot ship in this repo, so a check that needed
#: it present would be inert for everyone who clones this.
#:
#: The sum of every band is 1341 exactly. The title bar (56px) belongs to the
#: window manager and is excluded, leaving a client height of 1285.
REFERENCE_CLIENT_HEIGHT = 1285
REFERENCE_BANDS: dict[str, int] = {
    "menu_bar": 45,
    "toolbar": 52,
    "options_strip": 56,
    "canvas": 1092,
    "status_bar": 40,
}

#: The reference's own `QFontMetrics::height()` equivalent, derived rather than
#: measured: a screenshot does not state its font. Its menu ink band is 21px
#: cap-to-descender, and for the UI font in question cap+descender is about
#: 0.95 em, so em is about 22.1px and the line height about 29.4px.
#:
#: This is the weakest number in the file, so it is checked two ways. A
#: glyph-matched ink comparison puts the reference's menu ink at 21px against
#: daubED's ~14.6px, a ratio of 1.44 against the font-height ratio of 1.63:
#: agreement within 13%. And daubED's menu and status bars, written before this
#: derivation existed and never tuned against it, both land inside the
#: tolerance below.
REFERENCE_FONT_HEIGHT = 29.4

#: The bands daubED actually ships today. The tool-options strip joined them
#: when the pencil grew options to put in it, so this is now every chrome band
#: the reference table names except the canvas, which is a residual rather
#: than a target - see `measure` on why it is bounded by a floor instead.
MEASURED_BANDS = ("menu_bar", "toolbar", "options_strip", "status_bar")

#: Two-sided, per band. Band height is `font_height + padding` (affine, not
#: proportional), so the ratio genuinely drifts across machines and fonts, and
#: the derived reference font height carries about 13% uncertainty of its own.
#: The gate's job is catching "Qt's default padding doubled the chrome", not
#: fine-tuning by eye. Tighter would fail on a different font through no fault
#: of the layout; looser would be a smoke test.
#:
#: Asserted **per band and two-sided, never against the sum**. An upper bound
#: alone passes a toolbar that failed to build at all; a sum passes "toolbar
#: missing plus status bar at double height".
BAND_TOLERANCE = 0.25

#: The canvas viewport must be at least this fraction of the client height.
#: This is the one assertion that directly encodes the actual design goal;
#: the per-band bounds catch a different failure. Note it is a *floor*, so it
#: can only fail by the chrome growing: the band-set assertion is what
#: catches the opposite failure of a band vanishing and the fraction improving
#: for the wrong reason.
CANVAS_FLOOR = 0.80

#: The pinned configuration. Every number reported by `measure()` is taken at
#: exactly this window size, document and zoom level, or "repeatable" is a
#: claim rather than a property.
PINNED_WINDOW_SIZE = (1710, 1285)
PINNED_DOCUMENT_SIZE = (640, 480)

#: A pixel counts as ink when it deviates from its region's own background by
#: more than this, on any channel. Relative rather than absolute: an absolute
#: level tuned for light chrome (`INK_THRESHOLD = 0x40`, "below this on all
#: three channels") reads every row of dark chrome as ink, since dark chrome
#: sits under 0x40 itself, silently disabling the "this band was never
#: painted" check under a dark theme. A colourful glyph now counts as ink too,
#: because it means the band was painted; requiring darkness on every channel
#: used to read a colourful icon as not-text.
INK_CONTRAST = 0x40


def reference_band_ratios() -> dict[str, float]:
    """The frozen reference table in font-height units."""
    return {
        name: height / REFERENCE_FONT_HEIGHT
        for name, height in REFERENCE_BANDS.items()
    }


# ----------------------------------------------------------------------
# Detectors: pure numpy, no Qt
# ----------------------------------------------------------------------


def background_colour(pixels: np.ndarray) -> tuple[int, int, int]:
    """The modal RGB triple of a region.

    Modal, not median: chrome is large flat areas with sparse glyphs, which is
    what a mode finds and a median smears towards grey.
    """
    flat = pixels[:, :, :3].reshape(-1, 3).astype(np.uint32)
    packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    values, counts = np.unique(packed, return_counts=True)
    mode = int(values[np.argmax(counts)])
    return ((mode >> 16) & 0xFF, (mode >> 8) & 0xFF, mode & 0xFF)


def ink_rows(
    pixels: np.ndarray,
    contrast: int = INK_CONTRAST,
    background: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Boolean per row: does this row contain a pixel that deviates from the
    background by more than `contrast`, on any channel?

    `background` defaults to this region's own modal colour. Pass it
    explicitly only when the slice under test is too small to have a
    reliable mode of its own and the surrounding region's background is
    already known.
    """
    if background is None:
        background = background_colour(pixels)
    bg = np.array(background, dtype=np.int16)
    deviation = np.abs(pixels[:, :, :3].astype(np.int16) - bg)
    return (deviation > contrast).any(axis=2).any(axis=1)


def uniform_rows(pixels: np.ndarray) -> np.ndarray:
    """Boolean per row: is every pixel in this row the same colour?

    A flat separator, a gutter or an empty toolbar reads as uniform, so runs of
    these are the negative space between bands.
    """
    first = pixels[:, :1, :3]
    return (pixels[:, :, :3] == first).all(axis=(1, 2))


def runs_of(flags: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs as (start, end_exclusive) pairs."""
    bands: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(bool(f) for f in flags):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            bands.append((start, index))
            start = None
    if start is not None:
        bands.append((start, len(flags)))
    return bands


def ink_bands(
    pixels: np.ndarray, contrast: int = INK_CONTRAST
) -> list[tuple[int, int]]:
    """Contiguous runs of rows containing ink, as (start, end_exclusive)."""
    return runs_of(ink_rows(pixels, contrast))


# ----------------------------------------------------------------------
# Qt-side measurement
# ----------------------------------------------------------------------


def pinned_document() -> Document:
    """The document every measurement is taken against.

    Synthetic rather than a real asset on purpose. The point of pinning is
    determinism, not realism, and a synthetic document keeps this measurable in
    a plain checkout with no corpus present. It is indexed because that is the
    document kind this program is built around.

    Deliberately light: the canvas must contribute no ink of its own, or the
    render cross-check would read image content as chrome text.
    """
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, :3] = 0xD0
    entries[:, 3] = 255
    entries[0, 3] = 0  # one transparent index, so the checkerboard path runs
    width, height = PINNED_DOCUMENT_SIZE
    pixels = np.full((height, width), 1, dtype=np.uint8)
    return Document(
        size=Size(width, height),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=Palette(entries=entries, trns_length=1),
    )


def build_pinned_window():
    """A `MainWindow` at the pinned size, showing the pinned document at 1:1.

    Loads through the real `load_path` rather than reaching into private state,
    so what is measured is what a user's window does. The temporary file exists
    only for the duration of the load: the document is wholly in memory after
    it.
    """
    from daubed.io import png_doc
    from daubed.ui.main_window import MainWindow

    window = MainWindow()
    window.resize(*PINNED_WINDOW_SIZE)
    window.show()

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "pinned.png"
        png_doc.save(pinned_document(), path)
        window.load_path(path)

    # Pin the zoom explicitly. `set_document` picks a fit-to-window step, which
    # is deterministic but depends on the viewport size the measurement is
    # trying to establish; 1:1 is stated rather than derived.
    window.canvas.zoom_actual()
    return window


def _band_widgets(window) -> dict[str, object]:
    """The widget behind each named band, skipping bands not built yet.

    **Toolbars are matched by object name, not by position.** Taking
    `findChildren(QToolBar)[0]` was fine while there was one, and the moment a
    second row appeared its ink belonged to no band at all - which
    `cross_check` reports as "ink at rows X..Y belongs to no band", reading
    like a rendering defect rather than like a harness that was never told
    about a new band. Measured, on the first attempt at adding the strip.
    """
    from PyQt5.QtWidgets import QToolBar

    from daubed.ui.document_strip import DOCUMENT_STRIP_OBJECT_NAME
    from daubed.ui.main_window import TOOLBAR_OBJECT_NAME
    from daubed.ui.toolbars import OPTIONS_STRIP_OBJECT_NAME

    by_name = {
        TOOLBAR_OBJECT_NAME: "toolbar",
        OPTIONS_STRIP_OBJECT_NAME: "options_strip",
        # Registered here so its ink counts toward a real band instead of
        # reading as unclaimed, but deliberately left out of MEASURED_BANDS:
        # REFERENCE_BANDS' numbers come from a proprietary screenshot that
        # predates this strip, so a target height for it here would be
        # invented rather than measured.
        DOCUMENT_STRIP_OBJECT_NAME: "document_strip",
    }
    widgets: dict[str, object] = {"menu_bar": window.menuBar()}
    for bar in window.findChildren(QToolBar):
        band = by_name.get(bar.objectName())
        if band is not None:
            widgets[band] = bar
    widgets["canvas"] = window.canvas
    widgets["status_bar"] = window.statusBar()
    return widgets


def measure_structure(window) -> dict[str, dict[str, int]]:
    """Each band's top and height in window coordinates, straight from Qt."""
    from PyQt5.QtCore import QPoint

    bands: dict[str, dict[str, int]] = {}
    for name, widget in _band_widgets(window).items():
        if not widget.isVisible():
            continue
        top = widget.mapTo(window, QPoint(0, 0)).y()
        bands[name] = {"top": top, "height": widget.height()}
    return bands


def grab_pixels(window) -> np.ndarray:
    """`window.grab()` as an (h, w, 3) uint8 array.

    Qt allocates the image and this only ever reads it, so the buffer is
    wrapped once and copied immediately: a numpy view onto a QImage silently
    disagrees with it the moment Qt writes.
    """
    from PyQt5.QtGui import QImage

    image = window.grab().toImage().convertToFormat(QImage.Format_RGB888)
    width, height = image.width(), image.height()
    stride = image.bytesPerLine()
    buffer = image.bits()
    buffer.setsize(stride * height)
    flat = np.frombuffer(buffer, dtype=np.uint8).reshape(height, stride)
    return flat[:, : width * 3].reshape(height, width, 3).copy()


def cross_check(
    structure: dict[str, dict[str, int]], pixels: np.ndarray
) -> list[str]:
    """Discrepancies between where Qt says the bands are and where ink lands.

    Two ways this can fail, and both are real. A chrome band that Qt reports
    but that contains no ink was never painted: the geometry is a fiction.
    Ink outside every band means something is painting where no widget claims
    to be, which is the case that would make the structural numbers a lie.

    **The background is derived per region, never per image.** A whole-image
    mode is the *document's* colour, not the chrome's (the canvas is 80%+
    of the pixels), so every chrome row would deviate from it and the "was
    this band ever painted" check could never fire, for a different reason
    than the absolute-threshold bug this replaced but with the same vacuous
    result. Each band, and each maximal contiguous uncovered run, gets its own
    modal background instead.
    """
    problems: list[str] = []
    height = pixels.shape[0]

    covered = np.zeros(height, dtype=bool)
    for band in structure.values():
        covered[band["top"] : band["top"] + band["height"]] = True

    for name, band in structure.items():
        if name == "canvas":
            continue
        top, bottom = band["top"], band["top"] + band["height"]
        if not ink_rows(pixels[top:bottom]).any():
            problems.append(f"{name}: Qt reports rows {top}..{bottom} but no ink")

    for start, end in runs_of(~covered):
        local_ink = ink_rows(pixels[start:end])
        for local_start, local_end in runs_of(local_ink):
            problems.append(
                f"ink at rows {start + local_start}..{start + local_end} "
                "belongs to no band"
            )

    return problems


def measure(window) -> dict:
    """The full report for a built window."""
    from PyQt5.QtGui import QFontMetrics
    from PyQt5.QtWidgets import QApplication

    font_height = QFontMetrics(QApplication.instance().font()).height()
    structure = measure_structure(window)
    pixels = grab_pixels(window)

    client_height = window.height()
    viewport_height = window.canvas.viewport().height()

    ratios = reference_band_ratios()
    bands = {}
    for name, band in structure.items():
        entry = {
            "px": band["height"],
            "top": band["top"],
            "fh": band["height"] / font_height,
        }
        if name in MEASURED_BANDS:
            # The canvas is deliberately not bounded this way. Its reference
            # height is a residual of a chrome set daubED does not match (the
            # reference pays for a tool-options strip that is deferred here),
            # so a canvas *larger* than the reference's is the goal, not a
            # deviation. The floor below is what constrains it.
            target = ratios[name]
            entry["target_fh"] = target
            entry["target_px"] = target * font_height
            entry["within_tolerance"] = (
                abs(entry["fh"] - target) <= target * BAND_TOLERANCE
            )
        bands[name] = entry

    return {
        "font_height": font_height,
        "window_size": [window.width(), window.height()],
        "bands": bands,
        "band_set": sorted(name for name in structure if name in MEASURED_BANDS),
        "canvas_viewport_height": viewport_height,
        "canvas_fraction": viewport_height / client_height,
        "canvas_floor": CANVAS_FLOOR,
        "cross_check": cross_check(structure, pixels),
        "reference": {
            "client_height": REFERENCE_CLIENT_HEIGHT,
            "font_height": REFERENCE_FONT_HEIGHT,
            "bands_px": dict(REFERENCE_BANDS),
            "bands_fh": ratios,
        },
    }


def measure_reference(path: Path) -> dict:
    """Run the same detectors over a screenshot, for the human's eyes only.

    Read through daubED's own PNG reader, so the harness dogfoods the codec and
    needs no extra dependency.
    """
    from daubed.core.document import save_flatten
    from daubed.io import png_doc

    document = png_doc.load(path)
    flat = save_flatten(document)
    if flat.ndim == 2:
        assert document.palette is not None
        flat = document.palette.entries[flat]

    return {
        "path": str(path),
        "size": [document.size.w, document.size.h],
        "ink_bands": ink_bands(flat),
        "uniform_runs": [
            (start, end) for start, end in runs_of(uniform_rows(flat))
            if end - start > 1
        ],
    }


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def _format(report: dict) -> str:
    lines = [
        f"font height {report['font_height']} px, "
        f"window {report['window_size'][0]}x{report['window_size'][1]}",
        "",
        f"{'band':<14}{'px':>7}{'fh':>8}{'target fh':>11}{'':>4}",
    ]
    for name, band in report["bands"].items():
        target = band.get("target_fh")
        if target is None:
            lines.append(f"{name:<14}{band['px']:>7}{band['fh']:>8.2f}{'-':>11}")
            continue
        mark = "ok" if band["within_tolerance"] else "OUT"
        lines.append(
            f"{name:<14}{band['px']:>7}{band['fh']:>8.2f}{target:>11.2f}{mark:>4}"
        )

    fraction = report["canvas_fraction"]
    floor = report["canvas_floor"]
    lines += [
        "",
        f"canvas viewport {report['canvas_viewport_height']} px "
        f"= {fraction:.1%} of client height "
        f"({'ok' if fraction >= floor else 'BELOW'} floor {floor:.0%})",
    ]
    problems = report["cross_check"]
    lines.append(
        "structure vs render: agrees"
        if not problems
        else "structure vs render:\n  " + "\n  ".join(problems)
    )

    reference = report["reference"]
    lines += ["", "frozen reference table:"]
    for name, px in reference["bands_px"].items():
        lines.append(f"  {name:<16}{px:>6} px{reference['bands_fh'][name]:>8.2f} fh")
    return "\n".join(lines)


def _passes(report: dict) -> bool:
    if report["cross_check"]:
        return False
    if report["canvas_fraction"] < report["canvas_floor"]:
        return False
    return all(
        band.get("within_tolerance", True) for band in report["bands"].values()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument(
        "--reference",
        type=Path,
        help="a screenshot to run the same band detectors over, for comparison",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if any band is outside tolerance",
    )
    parser.add_argument(
        "--theme",
        default=None,
        help="theme name to measure under, one of the theme registry's; "
        "defaults to the registry's own default",
    )
    args = parser.parse_args(argv)

    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication

    from daubed.ui import themes
    from daubed.ui.theme import apply_palette, apply_theme

    if args.theme and args.theme not in themes.NAMES:
        parser.error(
            f"unknown theme {args.theme!r}; expected one of {', '.join(themes.NAMES)}"
        )

    app = QApplication.instance() or QApplication([])
    apply_theme(app, args.theme or themes.DEFAULT.name)

    window = build_pinned_window()
    # After the window: one built with no settings applies System as it builds.
    if args.theme:
        apply_palette(app, args.theme)
        app.processEvents()
    try:
        report = measure(window)
        if args.reference:
            report["reference_image"] = measure_reference(args.reference)
    finally:
        window.close()

    if args.json:
        print(json.dumps(report, indent=2, default=list))
    else:
        print(_format(report))
        if "reference_image" in report:
            image = report["reference_image"]
            print(f"\n{image['path']} {image['size'][0]}x{image['size'][1]}")
            print("  ink bands:   ", image["ink_bands"])
            print("  uniform runs:", image["uniform_runs"])
            print(
                "\n  Corroborates the frozen table rather than regenerating it.\n"
                "  Ink alone cannot: a chrome band whose icons are colourful\n"
                "  rather than dark registers as empty, and floating panels put\n"
                "  ink inside the canvas band. Read the two signals together."
            )

    return 0 if not args.check or _passes(report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
