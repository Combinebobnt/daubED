"""The open-time preference for images tagged with a non-sRGB colour profile.

Keep (the default) opens the stored numbers as they are with the tagged
warning; Convert converts a truecolour image to sRGB as it opens and leaves
it clean, while an indexed image, one opened as truecolour from an indexed
file, or a .daub document, is left as stored with a warning naming Image >
Color Profile....
"""

from __future__ import annotations

import zlib

import numpy as np
import pytest

from daubed.core import color_profile as cp
from daubed.core.layer import PixelKind
from daubed.ui import prompts
from daubed.ui.main_window import MainWindow
from daubed.ui.settings import WindowSettings
from tests import icc_fixture, png_fixtures

P3_ICC = icc_fixture.p3_profile()
SRGB_ICC = icc_fixture.srgb_profile()
P3_WARNING = cp.TAGGED_WARNING.format(description="Display P3")
CONVERTED_WARNING = cp.CONVERTED_ON_OPEN_WARNING.format(description="Display P3")
INDEXED_WARNING = cp.INDEXED_NOT_CONVERTED_WARNING.format(description="Display P3")

#: Mid-saturation colours a P3 to sRGB conversion visibly moves.
COLOURS = np.array(
    [[200, 120, 80], [30, 200, 60], [90, 40, 220], [250, 250, 20]], dtype=np.uint8
)


def iccp(icc: bytes, name: bytes = b"Display P3") -> bytes:
    return name + b"\x00\x00" + zlib.compress(icc)


def truecolour_png(path, *chunks: tuple[str, bytes]):
    pixels = np.repeat(COLOURS[:, None, :], 4, axis=1)
    path.write_bytes(
        png_fixtures.build_png(
            4, 4, 8, 2, pixels,
            extra_chunks=tuple(("before_plte", t, d) for t, d in chunks),
        )
    )
    return path


def indexed_png(path, *chunks: tuple[str, bytes]):
    """Eight entries, index 5 transparent, every index used."""
    palette = np.zeros((8, 3), dtype=np.uint8)
    palette[:4] = COLOURS
    palette[4:] = COLOURS[::-1] // 2 + 60
    indices = np.arange(16, dtype=np.uint8).reshape(4, 4) % 8
    trns = bytes([255] * 5 + [0])
    path.write_bytes(
        png_fixtures.build_png(
            4, 4, 8, 3, indices,
            palette=palette.tobytes(),
            trns=trns,
            extra_chunks=tuple(("before_plte", t, d) for t, d in chunks),
        )
    )
    return path


@pytest.fixture
def settings(tmp_path):
    from PyQt5.QtCore import QSettings

    return WindowSettings(QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat))


@pytest.fixture
def window(qapp, settings, prompt):
    from tests.qt_teardown import dispose

    win = MainWindow(settings=settings)
    yield win
    prompt.answer = prompts.Decision.DISCARD
    win.close()
    dispose(qapp, win)


def convert_on(window):
    window.set_open_tagged_profile("convert")
    return window


def test_keep_is_the_default_and_opens_a_p3_file_as_stored(window, tmp_path):
    path = truecolour_png(tmp_path / "p3.png", ("iCCP", iccp(P3_ICC)))
    assert window.open_tagged_profile == "keep"

    window.load_path(path)
    document = window.document

    assert document.color_profile.icc == P3_ICC
    stored = np.repeat(COLOURS[:, None, :], 4, axis=1)
    assert np.array_equal(document.layers[0].pixels[:, :, :3], stored)
    assert P3_WARNING in document.warnings
    assert CONVERTED_WARNING not in document.warnings


def test_convert_converts_a_truecolour_p3_file_with_nothing_to_undo(window, tmp_path):
    path = truecolour_png(tmp_path / "p3.png", ("iCCP", iccp(P3_ICC)))
    stored = np.dstack([np.repeat(COLOURS[:, None, :], 4, axis=1), np.full((4, 4), 255, np.uint8)])
    expected = cp.to_srgb(stored, cp.ColorProfile(icc=P3_ICC))
    assert not np.array_equal(expected, stored)

    convert_on(window).load_path(path)
    document = window.document

    assert np.array_equal(document.layers[0].pixels, expected)
    assert document.color_profile is None
    assert document.history.undo_items() == ()
    assert not window.windowTitle().startswith("*")


def test_a_file_converted_on_open_closes_without_asking(window, tmp_path, prompt):
    path = truecolour_png(tmp_path / "p3.png", ("iCCP", iccp(P3_ICC)))
    convert_on(window).load_path(path)

    document = window.document
    window.close_document(0)
    assert prompt.calls == 0
    assert window.document is None
    assert document.history.is_clean is True


def test_a_file_converted_on_open_says_so_in_place_of_the_tag(window, tmp_path):
    path = truecolour_png(tmp_path / "p3.png", ("iCCP", iccp(P3_ICC)))
    convert_on(window).load_path(path)
    document = window.document

    assert P3_WARNING not in document.warnings
    assert document.warnings[-1] == CONVERTED_WARNING
    assert window.status_message == CONVERTED_WARNING


def test_the_converted_warning_names_the_way_back():
    assert "Keep" in CONVERTED_WARNING
    assert "Images tagged with another colour profile" in CONVERTED_WARNING
    assert "open it again" in CONVERTED_WARNING


def test_convert_leaves_an_indexed_p3_file_as_stored_with_the_command_named(
    window, tmp_path
):
    path = indexed_png(tmp_path / "p3-indexed.png", ("iCCP", iccp(P3_ICC)))
    convert_on(window).load_path(path)
    document = window.document

    assert document.kind is PixelKind.INDEX8
    assert document.color_profile.icc == P3_ICC
    assert np.array_equal(document.palette.entries[:4, :3], COLOURS)
    assert np.array_equal(
        document.layers[0].pixels, np.arange(16, dtype=np.uint8).reshape(4, 4) % 8
    )
    assert document.history.undo_items() == ()
    assert P3_WARNING not in document.warnings
    assert document.warnings[-1] == INDEXED_WARNING
    assert "Image > Color Profile..." in INDEXED_WARNING


def test_convert_leaves_an_indexed_file_opened_as_truecolour_as_stored(
    window, tmp_path
):
    path = indexed_png(tmp_path / "p3-indexed.png", ("iCCP", iccp(P3_ICC)))
    window.set_open_indexed_as_truecolour(True)
    convert_on(window).load_path(path)
    document = window.document

    assert document.kind is PixelKind.RGBA8
    assert document.former_palette is not None
    assert np.array_equal(document.former_palette.entries[:4, :3], COLOURS)
    assert np.array_equal(document.layers[0].pixels[0, :4, :3], COLOURS)
    assert document.color_profile.icc == P3_ICC
    assert document.history.undo_items() == ()
    assert document.warnings[-1] == INDEXED_WARNING


def test_convert_leaves_a_p3_daub_document_as_stored(window, tmp_path):
    """A .daub's tag was saved by its author, so opening it rewrites nothing."""
    from daubed.core.history import commands
    from daubed.io import daub_doc, png_doc

    source = truecolour_png(tmp_path / "p3.png", ("iCCP", iccp(P3_ICC)))
    path = tmp_path / "p3.daub"
    daub_doc.save(png_doc.load(source), path)
    convert_on(window).load_path(path)
    document = window.document

    assert document.color_profile.icc == P3_ICC
    assert np.array_equal(
        document.layers[0].pixels[:, :, :3], np.repeat(COLOURS[:, None, :], 4, axis=1)
    )
    assert document.history.undo_items() == ()
    native = cp.NATIVE_NOT_CONVERTED_WARNING.format(description="Display P3")
    assert document.warnings[-1] == native
    assert P3_WARNING not in document.warnings
    commands.convert_to_srgb(document)
    assert native not in document.warnings


@pytest.mark.parametrize("as_truecolour", [False, True], ids=["indexed", "as-truecolour"])
@pytest.mark.parametrize("command", ["convert", "assign"])
def test_the_command_named_takes_its_warning_back(window, tmp_path, as_truecolour, command):
    """Once the tag is gone, the sentence about it must not linger for a
    later status message to repeat."""
    from daubed.core.history import commands

    path = indexed_png(tmp_path / "p3-indexed.png", ("iCCP", iccp(P3_ICC)))
    window.set_open_indexed_as_truecolour(as_truecolour)
    convert_on(window).load_path(path)
    document = window.document
    assert INDEXED_WARNING in document.warnings

    if command == "convert":
        commands.convert_to_srgb(document)
    else:
        commands.assign_color_profile(document, None)
    assert INDEXED_WARNING not in document.warnings


@pytest.mark.parametrize(
    "chunks",
    [
        (),
        (("iCCP", iccp(SRGB_ICC, b"sRGB")),),
        (("sRGB", b"\x00"),),
    ],
    ids=["untagged", "srgb-icc", "srgb-chunk"],
)
def test_convert_leaves_an_untagged_or_srgb_file_alone(window, tmp_path, chunks):
    path = truecolour_png(tmp_path / "plain.png", *chunks)
    convert_on(window).load_path(path)
    document = window.document

    assert np.array_equal(
        document.layers[0].pixels[:, :, :3], np.repeat(COLOURS[:, None, :], 4, axis=1)
    )
    assert CONVERTED_WARNING not in document.warnings
    assert not any(w.startswith("this image was tagged") for w in document.warnings)


def test_convert_leaves_a_tag_it_cannot_convert_with_its_load_warning(window, tmp_path):
    """A gamma-only tag has no ICC profile to convert from."""
    gamma_18 = (55556).to_bytes(4, "big")
    path = truecolour_png(tmp_path / "gamma.png", ("gAMA", gamma_18))
    convert_on(window).load_path(path)
    document = window.document

    assert document.color_profile.gamma == 55556
    said = cp.load_warning(document.color_profile)
    assert said is not None and said in document.warnings
    assert document.warnings[-1] == said
