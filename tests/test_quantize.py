"""Quantize: snap every colour onto the document's own former palette.

Qt-free throughout, like `daubed.ops` itself: every test here builds a plain
`Document` and drives `apply`/`availability` with a literal `dict`/`Document`,
never a window.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.ops.base import Availability
from daubed.ops.quantize import (
    QUANTIZE_INDEXED_REASON,
    QUANTIZE_NO_PALETTE_REASON,
    QuantizeOperation,
)
from tests.ops_fixtures import adversarial_palette, indexed_doc, rgba_doc


def _corners_palette(transparent: tuple[int, ...] = ()) -> Palette:
    """Black, red, green, blue: four corners of RGB space, so "nearest" always
    has one clear answer and a wrong metric shows up immediately."""
    entries = np.array(
        [[0, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]],
        dtype=np.uint8,
    )
    entries[list(transparent), 3] = 0
    return Palette(entries=entries, trns_length=4)


def _converted_doc(*, w: int = 6, h: int = 4, palette: Palette | None = None):
    """A truecolour document carrying a `former_palette`, the shape a real
    Convert to Truecolour leaves behind."""
    doc = rgba_doc(w=w, h=h)
    doc.former_palette = palette if palette is not None else _corners_palette()
    return doc


# ----------------------------------------------------------------------
# Availability
# ----------------------------------------------------------------------


def test_quantize_refuses_an_indexed_document():
    availability = QuantizeOperation().availability(indexed_doc())
    assert availability == Availability(False, QUANTIZE_INDEXED_REASON)


def test_quantize_refuses_a_truecolour_document_with_no_former_palette():
    doc = rgba_doc()
    assert doc.former_palette is None
    availability = QuantizeOperation().availability(doc)
    assert availability == Availability(False, QUANTIZE_NO_PALETTE_REASON)


def test_quantize_is_available_on_a_truecolour_document_with_a_former_palette():
    assert QuantizeOperation().availability(_converted_doc()).enabled is True


# ----------------------------------------------------------------------
# Correctness
# ----------------------------------------------------------------------


def test_quantize_snaps_every_colour_to_the_nearest_entry():
    doc = _converted_doc(w=2, h=2)
    pixels = doc.layers[0].pixels
    pixels[0, 0] = (250, 5, 5, 255)  # near red
    pixels[0, 1] = (5, 250, 5, 255)  # near green
    pixels[1, 0] = (5, 5, 250, 255)  # near blue
    pixels[1, 1] = (5, 5, 5, 255)  # near black

    changed = QuantizeOperation().apply(doc, {})

    assert changed is True
    result = doc.layers[0].pixels
    assert np.array_equal(result[0, 0, :3], (255, 0, 0))
    assert np.array_equal(result[0, 1, :3], (0, 255, 0))
    assert np.array_equal(result[1, 0, :3], (0, 0, 255))
    assert np.array_equal(result[1, 1, :3], (0, 0, 0))


def test_quantize_never_touches_alpha():
    doc = _converted_doc(w=1, h=1)
    doc.layers[0].pixels[0, 0] = (250, 5, 5, 137)
    QuantizeOperation().apply(doc, {})
    assert doc.layers[0].pixels[0, 0, 3] == 137


def test_quantize_excludes_the_transparent_entry_by_default():
    """**The defect this guards against**: the target palette's own
    transparent index (usually 247 on Doom's palette) can duplicate
    an opaque colour, and a nearest search that considered it could
    punch a hole in an otherwise-opaque sprite."""
    doc = _converted_doc(w=1, h=1, palette=_corners_palette(transparent=(0,)))
    doc.layers[0].pixels[0, 0] = (0, 0, 0, 255)  # an exact match for the hole

    QuantizeOperation().apply(doc, {})

    result = doc.layers[0].pixels[0, 0]
    assert tuple(result[:3]) != (0, 0, 0)
    assert result[3] == 255, "alpha must stay opaque despite the RGB snap"


def test_quantize_returns_false_and_records_nothing_when_already_exact():
    doc = _converted_doc(w=2, h=1)
    doc.layers[0].pixels[0, 0] = (255, 0, 0, 255)
    doc.layers[0].pixels[0, 1] = (0, 255, 0, 255)
    before = doc.history.undo_items()

    changed = QuantizeOperation().apply(doc, {})

    assert changed is False
    assert doc.history.undo_items() == before


def test_quantize_records_one_undo_item():
    doc = _converted_doc(w=2, h=1)
    doc.layers[0].pixels[0, 0] = (250, 5, 5, 255)
    QuantizeOperation().apply(doc, {})
    assert len(doc.history.undo_items()) == 1
    assert isinstance(doc.history.undo_items()[0], SnapshotItem)


def test_quantize_output_only_uses_colours_the_palette_actually_had():
    """The membership property itself, over a realistic image and a
    realistically sized (256-entry) palette. The corner-case test above
    hand-checks 4 pixels against a 4-entry palette where every source colour
    is already unique, so it says nothing about the reduce-to-uniques path
    that a real image with repeated colours actually exercises."""
    rng = np.random.default_rng(11)
    entries = np.empty((256, 4), dtype=np.uint8)
    entries[:, :3] = rng.integers(0, 256, size=(256, 3), dtype=np.uint8)
    entries[:, 3] = 255
    palette = Palette(entries=entries, trns_length=256)

    doc = _converted_doc(w=32, h=32, palette=palette)
    doc.layers[0].pixels[:, :, :3] = rng.integers(
        0, 256, size=(32, 32, 3), dtype=np.uint8
    )
    doc.layers[0].pixels[:, :, 3] = 255

    QuantizeOperation().apply(doc, {})

    eligible = {tuple(int(c) for c in rgb) for rgb in palette.entries[:, :3]}
    result_rgbs = doc.layers[0].pixels[:, :, :3].reshape(-1, 3)
    assert {tuple(int(c) for c in rgb) for rgb in result_rgbs} <= eligible


def test_quantize_against_the_adversarial_palette_uses_only_its_own_colours():
    """`adversarial_palette()` (short, a transparent index away from 0, a
    real partial-alpha ramp) as the *target* palette, which nothing else in
    this file has exercised in that position."""
    palette = adversarial_palette()
    rng = np.random.default_rng(13)
    doc = _converted_doc(w=16, h=12, palette=palette)
    doc.layers[0].pixels[:, :, :3] = rng.integers(
        0, 256, size=(12, 16, 3), dtype=np.uint8
    )
    doc.layers[0].pixels[:, :, 3] = 255

    QuantizeOperation().apply(doc, {})

    eligible = {
        tuple(int(c) for c in rgb)
        for rgb, alpha in zip(palette.entries[:, :3], palette.entries[:, 3])
        if alpha != 0
    }
    result_rgbs = doc.layers[0].pixels[:, :, :3].reshape(-1, 3)
    assert {tuple(int(c) for c in rgb) for rgb in result_rgbs} <= eligible


def test_quantize_can_still_land_on_a_partial_alpha_entry():
    """A membership check alone cannot tell "reachable" from "narrower than
    it should be": excluding a partial-alpha entry from candidacy by mistake
    (treating "opaque" as the exclusion condition instead of "fully
    transparent") would still leave every output colour a member of the
    palette, just never that one. Only `adversarial_palette()` has entries
    with real partial alpha (64/128/192) to catch this with; every other
    fixture in this file is either fully opaque or fully transparent."""
    palette = adversarial_palette()
    doc = _converted_doc(w=1, h=1, palette=palette)
    doc.layers[0].pixels[0, 0] = (40, 50, 60, 255)  # exact match for entry 1 (alpha 64)

    QuantizeOperation().apply(doc, {})

    assert tuple(int(c) for c in doc.layers[0].pixels[0, 0, :3]) == (40, 50, 60)


def test_quantize_is_idempotent():
    """A second run over already-quantised pixels must be a true no-op: no
    change reported, no history item recorded."""
    doc = _converted_doc(w=4, h=4)
    doc.layers[0].pixels[:, :, :3] = (250, 5, 5)

    assert QuantizeOperation().apply(doc, {}) is True
    before = doc.history.undo_items()

    assert QuantizeOperation().apply(doc, {}) is False
    assert doc.history.undo_items() == before


def test_quantize_respects_a_selection():
    doc = _converted_doc(w=4, h=1)
    doc.layers[0].pixels[:] = (250, 5, 5, 255)  # near red everywhere
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 1))

    QuantizeOperation().apply(doc, {})

    result = doc.layers[0].pixels
    assert np.array_equal(result[0, 0, :3], (255, 0, 0)), "inside the selection"
    assert np.array_equal(result[0, 1, :3], (255, 0, 0)), "inside the selection"
    assert np.array_equal(result[0, 2, :3], (250, 5, 5)), "outside: untouched"
    assert np.array_equal(result[0, 3, :3], (250, 5, 5)), "outside: untouched"
