"""`commands.put_layer`: the addon host's undoable add-or-replace of a named layer.

Headless: the window side lives in `test_addon_host.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.history.commands import LayerWriteRefused, put_layer
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette

W, H = 12, 8
CLEAR = 5  # the transparent index is deliberately not 0


def _palette() -> Palette:
    entries = np.zeros((16, 4), np.uint8)
    entries[:, 0] = np.arange(16) * 10
    entries[:, 3] = 255
    entries[CLEAR, 3] = 0
    return Palette(entries=entries)


def _indexed(*names: str) -> Document:
    layers = [Layer(pixels=np.full((H, W), CLEAR, np.uint8), name=n) for n in names]
    return Document(
        size=Size(W, H), kind=PixelKind.INDEX8, layers=layers, palette=_palette(),
        active_index=len(layers) - 1,
    )


def _rgba(*names: str) -> Document:
    layers = [Layer(pixels=np.zeros((H, W, 4), np.uint8), name=n) for n in names]
    return Document(
        size=Size(W, H), kind=PixelKind.RGBA8, layers=layers, active_index=len(layers) - 1
    )


def _pixels(document: Document, value: int) -> np.ndarray:
    shape = (H, W) if document.kind is PixelKind.INDEX8 else (H, W, 4)
    return np.full(shape, value, np.uint8)


def _names(document: Document) -> list[str]:
    return [layer.name for layer in document.layers]


@pytest.fixture(params=["indexed", "rgba"])
def make(request):
    return _indexed if request.param == "indexed" else _rgba


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, ["bg", "work", "fill", "top"]),
        ({"below": "work"}, ["bg", "fill", "work", "top"]),
        ({"above": "bg"}, ["bg", "fill", "work", "top"]),
        ({"above": "top"}, ["bg", "work", "top", "fill"]),
        ({"below": "bg"}, ["fill", "bg", "work", "top"]),
    ],
)
def test_add_places_the_layer_and_leaves_the_active_layer_alone(make, kwargs, expected):
    document = make("bg", "work", "top")
    document.active_index = 1
    work = document.active_layer
    pixels = _pixels(document, 3)

    assert put_layer(document, "fill", pixels, **kwargs) == "added"
    assert _names(document) == expected
    assert document.active_layer is work
    added = document.layers[expected.index("fill")]
    assert np.array_equal(added.pixels, pixels)
    assert added.pixels is not pixels
    assert document.history.undo_description == "Add Layer"

    document.history.undo(document)
    assert _names(document) == ["bg", "work", "top"]
    assert document.active_layer is work
    document.history.redo(document)
    assert _names(document) == expected
    assert document.active_layer is work


def test_replace_of_a_small_region_records_a_diff_that_undoes_exactly(make):
    document = make("bg", "fill", "work")
    fill = document.layers[1]
    fill.pixels[...] = _pixels(document, 2)
    before = fill.pixels.copy()
    new = before.copy()
    new[2:4, 3:6] = 7
    new[6, 1] = 9

    assert put_layer(document, "fill", new, description="Fill from Lines") == "replaced"
    assert np.array_equal(fill.pixels, new)
    top = document.history.undo_items()[-1]
    assert isinstance(top, PixelDiffItem)
    assert top.description == "Fill from Lines"
    assert document.layers[1] is fill
    assert document.active_index == 2

    document.history.undo(document)
    assert np.array_equal(fill.pixels, before)
    document.history.redo(document)
    assert np.array_equal(fill.pixels, new)


def test_replace_of_every_pixel_falls_back_to_a_snapshot(make):
    # A diff covering every pixel costs one layer, the same as a snapshot's two
    # copies against its own two: `_prefers_diff_tier` sends a tie to the snapshot.
    document = make("bg", "fill")
    fill = document.layers[1]
    new = _pixels(document, 9)
    assert not commands._prefers_diff_tier(fill.pixels.nbytes, new.nbytes)

    before = fill.pixels.copy()

    assert put_layer(document, "fill", new) == "replaced"
    assert isinstance(document.history.undo_items()[-1], SnapshotItem)
    assert document.history.undo_description == "Update Layer"
    document.history.undo(document)
    assert np.array_equal(document.layers[1].pixels, before)
    document.history.redo(document)
    assert np.array_equal(document.layers[1].pixels, new)


@pytest.mark.parametrize("channel", [0, 3])
def test_a_one_channel_rgba_change_is_recorded(channel):
    document = _rgba("bg", "fill")
    new = document.layers[1].pixels.copy()
    new[4, 5, channel] = 200
    assert put_layer(document, "fill", new) == "replaced"
    document.history.undo(document)
    assert not document.layers[1].pixels.any()


def test_a_layers_own_array_is_refused(make):
    document = make("bg", "fill")
    own = document.layers[1].pixels
    with pytest.raises(ValueError, match="copy"):
        put_layer(document, "fill", own)
    with pytest.raises(ValueError, match="copy"):
        put_layer(document, "new", own[:, :])


def test_identical_pixels_record_nothing_and_do_not_touch(make):
    document = make("bg", "fill")
    fill = document.layers[1]
    revision = fill.revision
    assert put_layer(document, "fill", fill.pixels.copy()) == "unchanged"
    assert document.history.undo_items() == ()
    assert fill.revision == revision


def test_replace_keeps_the_layers_own_properties(make):
    document = make("bg", "fill", "work")
    fill = document.layers[1]
    fill.visible = False
    fill.opacity = 0.4
    fill.blend_mode = BlendMode.MULTIPLY
    uid = fill.uid

    put_layer(document, "fill", _pixels(document, 3), below="bg")
    assert document.layers[1] is fill
    assert (fill.visible, fill.opacity, fill.blend_mode, fill.locked, fill.uid) == (
        False, 0.4, BlendMode.MULTIPLY, False, uid,
    )


@pytest.mark.parametrize(
    ("setup", "kwargs", "reason"),
    [
        ("locked", {}, "locked"),
        ("twin", {}, "ambiguous"),
        ("twin-anchor", {"below": "bg"}, "ambiguous"),
        (None, {"below": "nope"}, "no-anchor"),
    ],
)
def test_a_refusal_leaves_document_and_history_untouched(make, setup, kwargs, reason):
    document = make("bg", "fill")
    if setup == "locked":
        document.layers[1].locked = True
    elif setup == "twin":
        document.layers[0].name = "fill"
    elif setup == "twin-anchor":
        document.layers[1].name = "bg"
    name = "fill" if setup in ("locked", "twin") else "new"
    snapshot = [layer.pixels.copy() for layer in document.layers]
    layers = list(document.layers)

    with pytest.raises(LayerWriteRefused) as caught:
        put_layer(document, name, _pixels(document, 3), **kwargs)
    assert caught.value.reason == reason
    assert str(caught.value)
    assert document.layers == layers
    assert all(np.array_equal(a.pixels, b) for a, b in zip(document.layers, snapshot))
    assert document.history.undo_items() == ()


def test_a_locked_layer_does_not_block_adding_a_different_one(make):
    document = make("bg", "fill")
    document.layers[0].locked = True
    assert put_layer(document, "new", _pixels(document, 1), above="bg") == "added"


@pytest.mark.parametrize(
    ("pixels", "kwargs", "error"),
    [
        (np.zeros((H, W), np.uint16), {}, TypeError),
        ([[0] * W] * H, {}, TypeError),
        (np.zeros((H + 1, W), np.uint8), {}, ValueError),
        (np.zeros((H, W, 4), np.uint8), {}, ValueError),
        (np.full((H, W), 16, np.uint8), {}, ValueError),
        (np.zeros((H, W), np.uint8), {"below": "bg", "above": "bg"}, ValueError),
        (np.zeros((H, W), np.uint8), {"name": ""}, ValueError),
    ],
)
def test_a_malformed_call_on_an_indexed_document_raises(pixels, kwargs, error):
    document = _indexed("bg")
    name = kwargs.pop("name", "fill")
    with pytest.raises(error):
        put_layer(document, name, pixels, **kwargs)
    assert _names(document) == ["bg"]
    assert document.history.undo_items() == ()


def test_a_truecolour_document_refuses_indices():
    document = _rgba("bg")
    with pytest.raises(ValueError):
        put_layer(document, "fill", np.zeros((H, W), np.uint8))


def test_the_last_palette_index_is_accepted():
    document = _indexed("bg")
    assert put_layer(document, "fill", np.full((H, W), 15, np.uint8)) == "added"
