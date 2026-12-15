"""Document <-> `.daub` bridge tests.

**The persist table is the specification, and this file is where it is
checked.** A native format that drops a field fails in a way nothing on screen
shows: the document looks right, and the loss only appears the next time it is
exported. So every field the format claims to keep is asserted individually
here, and the ones it deliberately drops are asserted to be absent.

Two habits this file keeps on purpose:

- **Compared field by field, never `loaded == saved`.** `Layer` is `eq=False`
  (two identical layers are still two layers), and `restore_indexed_on_save`
  and `history` are `compare=False`, so whole-document equality would pass
  while the format dropped the very fields that are hardest to get right.
- **Container bytes are hand-built for the reader tests**, in the spirit of
  tests/png_fixtures.py. A reader bug that hides behind a matching writer bug
  makes the round-trip tautological, and the round-trip is most of this file.

The corpus round-trip through this format (`tools/corpus_roundtrip.py
--via-native`) is the primary check on provenance surviving; these fixtures
cover what no corpus file contains: every corpus document is single-layer,
none carries a blend mode, an opacity or a selection, and every indexed one
puts its transparent index at 0.
"""

from __future__ import annotations

import json
import os
import struct
import tracemalloc
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from daubed.core.document import Document, SourceInfo, save_flatten
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history import commands
from daubed.core.layer import BlendMode, Layer, PixelKind, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.core.resolution import Resolution, ResolutionUnit
from daubed.core.selection import Selection, pack_mask, unpack_mask
from daubed.io import daub_doc, formats, png_chunks, png_codec, png_doc
from daubed.io.daub_doc import DaubError, document_from_daub, document_to_daub
from tests import png_fixtures

SIZE = Size(7, 5)


# ----------------------------------------------------------------------
# Fixtures for what no corpus file contains
# ----------------------------------------------------------------------


def make_palette(n: int = 16, transparent: int = 5) -> Palette:
    """An indexed palette whose transparent index is **not** 0.

    Every other indexed fixture in this suite puts it at 0, which makes a
    `np.zeros` blank layer accidentally correct and hides the "writes index 0
    over everything" bug entirely: it composites, validates and saves
    perfectly well, and is only wrong on screen.
    """
    entries = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        entries[i] = (i * 11 % 256, (255 - i * 9) % 256, i * 5 % 256, 255)
    entries[transparent, 3] = 0
    return Palette(entries=entries, trns_length=n)


def indexed_doc(bit_depth: int = 8, layers: int = 1) -> Document:
    palette = make_palette()
    stack = []
    for i in range(layers):
        pixels = np.full((SIZE.h, SIZE.w), 5, dtype=np.uint8)
        pixels[i % SIZE.h, :] = (i + 1) % 16 if bit_depth == 8 else (i + 1) % 16
        stack.append(Layer(pixels=pixels, name=f"Layer {i}"))
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=stack,
        palette=palette,
        save_bit_depth=bit_depth,
    )


def rgba_doc(layers: int = 1) -> Document:
    stack = []
    for i in range(layers):
        pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
        pixels[:, :, 0] = 10 * (i + 1)
        pixels[:, :, 3] = 128
        stack.append(Layer(pixels=pixels, name=f"Layer {i}"))
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=stack)


def round_trip(doc: Document, tmp_path: Path) -> Document:
    """doc -> .daub on disk -> doc. Through a real file, so the container and
    the atomic write are on the path rather than only the two halves."""
    path = tmp_path / "document.daub"
    daub_doc.save(doc, path)
    return daub_doc.load(path)


def assert_layers_match(loaded: Document, original: Document) -> None:
    assert len(loaded.layers) == len(original.layers)
    for got, want in zip(loaded.layers, original.layers):
        np.testing.assert_array_equal(got.pixels, want.pixels)
        for scalar in ("name", "visible", "locked", "opacity", "blend_mode"):
            assert getattr(got, scalar) == getattr(want, scalar), scalar


# ----------------------------------------------------------------------
# The persist table, row by row
# ----------------------------------------------------------------------


def test_a_layer_stack_survives_with_every_scalar(tmp_path):
    """The whole point of the format: layers, order, and the five scalars the
    Layers panel drives. No PNG in the corpus can be multi-layer."""
    doc = rgba_doc(layers=4)
    doc.layers[1].set_blend_mode(BlendMode.COLOR_DODGE)
    doc.layers[1].set_opacity(0.35)
    doc.layers[2].set_visible(False)
    doc.layers[3].set_locked(True)
    doc.layers[3].set_name("Top of the stack")
    doc.active_index = 2

    loaded = round_trip(doc, tmp_path)

    assert_layers_match(loaded, doc)
    assert loaded.layers[1].blend_mode is BlendMode.COLOR_DODGE
    assert loaded.layers[1].opacity == 0.35
    assert loaded.layers[2].visible is False
    assert loaded.layers[3].locked is True
    assert loaded.active_index == 2, "reopening on a different layer is visible"


def test_nested_layer_groups_survive_with_fresh_uids_and_all_fields(tmp_path):
    doc = rgba_doc(layers=4)
    outer = LayerGroup(next_uid(), "Outer", opacity=0.6, blend_mode=BlendMode.MULTIPLY)
    middle = LayerGroup(next_uid(), "Middle", parent=outer.uid, locked=True)
    inner = LayerGroup(next_uid(), "Inner", parent=middle.uid, blend_mode=BlendMode.NORMAL)
    doc.layer_groups = (inner, middle, outer)  # parent records need not come first
    for layer, group in zip(doc.layers[1:], doc.layer_groups):
        layer.set_group(group.uid)
    commands.set_group_field(doc, inner.uid, "visible", False)
    doc.collapsed_groups = frozenset({inner.uid, outer.uid})
    doc.active_index = 2
    doc.active_group = outer.uid
    assert doc.history.can_undo

    loaded = round_trip(doc, tmp_path)
    got_inner, got_middle, got_outer = loaded.layer_groups
    assert_layers_match(loaded, doc)
    np.testing.assert_array_equal(save_flatten(loaded), save_flatten(doc))
    assert [layer.group_uid for layer in loaded.layers] == [
        None, got_inner.uid, got_middle.uid, got_outer.uid,
    ]
    assert got_inner.parent == got_middle.uid
    assert got_middle.parent == got_outer.uid
    assert got_outer.parent is None
    for got, want in zip(loaded.layer_groups, doc.layer_groups):
        for field in ("name", "visible", "locked", "opacity", "blend_mode"):
            assert getattr(got, field) == getattr(want, field), field
    old_uids = {node.uid for node in (*doc.layers, *doc.layer_groups)}
    new_uids = {node.uid for node in (*loaded.layers, *loaded.layer_groups)}
    assert len(new_uids) == 7 and old_uids.isdisjoint(new_uids)
    assert loaded.collapsed_groups == frozenset({got_inner.uid, got_outer.uid})
    assert loaded.active_index == 2
    assert loaded.active_group is None
    assert loaded.history.is_clean and not loaded.history.can_undo

    # This fixture has no source path to update on reopening. A fresh set of
    # uids, and leaving the active group behind, must not change the bytes.
    reopened = tmp_path / "reopened.daub"
    daub_doc.save(loaded, reopened)
    assert reopened.read_bytes() == (tmp_path / "document.daub").read_bytes()


def test_a_grouped_document_writes_version_2_with_manifest_local_ids(tmp_path):
    doc = indexed_doc(bit_depth=4, layers=3)
    outer = LayerGroup(next_uid(), "Outer")
    inner = LayerGroup(next_uid(), "Inner", parent=outer.uid, locked=True)
    doc.layer_groups = (outer, inner)
    doc.layers[1].set_group(inner.uid)
    doc.layers[2].set_group(outer.uid)
    doc.collapsed_groups = frozenset({inner.uid})
    doc.active_index = 1
    doc.active_group = inner.uid
    loaded = round_trip(doc, tmp_path)

    with zipfile.ZipFile(tmp_path / "document.daub") as zf:
        text = zf.read("manifest.json").decode()
        assert zf.namelist() == [
            "mimetype", "manifest.json", "layers/000.png", "layers/001.png", "layers/002.png",
        ]
    assert '"format_version": 2,' in text
    manifest = json.loads(text)
    assert manifest["groups"] == [
        dict(id=0, parent=None, name="Outer", visible=True, locked=False,
             opacity=1.0, blend_mode="pass-through", collapsed=False),
        dict(id=1, parent=0, name="Inner", visible=True, locked=True,
             opacity=1.0, blend_mode="pass-through", collapsed=True),
    ]
    assert "group" not in manifest["layers"][0]
    assert [entry["group"] for entry in manifest["layers"][1:]] == [1, 0]
    assert "active_group" not in manifest
    assert loaded.palette == doc.palette and loaded.palette.transparent_index == 5
    assert loaded.save_bit_depth == 4
    assert_layers_match(loaded, doc)


def test_a_groupless_document_still_writes_version_1(tmp_path):
    loaded = round_trip(rgba_doc(layers=2), tmp_path)
    with zipfile.ZipFile(tmp_path / "document.daub") as zf:
        text = zf.read("manifest.json").decode()
    assert '"format_version": 1,' in text
    manifest = json.loads(text)
    assert "groups" not in manifest
    assert all("group" not in entry for entry in manifest["layers"])
    assert loaded.layer_groups == ()


def test_a_version_1_reader_refuses_a_grouped_save(tmp_path, monkeypatch):
    doc = rgba_doc()
    group = LayerGroup(next_uid(), "Hidden", visible=False)
    doc.layer_groups = (group,)
    doc.layers[0].set_group(group.uid)
    path = tmp_path / "grouped.daub"
    daub_doc.save(doc, path)

    monkeypatch.setattr(daub_doc, "FORMAT_VERSION", 1)
    with pytest.raises(DaubError, match=r"format version 2.*reads up to version 1"):
        daub_doc.load(path)


def test_layer_order_is_bottom_first_and_is_not_a_directory_listing(tmp_path):
    """The manifest is the authority on order. Asserted against the pixels
    rather than the names, so a reader sorting member names would still have to
    put the right buffer in the right slot."""
    doc = rgba_doc(layers=3)
    for i, layer in enumerate(doc.layers):
        layer.pixels[:, :, 1] = i * 40

    loaded = round_trip(doc, tmp_path)

    for i, layer in enumerate(loaded.layers):
        assert layer.pixels[0, 0, 1] == i * 40


def test_an_indexed_document_keeps_its_palette_identity(tmp_path):
    """`trns_length` is preserved, never derived. Deriving it by trimming
    trailing opaque entries rewrites many real files' tRNS from a
    full-length payload down to a one-byte one."""
    doc = indexed_doc()
    loaded = round_trip(doc, tmp_path)

    assert loaded.palette == doc.palette
    assert loaded.palette.trns_length == doc.palette.trns_length
    assert loaded.palette.transparent_index == 5
    np.testing.assert_array_equal(loaded.palette.entries, doc.palette.entries)


def test_a_four_bit_indexed_document_stays_four_bit(tmp_path):
    doc = indexed_doc(bit_depth=4)
    loaded = round_trip(doc, tmp_path)

    assert loaded.save_bit_depth == 4
    assert loaded.kind is PixelKind.INDEX8
    np.testing.assert_array_equal(loaded.layers[0].pixels, doc.layers[0].pixels)


def test_a_transparent_index_that_is_not_zero_comes_back_where_it_was(tmp_path):
    """The fixture bug this palette exists to catch: a blank indexed layer
    filled with zero instead of the transparent index composites and validates
    perfectly well, and is wrong only on screen."""
    doc = indexed_doc(layers=2)
    doc.layers[1].pixels[:, :] = 5  # the transparent index

    loaded = round_trip(doc, tmp_path)

    assert (loaded.layers[1].pixels == 5).all()
    assert loaded.palette.entries[5][3] == 0


def test_grab_offsets_survive(tmp_path):
    doc = indexed_doc()
    doc.offsets = Point(-13, 40)
    assert round_trip(doc, tmp_path).offsets == Point(-13, 40)


def test_source_provenance_survives_including_ancillary_order(tmp_path):
    """**The headline requirement.** Two chunks of the same type, and a
    recorded order that interleaves them with the palette markers: both are
    what a naive "layers plus palette plus geometry" format silently discards.
    """
    doc = indexed_doc()
    doc.source = SourceInfo(
        color_type=3,
        bit_depth=8,
        chunk_order=("grAb", "PLTE", "tRNS", "tEXt", "tEXt", "pHYs"),
        ancillary=(
            ("grAb", b"\x00\x00\x00\x20\x00\x00\x00\x40"),
            ("tEXt", b"Author\x00first"),
            ("tEXt", b"Comment\x00second"),
            ("pHYs", b"\x00\x00\x0b\x13\x00\x00\x0b\x13\x01"),
        ),
        normalized=False,
        path="/somewhere/original.png",
    )

    loaded = round_trip(doc, tmp_path)

    assert loaded.source is not None
    assert loaded.source.color_type == 3
    assert loaded.source.bit_depth == 8
    assert loaded.source.chunk_order == doc.source.chunk_order
    assert loaded.source.ancillary == doc.source.ancillary
    assert loaded.source.normalized is False


_SOURCE_PALETTE = (
    (0, 4, 8, 255), (16, 32, 64, 255), (3, 7, 9, 0), (5, 6, 2, 255),
)
_SOURCE_HIST = (1, 300, 12, 4096)
_SOURCE_TEXT = b"Comment\x00Palette metadata"
_FIRST_ORDER = (3, 2, 0, 1)


@pytest.fixture
def png_with_palette_chunks(tmp_path):
    path = tmp_path / "original.png"
    path.write_bytes(png_fixtures.build_png(
        4, 1, 4, 3, np.arange(4, dtype=np.uint8).reshape(1, 4),
        palette=bytes(c for row in _SOURCE_PALETTE for c in row[:3]),
        trns=b"\xff\xff\x00\xff",
        extra_chunks=(
            ("after_plte", "bKGD", b"\x01"),
            ("after_plte", "tEXt", _SOURCE_TEXT),
            ("after_plte", "hIST", struct.pack(">4H", *_SOURCE_HIST)),
        ),
    ))
    return formats.load_any(path)


def _export_chunks(doc, tmp_path):
    path = tmp_path / "export.png"
    formats.save_any(doc, path)
    data = path.read_bytes()
    chunks = png_chunks.read_chunks(data)
    types = [chunk.type for chunk in chunks]
    return data, types[:types.index("IDAT")], {chunk.type: chunk.data for chunk in chunks}


def _assert_exported_palette_chunks(doc, tmp_path, order=(0, 1, 2, 3)):
    data, pre_idat, chunks = _export_chunks(doc, tmp_path)
    assert (chunks.get("bKGD"), chunks.get("hIST")) == (
        bytes([order.index(1)]), struct.pack(">4H", *(_SOURCE_HIST[i] for i in order)),
    )
    assert chunks["tEXt"] == _SOURCE_TEXT
    assert pre_idat == ["IHDR", "PLTE", "tRNS", "bKGD", "tEXt", "hIST"]
    img = png_codec.decode(data)
    assert (img.color_type, img.bit_depth) == (3, 4)
    assert img.palette == bytes(c for i in order for c in _SOURCE_PALETTE[i][:3])
    assert img.trns == bytes(_SOURCE_PALETTE[i][3] for i in order)
    np.testing.assert_array_equal(img.pixels, [[order.index(i) for i in range(4)]])


def _assert_export_drops_palette_chunks(doc, tmp_path):
    _, pre_idat, chunks = _export_chunks(doc, tmp_path)
    assert not {"bKGD", "hIST"}.intersection(chunks)
    assert chunks["tEXt"] == _SOURCE_TEXT
    assert pre_idat == ["IHDR", "PLTE", "tRNS", "tEXt"]


@pytest.mark.parametrize("as_rgba", [False, True], ids=["indexed", "indexed-writeback"])
def test_native_round_trip_keeps_indexed_png_palette_chunks(
    as_rgba, png_with_palette_chunks, tmp_path
):
    doc = png_with_palette_chunks
    if as_rgba:
        commands.convert_to_rgba(doc, restore_on_save=True)
    _assert_exported_palette_chunks(doc, tmp_path)
    path = tmp_path / "source.daub"
    formats.save_any(doc, path)
    loaded = formats.load_any(path)

    _assert_exported_palette_chunks(loaded, tmp_path)
    assert loaded.kind is doc.kind
    assert loaded.source.loaded_palette == doc.source.loaded_palette
    assert loaded.palette_order_since_load is None
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read(daub_doc.MANIFEST_MEMBER))
    assert manifest["format_version"] == 1
    assert manifest["source"]["loaded_palette"] == {
        "entries": [list(row) for row in _SOURCE_PALETTE], "trns_length": 4,
    }
    assert "palette_order_since_load" not in manifest["source"]
    saved = path.read_bytes()
    formats.save_any(doc, path)
    assert path.read_bytes() == saved


def test_native_round_trip_preserves_and_composes_the_png_palette_order(
    png_with_palette_chunks, tmp_path
):
    doc = png_with_palette_chunks
    commands.reorder_palette(doc, _FIRST_ORDER)
    loaded = round_trip(doc, tmp_path)

    _assert_exported_palette_chunks(loaded, tmp_path, _FIRST_ORDER)
    assert loaded.palette_order_since_load == _FIRST_ORDER
    with zipfile.ZipFile(tmp_path / "document.daub") as archive:
        manifest = json.loads(archive.read(daub_doc.MANIFEST_MEMBER))
    assert manifest["source"]["palette_order_since_load"] == list(_FIRST_ORDER)
    assert manifest["source"]["loaded_palette"]["entries"] == [
        list(row) for row in _SOURCE_PALETTE
    ]
    assert manifest["palette"] != manifest["source"]["loaded_palette"]

    commands.reorder_palette(loaded, (3, 0, 1, 2))
    _assert_exported_palette_chunks(loaded, tmp_path, (1, 3, 2, 0))
    loaded.history.undo(loaded)
    _assert_exported_palette_chunks(loaded, tmp_path, _FIRST_ORDER)


def test_native_round_trip_keeps_a_stale_png_palette_order_as_a_hint(
    png_with_palette_chunks, tmp_path
):
    doc = png_with_palette_chunks
    commands.reorder_palette(doc, _FIRST_ORDER)
    commands.set_palette(doc, doc.palette.with_entry(0, (9, 9, 9, 255)))
    loaded = round_trip(doc, tmp_path)

    assert loaded.palette_order_since_load == _FIRST_ORDER
    _assert_export_drops_palette_chunks(loaded, tmp_path)


def test_native_round_trip_keeps_png_palette_chunks_through_a_recolour(
    png_with_palette_chunks, tmp_path
):
    doc = png_with_palette_chunks
    commands.set_palette(doc, doc.palette.with_entry(0, (9, 9, 9, 255)))
    loaded = round_trip(doc, tmp_path)

    assert loaded.indices_renumbered_since_load is False
    _, _, chunks = _export_chunks(loaded, tmp_path)
    assert chunks["bKGD"] == b"\x01"
    assert chunks["hIST"] == struct.pack(">4H", *_SOURCE_HIST)


def test_native_round_trip_remembers_that_the_indices_were_renumbered(
    png_with_palette_chunks, tmp_path
):
    """Without the flag in the manifest, a remapped document reopened and then
    recoloured would write the file's bKGD and hIST against moved indices."""
    doc = png_with_palette_chunks
    reversed_palette = Palette(doc.palette.entries[::-1].copy(), trns_length=4)
    commands.convert_to_rgba(doc)
    commands.convert_to_indexed(doc, reversed_palette)
    loaded = round_trip(doc, tmp_path)

    assert loaded.indices_renumbered_since_load is True
    commands.set_palette(loaded, loaded.palette.with_entry(0, (9, 9, 9, 255)))
    _assert_export_drops_palette_chunks(loaded, tmp_path)


def test_the_renumbered_flag_survives_with_a_source_but_no_loaded_palette(tmp_path):
    """A truecolour file's provenance has no loaded palette for the flag to sit
    beside, so it goes top level, and the reader must not reset it to False."""
    palette = make_palette()
    doc = rgba_doc()
    doc.layers[0].pixels[:] = palette.entries[3]
    doc.source = SourceInfo(color_type=6, bit_depth=8)
    commands.convert_to_indexed(doc, palette)
    assert doc.indices_renumbered_since_load is True

    loaded = round_trip(doc, tmp_path)
    assert loaded.source is not None
    assert loaded.source.loaded_palette is None
    assert loaded.indices_renumbered_since_load is True


def test_an_in_source_flag_holds_beside_a_loaded_palette_that_fails_to_read(
    png_with_palette_chunks, tmp_path
):
    """A wrong False is the dangerous direction, so a stored True is kept even
    when the palette it was written beside is unreadable."""
    doc = png_with_palette_chunks
    doc.indices_renumbered_since_load = True
    manifest, members = document_to_daub(doc)
    manifest["source"]["loaded_palette"] = "not a palette"
    path = tmp_path / "corrupt.daub"
    path.write_bytes(build_daub(manifest, members))

    assert daub_doc.load(path).indices_renumbered_since_load is True


@pytest.mark.parametrize(
    ("edit", "renumbered"),
    [("untouched", False), ("recoloured", True), ("writeback", False)],
)
def test_an_archive_from_before_the_renumbered_flag_assumes_it_when_the_palette_moved(
    edit, renumbered, png_with_palette_chunks, tmp_path
):
    """No history to read, so a palette that no longer matches the loaded one
    reads as renumbered (the drop such a file was written under), and one
    that still matches, the save-back palette included, as not."""
    doc = png_with_palette_chunks
    if edit == "recoloured":
        commands.set_palette(doc, doc.palette.with_entry(0, (9, 9, 9, 255)))
    elif edit == "writeback":
        commands.convert_to_rgba(doc, restore_on_save=True)
    manifest, members = document_to_daub(doc)
    del manifest["source"]["indices_renumbered_since_load"]
    path = tmp_path / "legacy.daub"
    path.write_bytes(build_daub(manifest, members))

    assert daub_doc.load(path).indices_renumbered_since_load is renumbered


def test_reordering_a_grown_palette_after_native_round_trip_is_undoable(
    png_with_palette_chunks, tmp_path
):
    doc = png_with_palette_chunks
    commands.reorder_palette(doc, _FIRST_ORDER)
    loaded = round_trip(doc, tmp_path)
    original = loaded.palette
    grown = Palette(np.vstack((original.entries, [[1, 2, 3, 255]])), trns_length=4)
    commands.set_palette(loaded, grown)
    commands.reorder_palette(loaded, (4, 0, 1, 2, 3))

    assert loaded.palette_order_since_load is None
    np.testing.assert_array_equal(loaded.layers[0].pixels, [[3, 4, 2, 1]])
    _assert_export_drops_palette_chunks(loaded, tmp_path)
    loaded.history.undo(loaded)
    loaded.history.undo(loaded)
    assert loaded.palette == original
    assert loaded.palette_order_since_load == _FIRST_ORDER
    _assert_exported_palette_chunks(loaded, tmp_path, _FIRST_ORDER)
    loaded.history.redo(loaded)
    loaded.history.redo(loaded)
    assert loaded.palette_order_since_load is None
    _assert_export_drops_palette_chunks(loaded, tmp_path)


def test_a_document_with_no_provenance_keeps_none_rather_than_gaining_some(
    tmp_path,
):
    """`source=None` and a default `SourceInfo` are not the same document.
    `choose_color_type` has a distinct no-provenance branch (it picks the
    narrowest type the content needs, where a recorded colour type 6 pins RGBA
    unconditionally), so synthesising provenance here would make a document
    that has never been saved export as RGBA where it should be RGB.
    """
    doc = rgba_doc()
    doc.layers[0].pixels[:, :, 3] = 255  # fully opaque, so RGB is the right export
    assert doc.source is None

    loaded = round_trip(doc, tmp_path)

    assert loaded.source is None
    assert png_doc.document_to_png(loaded).color_type == 2


def test_the_source_path_names_this_file_not_the_one_it_came_from(tmp_path):
    """A document reopened after a move must not claim a path that no longer
    holds it: the save path writes `source.path` back to where it saved."""
    doc = indexed_doc()
    doc.source = SourceInfo(color_type=3, bit_depth=8, path="/gone/original.png")
    path = tmp_path / "moved.daub"
    daub_doc.save(doc, path)

    assert daub_doc.load(path).source.path == str(path)


def test_a_rectangular_selection_survives_without_allocating_a_mask(tmp_path):
    doc = rgba_doc()
    doc.selection = Selection.from_rect(Rect(1, 1, 3, 2))

    loaded = round_trip(doc, tmp_path)

    assert loaded.selection == doc.selection
    assert loaded.selection.packed is None, "a rectangle must not come back a raster"
    assert loaded.selection.nbytes == 0


def test_a_masked_selection_survives_bit_exactly(tmp_path):
    """`np.packbits` pads to a byte boundary and forgets the shape, so the
    reader has to slice before it reshapes, otherwise the mask comes back
    wider than its bounds and the constructor rejects it."""
    doc = rgba_doc()
    mask = np.zeros((3, 5), dtype=bool)
    mask[0, 0] = mask[1, 2] = mask[2, 4] = True
    doc.selection = Selection.from_mask(Rect(1, 1, 5, 3), mask)

    loaded = round_trip(doc, tmp_path)

    assert loaded.selection == doc.selection
    assert loaded.selection.packed is not None
    np.testing.assert_array_equal(
        unpack_mask(loaded.selection.packed, loaded.selection.bounds.w),
        unpack_mask(doc.selection.packed, doc.selection.bounds.w),
    )


def test_an_all_true_mask_normalises_back_to_a_rectangle(tmp_path):
    """The reader rebuilds through `from_mask`, which is what normalises a
    full mask back to a bare rectangle. A reader using the bare constructor would
    produce a selection the model would never have built: equal to the free
    rectangular version of itself while still charging the history budget for a
    raster."""
    doc = rgba_doc()
    bounds = Rect(0, 0, 4, 3)
    doc.selection = Selection(
        bounds=bounds, packed=pack_mask(np.ones((3, 4), dtype=bool))
    )

    loaded = round_trip(doc, tmp_path)

    assert loaded.selection == doc.selection
    assert loaded.selection.packed is None
    assert loaded.selection.nbytes == 0


#: Feathered coverages over `rgba_doc`, one per form `from_coverage` keeps: a
#: soft shape with a real 50% mask, a soft rectangle (`packed` None, every
#: value at or above 128) and one with nothing at 50% (`packed` all False).
FEATHERS = {
    "mask": (
        Rect(1, 0, 5, 4),
        [
            [255, 255, 200, 90, 20],
            [255, 255, 170, 60, 10],
            [255, 255, 128, 40, 5],
            [30, 200, 127, 1, 0],
        ],
    ),
    "rectangle": (Rect(2, 1, 3, 2), [[200, 255, 255], [255, 255, 128]]),
    "below_half": (Rect(0, 3, 2, 2), [[10, 100], [60, 127]]),
}


def feathered_rgba_doc(form: str) -> Document:
    bounds, values = FEATHERS[form]
    doc = rgba_doc()
    doc.selection = Selection.from_coverage(bounds, np.array(values, dtype=np.uint8))
    assert doc.selection.bounds == bounds and doc.selection.coverage is not None
    return doc


def _without_coverage(path: Path, out: Path) -> None:
    """`path` rewritten as a writer from before the coverage member would
    have written it: the key and the member gone, everything else kept."""
    with zipfile.ZipFile(path) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        payloads = {name: zf.read(name) for name in zf.namelist()}
    assert manifest["selection"].pop("coverage") is not None
    del payloads["selection/coverage.bin"]
    payloads["manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(out, "w") as zf:
        for name, payload in payloads.items():
            zf.writestr(name, payload)


@pytest.mark.parametrize("form", sorted(FEATHERS))
def test_a_feathered_selection_survives_exactly(tmp_path, form):
    """Omitting the coverage member on write turns this red."""
    doc = feathered_rgba_doc(form)

    loaded = round_trip(doc, tmp_path)

    assert loaded.selection == doc.selection
    assert loaded.selection.bounds == doc.selection.bounds
    np.testing.assert_array_equal(loaded.selection.coverage, doc.selection.coverage)
    if doc.selection.packed is None:
        assert loaded.selection.packed is None
    else:
        np.testing.assert_array_equal(loaded.selection.packed, doc.selection.packed)


@pytest.mark.parametrize("form", ["mask", "rectangle"])
def test_a_file_without_the_coverage_member_opens_with_the_half_shape(
    tmp_path, form
):
    """Additive and `.get`-defaulted: a file with only the mask (what a writer
    before the coverage member produced, and what an older reader still sees
    of a new file) opens as the plain 50% shape rather than raising."""
    doc = feathered_rgba_doc(form)
    path = tmp_path / "new.daub"
    daub_doc.save(doc, path)
    old = tmp_path / "old.daub"
    _without_coverage(path, old)

    loaded = daub_doc.load(old)

    selection = doc.selection
    expected = Selection.from_mask(
        selection.bounds, selection.coverage >= 128
    )
    assert loaded.selection == expected
    assert loaded.selection.coverage is None


def test_a_coverage_member_of_the_wrong_length_is_refused(tmp_path):
    path = tmp_path / "doc.daub"
    daub_doc.save(feathered_rgba_doc("mask"), path)
    with zipfile.ZipFile(path) as zf:
        payloads = {name: zf.read(name) for name in zf.namelist()}
    payloads["selection/coverage.bin"] = payloads["selection/coverage.bin"][:-1]
    broken = tmp_path / "broken.daub"
    with zipfile.ZipFile(broken, "w") as zf:
        for name, payload in payloads.items():
            zf.writestr(name, payload)

    with pytest.raises(DaubError, match="selection coverage"):
        daub_doc.load(broken)


def test_no_selection_stays_no_selection(tmp_path):
    """`None` and "a selection covering everything" are deliberately different
    states: Deselect's enabled state is exactly that difference."""
    assert round_trip(rgba_doc(), tmp_path).selection is None


def test_the_former_palette_pair_survives_so_converting_back_stays_exact(
    tmp_path,
):
    """Without both halves a 4-bit sprite converted to truecolour and converted
    back comes home 8-bit: `validate()` pins a truecolour document's depth to 8,
    so the depth has to travel with the palette."""
    doc = rgba_doc()
    doc.former_palette = make_palette()
    doc.former_save_bit_depth = 4
    doc.former_renumbering_warning = "3 pixel(s) used a colour ... (0 <- [2])"

    loaded = round_trip(doc, tmp_path)

    assert loaded.former_palette == doc.former_palette
    assert loaded.former_save_bit_depth == 4
    # `compare=False` on the memo, so a document-level equality assertion
    # cannot cover it: name it or a dropped memo passes every other test here.
    assert loaded.former_renumbering_warning == doc.former_renumbering_warning


# ----------------------------------------------------------------------
# What deliberately does not persist
# ----------------------------------------------------------------------


def test_history_does_not_persist_so_a_loaded_document_is_clean(tmp_path):
    """A fresh stack means a just-opened document is clean by construction
    rather than by something remembering to say so."""
    from daubed.core.history import commands

    doc = rgba_doc(layers=2)
    commands.set_layer_field(doc, 0, "name", "edited")
    assert not doc.history.is_clean

    loaded = round_trip(doc, tmp_path)

    assert loaded.history.is_clean
    assert not loaded.history.can_undo


def test_layer_uids_are_minted_fresh_rather_than_persisted(tmp_path):
    """Uids come from a process-local counter, so a persisted one would
    eventually collide with a live layer and the two would be
    indistinguishable to everything that looks a layer up by uid."""
    doc = rgba_doc(layers=3)
    loaded = round_trip(doc, tmp_path)

    old = {layer.uid for layer in doc.layers}
    new = {layer.uid for layer in loaded.layers}
    assert len(new) == 3, "uids must still be unique within the document"
    assert not (old & new)
    assert all(layer.revision == 0 for layer in loaded.layers)


# ----------------------------------------------------------------------
# The restore_indexed_on_save deviation
# ----------------------------------------------------------------------


def _opened_as_truecolour(doc: Document) -> Document:
    """What `load_path` does to an indexed file when the preference is on."""
    commands.convert_to_rgba(doc, restore_on_save=True)
    return doc


def test_a_truecolour_view_of_an_indexed_file_still_exports_indexed(tmp_path):
    """**The deliberate deviation, tested directly.** The flag's own docstring
    calls it session state; it is persisted anyway, because together with
    `former_palette` it means "this is a truecolour view of an indexed file,
    and an export should put it back in its palette". Neither the corpus gate
    nor an ordinary fixture round-trip reaches this, so without this test the
    decision is an assertion rather than verified behaviour.
    """
    doc = _opened_as_truecolour(indexed_doc(bit_depth=4))
    assert doc.kind is PixelKind.RGBA8
    assert doc.restore_indexed_on_save is True

    loaded = round_trip(doc, tmp_path)

    assert loaded.restore_indexed_on_save is True
    img = png_doc.document_to_png(loaded)
    assert img.color_type == 3, "exported as truecolour; the flag was lost"
    assert img.bit_depth == 4, "exported at the wrong depth; former depth was lost"


def test_dropping_the_flag_from_the_manifest_breaks_that_export(tmp_path):
    """The positive control for the test above. A cross-check that cannot fail
    is worse than none, so the field is removed here and the export is watched
    changing format."""
    doc = _opened_as_truecolour(indexed_doc(bit_depth=4))
    manifest, members = document_to_daub(doc)
    del manifest["restore_indexed_on_save"]

    without = document_from_daub(manifest, lambda name: members[name])

    assert without.restore_indexed_on_save is False
    assert png_doc.document_to_png(without).color_type != 3


def test_a_user_armed_flag_survives_a_native_round_trip(tmp_path):
    """The override the menu item writes is a per-document choice, so it has
    to outlive a native save and reopen the same way the automatic one does.
    Starts from an explicit conversion, whose flag is clear, so the only
    thing under test is the user's own later arming of it."""
    from daubed.core.history import commands

    doc = indexed_doc(bit_depth=4)
    commands.convert_to_rgba(doc, restore_on_save=False)
    doc.restore_indexed_on_save = True

    loaded = round_trip(doc, tmp_path)

    assert loaded.restore_indexed_on_save is True
    img = png_doc.document_to_png(loaded)
    assert img.color_type == 3, "exported as truecolour; the flag was lost"
    assert img.bit_depth == 4


def test_an_explicit_user_conversion_does_not_gain_the_flag(tmp_path):
    """The flag is set only when the *program* converted a file on open. A
    document the user converted through the Image menu must not come back
    silently undoing that at the next save."""
    from daubed.core.history import commands

    doc = indexed_doc()
    commands.convert_to_rgba(doc, restore_on_save=False)

    assert round_trip(doc, tmp_path).restore_indexed_on_save is False


# ----------------------------------------------------------------------
# Reading containers this writer did not produce
# ----------------------------------------------------------------------


def build_daub(manifest: dict, members: dict[str, bytes]) -> bytes:
    """A container assembled by hand, independent of `daub_doc.save`.

    Otherwise a reader bug hides behind a matching writer bug and every
    round-trip above proves only that the two agree with each other.
    """
    import io as std_io

    buffer = std_io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(daub_doc.MIMETYPE_MEMBER, daub_doc.MIMETYPE)
        zf.writestr(daub_doc.MANIFEST_MEMBER, json.dumps(manifest))
        for name, data in members.items():
            zf.writestr(name, data)
    return buffer.getvalue()


def _group_entry(local_id, parent=None):
    return dict(id=local_id, name=f"Group {local_id}", parent=parent, visible=True,
                locked=False, opacity=1, blend_mode="pass-through", collapsed=False)


@pytest.fixture
def grouped_parts():
    """A real PNG under each entry, independent of the v2 writer."""
    entries = [{"member": f"layers/{i:03d}.png"} for i in range(3)]
    for i in range(2):
        entries[i]["group"] = i
    manifest = {
        "format_version": 2, "kind": "rgba8", "size": {"w": 1, "h": 1},
        "groups": [_group_entry(0), _group_entry(1, parent=0)], "layers": entries,
    }
    png = png_fixtures.build_png(1, 1, 8, 6, np.array([[[0, 0, 0, 255]]], np.uint8))
    return manifest, {entry["member"]: png for entry in entries}


@pytest.fixture
def refuses_before_pixels(tmp_path, monkeypatch):
    decoded = []
    decode = daub_doc._decode_layer

    def track_decode(data, kind):
        decoded.append(kind)
        return decode(data, kind)

    monkeypatch.setattr(daub_doc, "_decode_layer", track_decode)

    def check(manifest, members, match):
        path = tmp_path / "bad-group.daub"
        path.write_bytes(build_daub(manifest, members))
        with pytest.raises(DaubError, match=match):
            daub_doc.load(path)
        assert not decoded, "a broken v2 manifest should fail before PNG decode"

    return check


def test_a_split_run_in_a_grouped_manifest_is_refused(grouped_parts, refuses_before_pixels):
    manifest, members = grouped_parts
    # An ungrouped layer separates Group 0's direct layer from the one in its child.
    layers = manifest["layers"]
    layers[1], layers[2] = layers[2], layers[1]
    refuses_before_pixels(manifest, members, "Group 0.*not contiguous")


def test_a_grouped_manifest_over_the_depth_limit_is_refused(
    grouped_parts, refuses_before_pixels,
):
    manifest, members = grouped_parts
    manifest["groups"] = [_group_entry(0)] + [_group_entry(i, i - 1) for i in range(1, 9)]
    manifest["layers"][1]["group"] = 8
    refuses_before_pixels(manifest, members, "exceeds depth 8")


@pytest.mark.parametrize("groups", [None, [], {}, [None]], ids=["null", "empty", "object", "entry"])
def test_a_v2_manifest_needs_a_nonempty_list_of_group_records(
    groups, grouped_parts, refuses_before_pixels,
):
    manifest, members = grouped_parts
    manifest["groups"] = groups
    refuses_before_pixels(manifest, members, "groups list|group entry")


@pytest.mark.parametrize(("field", "value", "match"), [
    pytest.param("id", 0, "duplicate manifest group id", id="duplicate-id"),
    pytest.param("id", True, "group id must be an integer", id="boolean-id"),
    pytest.param("id", 1.0, "group id must be an integer", id="float-id"),
    pytest.param("id", -1, "group id must be an integer", id="negative-id"),
    pytest.param("id", 2, "group id must be an integer", id="out-of-range-id"),
    pytest.param("parent", 1, "parent cycle", id="self-cycle"),
    pytest.param("parent", 2, "unknown group id", id="missing-parent"),
    pytest.param("parent", False, "parent must be an integer", id="boolean-parent"),
    pytest.param("parent", 0.0, "parent must be an integer", id="float-parent"),
    pytest.param("name", 2, "name must be a string", id="numeric-name"),
    pytest.param("visible", "false", "visible must be a boolean", id="string-visible"),
    pytest.param("locked", 0, "locked must be a boolean", id="numeric-lock"),
    pytest.param("collapsed", 1, "collapsed must be a boolean", id="numeric-collapse"),
    pytest.param("opacity", "0.5", "opacity must be a number", id="string-opacity"),
    pytest.param("opacity", True, "opacity must be a number", id="boolean-opacity"),
    pytest.param("opacity", 1.1, "opacity must be a number", id="out-of-range-opacity"),
    pytest.param("opacity", float("nan"), "opacity must be a number", id="nan-opacity"),
    pytest.param("opacity", float("inf"), "opacity must be a number", id="infinite-opacity"),
    pytest.param("blend_mode", "wrong", "invalid blend mode", id="unknown-blend-mode"),
    pytest.param("blend_mode", None, "invalid blend mode", id="null-blend-mode"),
])
def test_a_bad_group_field_is_refused(field, value, match, grouped_parts, refuses_before_pixels):
    manifest, members = grouped_parts
    manifest["groups"][1][field] = value
    refuses_before_pixels(manifest, members, match)


def test_a_cycle_between_groups_is_refused(grouped_parts, refuses_before_pixels):
    manifest, members = grouped_parts
    manifest["groups"][0]["parent"] = 1
    refuses_before_pixels(manifest, members, "parent cycle")


def test_a_group_without_a_descendant_layer_is_refused(grouped_parts, refuses_before_pixels):
    manifest, members = grouped_parts
    del manifest["layers"][1]["group"]
    refuses_before_pixels(manifest, members, "Group 1.*empty")


@pytest.mark.parametrize(("field", "value", "match"), [
    pytest.param("group", 2, "unknown group id", id="missing-group"),
    pytest.param("group", True, "group must be an integer", id="boolean-group"),
    pytest.param("group", 1.0, "group must be an integer", id="float-group"),
    pytest.param("group", None, "group must be an integer", id="null-group"),
    pytest.param("name", [], "name must be a string", id="nonstring-name"),
    pytest.param("visible", "false", "visible must be a boolean", id="string-visible"),
    pytest.param("locked", 0, "locked must be a boolean", id="numeric-lock"),
    pytest.param("opacity", float("nan"), "opacity must be a number", id="nan-opacity"),
    pytest.param("blend_mode", "pass-through", "invalid blend mode", id="group-only-blend"),
])
def test_a_bad_layer_field_in_v2_is_refused(
    field, value, match, grouped_parts, refuses_before_pixels,
):
    manifest, members = grouped_parts
    # Corrupt a later layer so a per-layer decode-and-check loop cannot pass.
    manifest["layers"][1][field] = value
    refuses_before_pixels(manifest, members, match)


@pytest.mark.parametrize(("target", "field", "value", "match"), [
    ("groups", "opacity", 0.5, "indexed layer group.*Pass Through at opacity 1"),
    ("groups", "blend_mode", "normal", "indexed layer group.*Pass Through at opacity 1"),
    ("layers", "opacity", 0.5, "indexed layer.*Normal at opacity 1"),
    ("layers", "blend_mode", "multiply", "indexed layer.*Normal at opacity 1"),
], ids=["group-opacity", "group-blend", "layer-opacity", "layer-blend"])
def test_invalid_indexed_blending_in_v2_is_refused(
    target, field, value, match, grouped_parts, refuses_before_pixels,
):
    manifest, members = grouped_parts
    manifest["kind"] = "index8"
    manifest["palette"] = {"entries": [[0, 0, 0, 255], [0, 0, 0, 0]], "trns_length": 2}
    png = png_fixtures.build_png(1, 1, 8, 3, np.array([[0]], np.uint8), palette=b"\0" * 6)
    members = dict.fromkeys(members, png)
    manifest[target][1][field] = value
    refuses_before_pixels(manifest, members, match)


@pytest.mark.parametrize("original_is_null", [False, True], ids=["missing", "null"])
def test_old_native_archive_does_not_guess_the_original_png_palette(
    original_is_null, png_with_palette_chunks, tmp_path
):
    doc = png_with_palette_chunks
    commands.set_palette(doc, doc.palette.with_entry(1, (9, 9, 9, 255)))
    if original_is_null:
        commands.convert_to_rgba(doc, restore_on_save=True)
    manifest, members = document_to_daub(doc)
    manifest["source"].pop("loaded_palette", None)
    if original_is_null:
        manifest["source"]["loaded_palette"] = None
    path = tmp_path / "legacy.daub"
    path.write_bytes(build_daub(manifest, members))
    loaded = daub_doc.load(path)

    _assert_export_drops_palette_chunks(loaded, tmp_path)
    assert loaded.source.loaded_palette is None
    assert loaded.palette_order_since_load is None
    assert loaded.source.ancillary == doc.source.ancillary
    assert loaded.palette == doc.palette
    assert loaded.former_palette == doc.former_palette
    _assert_export_drops_palette_chunks(round_trip(loaded, tmp_path), tmp_path)


@pytest.mark.parametrize("bad_order", [
    [3, 2, 0, 0], [4, 2, 0, 1], [3, 2, 0], [3, 2, 0, True], [3, 2, 0, 1.0],
])
def test_native_archive_ignores_a_malformed_png_palette_order(
    bad_order, png_with_palette_chunks, tmp_path
):
    doc = png_with_palette_chunks
    original = doc.palette
    commands.reorder_palette(doc, _FIRST_ORDER)
    manifest, members = document_to_daub(doc)
    manifest["source"]["loaded_palette"] = {
        "entries": [list(row) for row in _SOURCE_PALETTE], "trns_length": 4,
    }
    manifest["source"]["palette_order_since_load"] = bad_order
    path = tmp_path / "malformed.daub"
    path.write_bytes(build_daub(manifest, members))
    loaded = daub_doc.load(path)

    assert loaded.palette_order_since_load is None
    assert loaded.source.loaded_palette == original
    _assert_export_drops_palette_chunks(loaded, tmp_path)


@pytest.mark.parametrize(("field", "value"), [
    ("entries", []),
    ("entries", [[0, 0, 0, 255]] * 257),
    ("entries", [[0, 4, 8]]),
    ("entries", [[256, 4, 8, 255], *[list(row) for row in _SOURCE_PALETTE[1:]]]),
    ("entries", [[0, 4, 8, True]]),
    ("entries", [[0.0, 4, 8, 255]]),
    ("trns_length", True),
    ("trns_length", 4.0),
    ("trns_length", -1),
    ("trns_length", 5),
])
def test_native_archive_ignores_a_malformed_original_png_palette(
    field, value, png_with_palette_chunks, tmp_path
):
    doc = png_with_palette_chunks
    manifest, members = document_to_daub(doc)
    entry = {"entries": [list(row) for row in _SOURCE_PALETTE], "trns_length": 4}
    entry[field] = value
    manifest["source"]["loaded_palette"] = entry
    manifest["source"]["palette_order_since_load"] = [0, 1, 2, 3]
    path = tmp_path / "malformed.daub"
    path.write_bytes(build_daub(manifest, members))
    loaded = daub_doc.load(path)

    assert loaded.source.loaded_palette is None
    assert loaded.palette_order_since_load is None
    assert loaded.palette == doc.palette
    _assert_export_drops_palette_chunks(loaded, tmp_path)


@pytest.fixture
def parts():
    """A real document's manifest and members, to be corrupted case by case."""
    return document_to_daub(rgba_doc(layers=2))


def test_a_newer_format_version_refuses_with_a_clear_message(parts, tmp_path):
    """**Refused outright, never read partially.** A partial read looks like a
    successful open of a document that has quietly lost whatever the newer
    version added, and saving it back writes that loss to disk."""
    manifest, members = parts
    manifest["format_version"] = daub_doc.FORMAT_VERSION + 1
    path = tmp_path / "future.daub"
    path.write_bytes(build_daub(manifest, members))

    with pytest.raises(DaubError, match="newer version"):
        daub_doc.load(path)


def test_an_unknown_manifest_key_is_ignored_so_new_fields_stay_additive(
    parts, tmp_path
):
    """What keeps the anticipated per-layer frame metadata from forcing a
    version bump: added keys are ignored, at both levels."""
    manifest, members = parts
    manifest["loop_count"] = 3
    manifest["layers"][0]["frame_duration_ms"] = 100
    path = tmp_path / "additive.daub"
    path.write_bytes(build_daub(manifest, members))

    loaded = daub_doc.load(path)

    assert len(loaded.layers) == 2


def test_a_missing_layer_member_fails_cleanly_rather_than_deep_inside_a_codec(
    parts, tmp_path
):
    manifest, members = parts
    absent = manifest["layers"][1]["member"]
    del members[absent]
    path = tmp_path / "truncated.daub"
    path.write_bytes(build_daub(manifest, members))

    with pytest.raises(DaubError, match="not in the file"):
        daub_doc.load(path)


def test_a_missing_ancillary_member_fails_cleanly(tmp_path):
    doc = rgba_doc()
    doc.source = SourceInfo(
        color_type=6, bit_depth=8, chunk_order=("pHYs",), ancillary=(("pHYs", b"x"),)
    )
    manifest, members = document_to_daub(doc)
    members.pop("source/ancillary/000.bin")
    path = tmp_path / "no-chunk.daub"
    path.write_bytes(build_daub(manifest, members))

    with pytest.raises(DaubError, match="not in the file"):
        daub_doc.load(path)


def test_a_zip_that_is_not_a_daub_file_is_refused_by_its_mimetype(tmp_path):
    path = tmp_path / "something-else.daub"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("hello.txt", "not a document")

    with pytest.raises(DaubError, match="no mimetype member"):
        daub_doc.load(path)


def test_a_file_that_is_not_a_zip_at_all_is_refused(tmp_path):
    path = tmp_path / "actually-a-png.daub"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 40)

    with pytest.raises(DaubError):
        daub_doc.load(path)


@pytest.mark.parametrize(
    "manifest",
    (
        b"[" * 20_000 + b"]" * 20_000,
        b'{"a": ' + b"9" * 5000 + b"}",
        b"\xff\xfe\x00",
    ),
    ids=("deep-nesting", "over-long-integer", "not-utf8"),
)
def test_a_manifest_json_cannot_parse_is_refused_as_invalid_json(tmp_path, manifest):
    """None of these raises JSONDecodeError: RecursionError, then plain ValueErrors."""
    path = tmp_path / "unparseable.daub"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(daub_doc.MIMETYPE_MEMBER, daub_doc.MIMETYPE)
        zf.writestr(daub_doc.MANIFEST_MEMBER, manifest)

    with pytest.raises(DaubError, match="not valid JSON"):
        daub_doc.load(path)


def test_the_mimetype_is_the_first_member_and_is_stored_uncompressed(tmp_path):
    """It puts a fixed magic string at a fixed offset, so the format is
    identifiable without unzipping. Only true if it is both first and stored."""
    path = tmp_path / "magic.daub"
    daub_doc.save(rgba_doc(), path)

    with zipfile.ZipFile(path) as zf:
        first = zf.infolist()[0]
    assert first.filename == daub_doc.MIMETYPE_MEMBER
    assert first.compress_type == zipfile.ZIP_STORED
    # Stored and first, so the string sits in the archive's opening bytes
    # rather than behind a decompressor: one local header, one member name,
    # then the payload.
    assert daub_doc.MIMETYPE.encode() in path.read_bytes()[:96]


def test_an_indexed_layer_member_opens_as_an_ordinary_png(tmp_path):
    """Written with PLTE and tRNS purely so an unzipped layer opens in any
    viewer. The encoder emits chunks by walking the recorded order, so an
    indexed member built with an empty one would have no PLTE at all: a file
    nothing can open, `palette=` being set notwithstanding."""
    from daubed.io import png_codec

    path = tmp_path / "inspectable.daub"
    daub_doc.save(indexed_doc(bit_depth=4), path)

    with zipfile.ZipFile(path) as zf:
        member = zf.read("layers/000.png")
    img = png_codec.decode(member)

    assert img.color_type == 3
    assert img.bit_depth == 4
    assert img.palette is not None


def test_an_rgba_layer_member_is_never_narrowed_to_rgb(tmp_path):
    """A layer's alpha is what makes it a layer rather than a picture, so an
    opaque-looking one must not come back type 2: that would silently make a
    transparent layer opaque the moment anything painted into it."""
    from daubed.io import png_codec

    doc = rgba_doc()
    doc.layers[0].pixels[:, :, 3] = 255
    path = tmp_path / "opaque.daub"
    daub_doc.save(doc, path)

    with zipfile.ZipFile(path) as zf:
        assert png_codec.decode(zf.read("layers/000.png")).color_type == 6


# ----------------------------------------------------------------------
# Saving, and the ways saving goes wrong
# ----------------------------------------------------------------------


def test_a_failed_replace_leaves_the_original_daub_intact(tmp_path, monkeypatch):
    """The same property `png_doc` defends, defended again here rather than
    assumed to transfer: a save that fails must leave the file that was already
    there byte-for-byte untouched."""
    path = tmp_path / "sprite.daub"
    daub_doc.save(rgba_doc(layers=2), path)
    before = path.read_bytes()

    def explode(*args, **kwargs):
        raise OSError("simulated failure at the swap")

    monkeypatch.setattr(os, "replace", explode)
    with pytest.raises(OSError, match="simulated failure"):
        daub_doc.save(rgba_doc(layers=3), path)

    assert path.read_bytes() == before
    assert len(daub_doc.load(path).layers) == 2


def test_a_failed_save_leaves_no_temporary_file_behind(tmp_path, monkeypatch):
    path = tmp_path / "sprite.daub"
    daub_doc.save(rgba_doc(), path)

    def explode(*args, **kwargs):
        raise OSError("nope")

    monkeypatch.setattr(os, "replace", explode)
    with pytest.raises(OSError):
        daub_doc.save(rgba_doc(), path)

    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


def test_a_later_layer_encode_failure_leaves_the_original_intact(tmp_path, monkeypatch):
    path = tmp_path / "sprite.daub"
    daub_doc.save(rgba_doc(), path)
    before = path.read_bytes()

    doc = rgba_doc(layers=2)
    written = []
    write_member = daub_doc.write_member
    encode_layer = daub_doc._encode_layer

    def record_write(zf, name, data):
        write_member(zf, name, data)
        written.append(name)

    def fail_later_layer(doc, layer):
        if layer is doc.layers[1]:
            assert "layers/000.png" in written
            raise OSError("second layer failed to encode")
        return encode_layer(doc, layer)

    monkeypatch.setattr(daub_doc, "write_member", record_write)
    monkeypatch.setattr(daub_doc, "_encode_layer", fail_later_layer)
    with pytest.raises(OSError, match="second layer failed"):
        daub_doc.save(doc, path)

    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_a_large_save_does_not_accumulate_filter_scratch_or_layer_pngs(tmp_path):
    from daubed.io.formats import save_any

    size = Size(1024, 1024)
    rng = np.random.default_rng(382)
    layers = [
        Layer(rng.integers(0, 256, size=(size.h, size.w, 4), dtype=np.uint8))
        for _ in range(4)
    ]
    doc = Document(size=size, kind=PixelKind.RGBA8, layers=layers)
    # Trace only the save's allocations. Noise keeps all four compressed
    # layers nearly as large as their raw pixels, unlike a solid test image.
    tracemalloc.start()
    try:
        save_any(doc, tmp_path / "large.daub")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 3 * layers[0].pixels.nbytes


def test_saving_an_unchanged_document_repeatedly_stays_byte_identical(tmp_path):
    """Member timestamps are fixed rather than current. A file that rewrites
    itself on every save for no reason is a small version of the behaviour this
    program exists to avoid, and it is what makes the repeat-save check above
    able to compare bytes at all."""
    doc = rgba_doc(layers=2)
    path = tmp_path / "stable.daub"
    daub_doc.save(doc, path)
    first = path.read_bytes()
    for _ in range(3):
        daub_doc.save(doc, path)
    assert path.read_bytes() == first


def test_the_archive_is_finalised_before_the_swap(tmp_path):
    """A zip whose central directory has not been written is an unreadable
    archive, and moving one over the user's file is the corruption the atomic
    write exists to prevent, reached from the other direction."""
    path = tmp_path / "finalised.daub"
    daub_doc.save(rgba_doc(layers=3), path)

    with zipfile.ZipFile(path) as zf:
        assert zf.testzip() is None
        assert daub_doc.MANIFEST_MEMBER in zf.namelist()


def test_saving_validates_the_document_on_both_sides(tmp_path):
    """`validate()` is meant to be called on both sides of every file
    operation: the premise of the program is never corrupting a file on save,
    and a cheap invariant check at that boundary is what that argues for."""
    doc = indexed_doc()
    doc.active_index = 7  # outside the stack

    with pytest.raises(ValueError, match="active_index"):
        daub_doc.save(doc, tmp_path / "broken.daub")


def test_an_overflowing_bit_depth_is_promoted_by_the_save_not_masked(tmp_path):
    """Matching the PNG path: the depth is promoted and the promotion is
    recorded, rather than the high bits being masked away silently."""
    doc = indexed_doc(bit_depth=4)
    doc.layers[0].pixels[0, 0] = 15
    doc.palette = make_palette(n=256)
    doc.save_bit_depth = 4

    loaded = round_trip(doc, tmp_path)

    assert loaded.save_bit_depth == 8
    assert loaded.layers[0].pixels[0, 0] == 15


@pytest.mark.parametrize("width", [7, 8, 9, 13])
def test_a_masked_selection_round_trips_at_a_straddling_width(tmp_path, width):
    """The on-disk packing is flat and a selection's in-memory packing is
    row-wise, so the two differ byte for byte whenever the width is not a
    multiple of eight. A writer that shipped the in-memory bytes straight out
    would produce files this same version misreads, with the mask coming back
    sheared by a few columns per row rather than failing to load.
    """
    size = Size(width + 2, 5)
    pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    doc = Document(
        size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L")]
    )
    mask = np.zeros((3, width), dtype=bool)
    mask[0, :] = True
    mask[:, 0] = True
    mask[2, width - 1] = True
    doc.selection = Selection(bounds=Rect(0, 0, width, 3), packed=pack_mask(mask))

    loaded = round_trip(doc, tmp_path)

    assert loaded.selection == doc.selection
    assert loaded.selection.bounds == doc.selection.bounds
    np.testing.assert_array_equal(unpack_mask(loaded.selection.packed, width), mask)


def test_the_remembered_indices_survive_so_the_way_back_stays_bit_exact(tmp_path):
    """Without this, open-indexed-as-truecolour, save here, reopen and export
    renumbers again: the understating direction, where the program forgets
    something it knew and the file changes with nothing said.

    The pixel sits on the *higher* of two colour-identical entries, which is
    the only arrangement that can tell the memory from first-match-wins.
    """
    from daubed.core.history import commands

    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[0] = (10, 20, 30, 255)
    entries[1] = (40, 50, 60, 255)
    entries[5] = (0, 0, 0, 0)  # transparent, deliberately not index 0
    entries[7] = (40, 50, 60, 255)  # a duplicate of index 1
    doc = Document(
        size=Size(3, 1),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.array([[7, 5, 0]], dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=6),
    )
    commands.convert_to_rgba(doc)

    loaded = round_trip(doc, tmp_path)
    assert loaded.former_indices is not None
    commands.convert_to_indexed(loaded)

    np.testing.assert_array_equal(loaded.layers[0].pixels, [[7, 5, 0]])


def test_a_v1_file_without_the_remembered_indices_still_loads(tmp_path):
    """Additive and `.get`-defaulted: a file written before the key existed
    has no entry for it and must load rather than raise."""
    doc = rgba_doc()
    path = tmp_path / "old.daub"
    daub_doc.save(doc, path)

    with zipfile.ZipFile(path) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        payloads = {name: zf.read(name) for name in zf.namelist()}
    for entry in manifest["layers"]:
        entry.pop("former_indices_member", None)
    payloads["manifest.json"] = json.dumps(manifest).encode()

    stripped = tmp_path / "v1.daub"
    with zipfile.ZipFile(stripped, "w") as zf:
        for name, payload in payloads.items():
            zf.writestr(name, payload)

    loaded = daub_doc.load(stripped)
    assert loaded.former_indices is None


def test_remembered_indices_of_the_wrong_length_are_refused(tmp_path):
    """A hand-edited archive fails rather than reshaping whatever is there
    into a plausible-looking picture."""
    doc = rgba_doc()
    doc.former_indices = {
        doc.layers[0].uid: np.zeros(doc.layers[0].pixels.shape[:2], dtype=np.uint8)
    }
    path = tmp_path / "doc.daub"
    daub_doc.save(doc, path)

    with zipfile.ZipFile(path) as zf:
        payloads = {name: zf.read(name) for name in zf.namelist()}
    payloads["former/000.bin"] = payloads["former/000.bin"][:-1]

    broken = tmp_path / "broken.daub"
    with zipfile.ZipFile(broken, "w") as zf:
        for name, payload in payloads.items():
            zf.writestr(name, payload)

    with pytest.raises(DaubError, match="remembered indices"):
        daub_doc.load(broken)


def test_an_exact_fraction_resolution_survives_a_round_trip(tmp_path):
    """Stored as numerator/denominator pairs rather than a float, so a value a
    float field could not represent comes back exactly."""
    doc = rgba_doc()
    doc.resolution = Resolution(
        x=Fraction(2835, 7), y=Fraction(1000, 3), unit=ResolutionUnit.CM
    )
    loaded = round_trip(doc, tmp_path)
    assert loaded.resolution == doc.resolution


def test_an_icons_other_sizes_survive_so_a_later_icon_save_still_names_them(tmp_path):
    doc = rgba_doc()
    doc.other_icon_sizes = ((16, 16), (32, 32))
    assert round_trip(doc, tmp_path).other_icon_sizes == ((16, 16), (32, 32))
    doc.other_icon_sizes = None
    assert round_trip(doc, tmp_path).other_icon_sizes is None


def test_an_unknown_unit_with_non_square_pixels_survives(tmp_path):
    doc = rgba_doc()
    doc.resolution = Resolution(
        x=Fraction(400), y=Fraction(300), unit=ResolutionUnit.UNKNOWN
    )
    assert round_trip(doc, tmp_path).resolution == doc.resolution


def test_an_old_daub_recovers_its_resolution_from_its_own_phys_chunk(tmp_path):
    """The backward-compatibility leg, and the one that can silently destroy
    data. A file written before the key existed carries pHYs verbatim in its
    persisted source; loaded as None, the next PNG export would delete the
    chunk with nothing said."""
    payload = struct.pack(">IIB", 2835, 2835, 1)
    doc = rgba_doc()
    doc.source = SourceInfo(
        color_type=6, bit_depth=8, chunk_order=("pHYs",), ancillary=(("pHYs", payload),)
    )
    path = tmp_path / "new.daub"
    daub_doc.save(doc, path)

    with zipfile.ZipFile(path) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        payloads = {name: zf.read(name) for name in zf.namelist()}
    manifest.pop("resolution", None)  # a file written before the key existed
    payloads["manifest.json"] = json.dumps(manifest).encode()

    old = tmp_path / "old.daub"
    with zipfile.ZipFile(old, "w") as zf:
        for name, blob in payloads.items():
            zf.writestr(name, blob)

    loaded = daub_doc.load(old)
    assert loaded.resolution == Resolution(
        x=Fraction(2835), y=Fraction(2835), unit=ResolutionUnit.METRE
    )


def test_an_idat_marker_in_the_chunk_order_survives_a_daub_round_trip(tmp_path):
    """Chunks that followed the image data are recorded with an "IDAT" entry
    in the order; the native format must carry it like any other entry."""
    doc = indexed_doc()
    doc.source = SourceInfo(
        color_type=3,
        bit_depth=8,
        chunk_order=("PLTE", "IDAT", "tEXt"),
        ancillary=(("tEXt", b"Comment\x00after"),),
        normalized=False,
    )
    loaded = round_trip(doc, tmp_path)
    assert loaded.source.chunk_order == ("PLTE", "IDAT", "tEXt")
    assert loaded.source.ancillary == doc.source.ancillary
