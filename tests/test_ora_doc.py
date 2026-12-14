"""Document <-> OpenRaster bridge tests.

**The two controls that matter most here are the layer order and the
`mimetype` member**, and both are easy to write in a way that cannot fail.

A save-then-load round trip cannot catch a reversed stack: reverse on both
sides and the two errors cancel, on every document, forever. So the order is
asserted against the `stack.xml` *text* the writer produced, and separately
against a hand-built container the writer never touched
(`tests/ora_fixtures.py`), which is also what keeps the reader from being
checked only against this project's own output.

The `mimetype` member is checked at a raw byte offset as well as through
`infolist()`. A zip's central directory can list members in an order its local
headers do not follow, so an `infolist()` check alone can pass on a file whose
opening bytes are something else entirely, which is the only thing the
arrangement is for: it is what lets `file(1)`, and any reader that sniffs
rather than unzips, recognise the format at all.

Three layers throughout rather than two, since a two-layer fixture makes
"reversed" and "swapped" the same mistake.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from daubed.core.document import Document, SourceInfo, save_flatten
from daubed.core.flatten import flatten_rgba
from daubed.core.geometry import Point, Size
from daubed.core.importing import GROUPS_NOT_IMPORTED
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind, next_uid
from daubed.core.layer_tree import MAX_GROUP_DEPTH, LayerGroup, effectively_visible
from daubed.core.palette import Palette
from daubed.io import formats, ora_doc, png_codec
from daubed.io.ora_doc import OraError
from tests import ora_fixtures

SIZE = Size(7, 5)

RED = (255, 0, 0, 255)
GREEN = (0, 255, 0, 255)
BLUE = (0, 0, 255, 255)


def solid(colour, size: Size = SIZE) -> np.ndarray:
    pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    pixels[:, :] = colour
    return pixels


def three_layer_doc() -> Document:
    """Bottom to top: red, green, blue, each distinguishable from the others.

    Distinct colours rather than distinct names alone, so a test can tell the
    order from the pixels as well as from the manifest.
    """
    return Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=solid(RED), name="bottom"),
            Layer(
                pixels=solid(GREEN),
                name="middle",
                opacity=0.25,
                blend_mode=BlendMode.MULTIPLY,
            ),
            Layer(pixels=solid(BLUE), name="top", visible=False),
        ],
    )


def indexed_doc() -> Document:
    """An indexed document whose transparent index is not 0, so a blank layer
    filled with zeros is not accidentally correct."""
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[0] = (10, 20, 30, 255)
    entries[1] = (200, 100, 50, 255)
    entries[2] = (0, 0, 0, 0)
    entries[3] = (7, 8, 9, 128)
    palette = Palette(entries=entries, trns_length=4)
    pixels = np.full((SIZE.h, SIZE.w), 1, dtype=np.uint8)
    pixels[0, 0] = 3
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
    )


def saved(tmp_path, doc: Document, name: str = "sprite.ora"):
    path = tmp_path / name
    ora_doc.save(doc, path)
    return path


def stack_of(path) -> ET.Element:
    with zipfile.ZipFile(path) as zf:
        return ET.fromstring(zf.read(ora_doc.STACK_MEMBER))


# ----------------------------------------------------------------------
# The container
# ----------------------------------------------------------------------


def test_the_mimetype_is_the_first_member_stored_and_in_the_opening_bytes(tmp_path):
    """The whole point of the arrangement: a reader that sniffs rather than
    unzips has to find the string at a fixed offset. A local file header is 30
    bytes, then the member name, then the payload, so a first, stored,
    extra-field-free member puts it exactly there."""
    path = saved(tmp_path, three_layer_doc())

    with zipfile.ZipFile(path) as zf:
        first = zf.infolist()[0]
    assert first.filename == "mimetype"
    assert first.compress_type == zipfile.ZIP_STORED
    assert first.extra == b""

    data = path.read_bytes()
    assert data[30:38] == b"mimetype"
    assert data[38 : 38 + len(ora_doc.MIMETYPE)] == ora_doc.MIMETYPE.encode()


def test_the_required_members_are_all_written(tmp_path):
    path = saved(tmp_path, three_layer_doc())

    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
    assert {"mimetype", ora_doc.STACK_MEMBER, ora_doc.MERGED_MEMBER} <= names
    assert ora_doc.THUMBNAIL_MEMBER in names
    assert {ora_doc.layer_member(i) for i in range(3)} <= names


def test_the_manifest_is_well_formed_xml_declaring_the_canvas(tmp_path):
    image = stack_of(saved(tmp_path, three_layer_doc()))

    assert image.tag == "image"
    assert image.get("w") == str(SIZE.w)
    assert image.get("h") == str(SIZE.h)


# ----------------------------------------------------------------------
# Layer order
# ----------------------------------------------------------------------


def test_the_manifest_lists_the_topmost_layer_first(tmp_path):
    """**The control a round trip cannot be.** Save and load reversing
    consistently wrong agree with each other on every document, and are only
    wrong to anything else that opens the file. So this reads the manifest
    text: `stack.xml` runs top to bottom, the model runs bottom to top."""
    doc = three_layer_doc()
    image = stack_of(saved(tmp_path, doc))

    layers = image.find("stack").findall("layer")
    assert [element.get("name") for element in layers] == ["top", "middle", "bottom"]
    assert layers[0].get("src") == ora_doc.layer_member(len(doc.layers) - 1)
    assert layers[-1].get("src") == ora_doc.layer_member(0)


def test_the_first_layer_in_a_hand_built_manifest_becomes_the_top_of_the_stack(
    tmp_path,
):
    """The read direction of the same fact, driven by a container this
    project's writer never produced."""
    path = tmp_path / "handmade.ora"
    members = {
        "a.png": ora_fixtures.png_bytes(ora_fixtures.solid(SIZE.h, SIZE.w, BLUE)),
        "b.png": ora_fixtures.png_bytes(ora_fixtures.solid(SIZE.h, SIZE.w, GREEN)),
        "c.png": ora_fixtures.png_bytes(ora_fixtures.solid(SIZE.h, SIZE.w, RED)),
    }
    stack = ora_fixtures.stack_xml(
        SIZE.w,
        SIZE.h,
        [
            ora_fixtures.layer_xml("a.png", name="top"),
            ora_fixtures.layer_xml("b.png", name="middle"),
            ora_fixtures.layer_xml("c.png", name="bottom"),
        ],
    )
    ora_fixtures.write_ora(path, stack, members)

    doc = ora_doc.load(path)

    assert [layer.name for layer in doc.layers] == ["bottom", "middle", "top"]
    assert tuple(doc.layers[0].pixels[0, 0]) == RED
    assert tuple(doc.layers[-1].pixels[0, 0]) == BLUE


def test_the_active_layer_is_the_top_of_the_stack(tmp_path):
    doc = ora_doc.load(saved(tmp_path, three_layer_doc()))

    assert doc.active_index == len(doc.layers) - 1


# ----------------------------------------------------------------------
# Per-layer attributes
# ----------------------------------------------------------------------


def test_opacity_visibility_and_blend_mode_reach_the_manifest(tmp_path):
    image = stack_of(saved(tmp_path, three_layer_doc()))

    by_name = {
        element.get("name"): element for element in image.find("stack").iter("layer")
    }
    assert by_name["middle"].get("opacity") == "0.25"
    assert by_name["middle"].get("composite-op") == "svg:multiply"
    assert by_name["middle"].get("visibility") == "visible"
    assert by_name["top"].get("visibility") == "hidden"
    assert by_name["bottom"].get("composite-op") == "svg:src-over"


def test_a_saved_document_comes_back_with_its_layer_metadata(tmp_path):
    doc = ora_doc.load(saved(tmp_path, three_layer_doc()))

    assert [layer.name for layer in doc.layers] == ["bottom", "middle", "top"]
    assert [layer.opacity for layer in doc.layers] == [1.0, 0.25, 1.0]
    assert [layer.visible for layer in doc.layers] == [True, True, False]
    assert doc.layers[1].blend_mode is BlendMode.MULTIPLY
    assert doc.layers[0].blend_mode is BlendMode.NORMAL


def _record_save_prompts(monkeypatch) -> list[str]:
    from PyQt5.QtWidgets import QMessageBox

    shown = []

    def question(_parent, _title, text, *args, **kwargs):
        shown.append(text)
        return QMessageBox.Save

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    # A failed-write box is recorded too, since an unanswered one aborts the run.
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(question))
    return shown


def test_a_layer_stack_saved_from_the_window_asks_nothing_and_reopens_whole(
    window, tmp_path, monkeypatch
):
    shown = _record_save_prompts(monkeypatch)
    doc = three_layer_doc()
    window._adopt_document(doc, None, append=True)
    path = tmp_path / "stack.ora"

    assert window._write_to(path) is True
    assert shown == []
    assert window.load_path(path, report_errors=False) is True

    back = window.document
    assert back is not doc
    assert [layer.name for layer in back.layers] == ["bottom", "middle", "top"]
    assert [layer.opacity for layer in back.layers] == [1.0, 0.25, 1.0]
    assert [layer.visible for layer in back.layers] == [True, True, False]
    assert [layer.blend_mode for layer in back.layers] == [
        BlendMode.NORMAL,
        BlendMode.MULTIPLY,
        BlendMode.NORMAL,
    ]
    for ours, theirs in zip(doc.layers, back.layers):
        assert np.array_equal(ours.pixels, theirs.pixels)


def test_an_ora_another_program_wrote_opens_in_the_window_with_its_warning(
    window, tmp_path
):
    """Built without this project's writer, with a blend mode only Krita
    knows, so opening it has something to say."""
    path = tmp_path / "krita-ish.ora"
    ora_fixtures.write_ora(
        path,
        ora_fixtures.stack_xml(
            SIZE.w,
            SIZE.h,
            [
                ora_fixtures.layer_xml("a.png", name="top", composite_op="krita:add"),
                ora_fixtures.layer_xml("b.png", name="bottom", visibility="hidden"),
            ],
        ),
        {
            "a.png": ora_fixtures.png_bytes(ora_fixtures.solid(SIZE.h, SIZE.w, BLUE)),
            "b.png": ora_fixtures.png_bytes(ora_fixtures.solid(SIZE.h, SIZE.w, RED)),
        },
    )

    assert window.load_path(path, report_errors=False) is True

    document = window.document
    assert [layer.name for layer in document.layers] == ["bottom", "top"]
    assert [layer.visible for layer in document.layers] == [False, True]
    assert tuple(document.layers[0].pixels[0, 0]) == RED
    assert "krita:add" in window.status_message
    assert window.status_message == document.warnings[-1]


def test_the_spec_defaults_apply_to_a_layer_that_names_nothing(tmp_path):
    """Every attribute but `src` is optional, and a reader that treated a
    missing `visibility` as hidden would open a real file blank."""
    path = tmp_path / "bare.ora"
    ora_fixtures.write_ora(
        path,
        ora_fixtures.stack_xml(
            SIZE.w, SIZE.h, [ora_fixtures.layer_xml("only.png")]
        ),
        {"only.png": ora_fixtures.png_bytes(ora_fixtures.solid(SIZE.h, SIZE.w, RED))},
    )

    layer = ora_doc.load(path).layers[0]

    assert layer.opacity == 1.0
    assert layer.visible
    assert layer.blend_mode is BlendMode.NORMAL


def test_every_blend_mode_the_program_offers_has_a_composite_op():
    """Pins the one hand-written correspondence in the table. Every other
    `BlendMode` value already is its SVG name, so the mapping is derived; if a
    thirteenth mode is ever added it is mapped by that derivation rather than
    silently exported as Normal, and this is what says so.

    Reads the panel's own vocabulary rather than the enum, because what the
    program offers is the thing a file has to be able to carry."""
    from daubed.ui.layers_panel import SUPPORTED_BLEND_MODES

    ops = {mode: ora_doc.composite_op(mode) for mode in SUPPORTED_BLEND_MODES}

    assert ops[BlendMode.NORMAL] == "svg:src-over"
    assert len(set(ops.values())) == len(ops)
    for mode, op in ops.items():
        assert op.startswith("svg:")
        assert ora_doc.BLEND_MODES[op] is mode


def test_an_unknown_composite_op_opens_as_normal_with_a_warning(tmp_path):
    """Krita and GIMP both write blend modes of their own outside the SVG set,
    so this is an ordinary file rather than a broken one. Refusing it would
    make the interop this format exists for fail on a real document."""
    path = tmp_path / "krita-ish.ora"
    ora_fixtures.write_ora(
        path,
        ora_fixtures.stack_xml(
            SIZE.w,
            SIZE.h,
            [ora_fixtures.layer_xml("only.png", name="odd", composite_op="krita:add")],
        ),
        {"only.png": ora_fixtures.png_bytes(ora_fixtures.solid(SIZE.h, SIZE.w, RED))},
    )

    doc = ora_doc.load(path)

    assert doc.layers[0].blend_mode is BlendMode.NORMAL
    assert any("krita:add" in warning for warning in doc.warnings)


# ----------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------


def test_a_layer_smaller_than_the_canvas_is_placed_at_its_offset(tmp_path):
    path = tmp_path / "offset.ora"
    ora_fixtures.write_ora(
        path,
        ora_fixtures.stack_xml(
            SIZE.w,
            SIZE.h,
            [ora_fixtures.layer_xml("patch.png", name="patch", x=2, y=1)],
        ),
        {"patch.png": ora_fixtures.png_bytes(ora_fixtures.solid(2, 3, GREEN))},
    )

    doc = ora_doc.load(path)
    pixels = doc.layers[0].pixels

    assert pixels.shape == (SIZE.h, SIZE.w, 4)
    assert tuple(pixels[1, 2]) == GREEN
    assert tuple(pixels[2, 4]) == GREEN
    assert tuple(pixels[0, 0]) == (0, 0, 0, 0)
    assert tuple(pixels[3, 2]) == (0, 0, 0, 0)
    assert doc.warnings == []


def test_a_layer_hanging_past_the_edge_is_cropped_and_says_so(tmp_path):
    """This program's layers are all canvas-sized, so there is nowhere to keep
    the overhang. Cropping silently would leave the user with a file that has
    quietly lost content on the next save."""
    path = tmp_path / "overhang.ora"
    ora_fixtures.write_ora(
        path,
        ora_fixtures.stack_xml(
            SIZE.w,
            SIZE.h,
            [ora_fixtures.layer_xml("big.png", name="wide", x=-1, y=-1)],
        ),
        {"big.png": ora_fixtures.png_bytes(ora_fixtures.solid(20, 20, BLUE))},
    )

    doc = ora_doc.load(path)

    assert doc.layers[0].pixels.shape == (SIZE.h, SIZE.w, 4)
    assert tuple(doc.layers[0].pixels[0, 0]) == BLUE
    assert any("cropped" in warning for warning in doc.warnings)


def _handmade_groups(tmp_path, body, *, root_attrs="", width=3):
    path = tmp_path / "grouped.ora"
    ora_fixtures.write_ora(
        path,
        f'<image w="{width}" h="1"><stack{root_attrs}>{body}</stack></image>',
        {
            f"{name}.png": ora_fixtures.png_bytes(solid(colour, Size(1, 1)))
            for name, colour in [("r", RED), ("g", GREEN), ("b", BLUE)]
        },
    )
    return ora_doc.load(path)


def test_nested_stacks_keep_fields_and_default_to_isolate(tmp_path):
    doc = _handmade_groups(
        tmp_path,
        '<stack name="outer" opacity="0.75" composite-op="svg:multiply" x="99" y="99">'
        '<stack name="inner" isolation="auto" visibility="hidden">'
        '<layer src="b.png" name="hidden member"/></stack>'
        '<layer src="g.png" name="inside" x="1"/></stack>'
        '<layer src="r.png" name="outside"/>',
        root_attrs=' name="ignored" opacity="0" visibility="hidden"',
    )

    outer, inner = doc.layer_groups
    assert (outer.name, outer.parent, outer.opacity, outer.blend_mode, outer.visible) == (
        "outer", None, 0.75, BlendMode.MULTIPLY, True,
    )
    assert (inner.name, inner.parent, inner.opacity, inner.blend_mode, inner.visible) == (
        "inner", outer.uid, 1.0, None, False,
    )
    assert [layer.name for layer in doc.layers] == ["outside", "inside", "hidden member"]
    assert [layer.group_uid for layer in doc.layers] == [None, outer.uid, inner.uid]
    assert all(layer.opacity == 1.0 and layer.visible for layer in doc.layers)
    assert not effectively_visible(doc, doc.layers[-1])
    assert doc.warnings == []
    assert save_flatten(doc).tolist() == [[list(RED), [0, 255, 0, 191], [0, 0, 0, 0]]]


def test_faded_auto_multiplies_children_but_stops_at_an_isolated_composite(tmp_path):
    doc = _handmade_groups(
        tmp_path,
        '<stack name="outer" isolation="auto" opacity="0.5" composite-op="krita:ignored">'
        '<layer src="b.png" name="top"/><layer src="r.png" name="bottom"/>'
        '<stack name="inner" isolation="auto" opacity="0.5">'
        '<layer src="b.png" name="nested" x="2" opacity="0.5"/>'
        '<stack name="isolated" isolation="isolate" opacity="0.5" composite-op="svg:multiply">'
        '<layer src="g.png" name="isolated top" x="1"/>'
        '<layer src="g.png" name="isolated bottom" x="1"/></stack></stack></stack>'
        '<layer src="r.png" name="backdrop" x="1"/>',
    )

    outer, inner, isolated = doc.layer_groups
    assert [group.parent for group in doc.layer_groups] == [None, outer.uid, inner.uid]
    assert [group.opacity for group in doc.layer_groups] == [1.0, 1.0, 0.125]
    assert [group.blend_mode for group in doc.layer_groups] == [None, None, BlendMode.MULTIPLY]
    assert [layer.opacity for layer in doc.layers] == [1.0, 1.0, 1.0, 0.125, 0.5, 0.5]
    assert doc.warnings == []
    # x=0: half-opacity blue over half-opacity red, coverage 3/4.
    # x=1: opaque green inside isolation, then 1/8 Multiply over opaque red.
    # x=2: the two auto fades and the leaf's own fade give 1/8 coverage.
    assert save_flatten(doc).tolist() == [[[85, 0, 170, 191], [223, 0, 0, 255], [0, 0, 255, 32]]]


def test_only_groups_past_the_depth_limit_fold_into_their_ancestor(tmp_path):
    doc = _handmade_groups(
        tmp_path,
        ''.join(f'<stack name="g{i}">' for i in range(1, MAX_GROUP_DEPTH))
        + f'<stack name="g{MAX_GROUP_DEPTH}" opacity="0.75" composite-op="svg:multiply">'
        '<layer src="b.png" name="above"/>'
        '<stack opacity="0.5" visibility="hidden" composite-op="svg:screen">'
        '<stack isolation="auto" opacity="0.5">'
        '<layer src="g.png" name="too deep" opacity="0.5"/>'
        '</stack></stack><layer src="r.png" name="below"/>'
        + '</stack>' * MAX_GROUP_DEPTH
        + '<layer src="r.png" name="outside"/>',
    )

    assert [g.name for g in doc.layer_groups] == [f"g{i}" for i in range(1, MAX_GROUP_DEPTH + 1)]
    deepest = doc.layer_groups[-1]
    assert (deepest.opacity, deepest.blend_mode) == (0.75, BlendMode.MULTIPLY)
    assert [layer.name for layer in doc.layers] == ["outside", "below", "too deep", "above"]
    assert [layer.group_uid for layer in doc.layers] == [None] + [deepest.uid] * 3
    assert [layer.opacity for layer in doc.layers] == [1.0, 1.0, 0.125, 1.0]
    assert [layer.visible for layer in doc.layers] == [True, True, False, True]
    assert doc.warnings == [ora_doc.GROUPS_FLATTENED_WARNING]


def test_empty_groups_are_dropped_including_wrappers_with_only_empty_children(tmp_path):
    doc = _handmade_groups(
        tmp_path,
        '<stack name="discard"><stack name="empty"/></stack>'
        '<stack name="keep"><stack name="also empty"/><layer src="r.png"/></stack>',
    )

    assert [group.name for group in doc.layer_groups] == ["keep"]
    assert doc.layers[0].group_uid == doc.layer_groups[0].uid
    assert doc.warnings == [ora_doc.EMPTY_GROUP_WARNING]


def test_unknown_isolation_and_blend_fall_back_and_keep_existing_layer_warnings(tmp_path):
    doc = _handmade_groups(
        tmp_path,
        '<stack name="odd" isolation="vendor:isolation" composite-op="krita:add">'
        '<layer src="r.png" name="overhang" x="-1" composite-op="krita:subtract"/></stack>',
    )

    assert doc.layer_groups[0].blend_mode is BlendMode.NORMAL
    assert doc.warnings == [
        ora_doc.UNKNOWN_ISOLATION_WARNING.format(name="odd", isolation="vendor:isolation"),
        ora_doc.UNKNOWN_GROUP_BLEND_WARNING.format(name="odd", op="krita:add"),
        ora_doc.CROPPED_WARNING.format(name="overhang"),
        ora_doc.UNKNOWN_BLEND_WARNING.format(name="overhang", op="krita:subtract"),
    ]


@pytest.mark.parametrize("isolation", ["isolate", "auto"])
def test_import_from_file_drops_source_groups_keeps_hidden_members_and_undoes(
    window, tmp_path, monkeypatch, isolation,
):
    from PyQt5.QtWidgets import QFileDialog

    source = _handmade_groups(
        tmp_path,
        f'<stack name="hidden" isolation="{isolation}" visibility="hidden">'
        '<stack isolation="auto"><layer src="b.png" name="member" opacity="0.25" '
        'composite-op="svg:multiply"/></stack></stack>'
        '<layer src="g.png" name="outside"/>',
    )
    assert source.layers[-1].visible  # Hidden through the *grandparent* only.
    doc = three_layer_doc()
    original = list(doc.layers)
    window._adopt_document(doc, None, append=True)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(
        lambda *_: (str(tmp_path / "grouped.ora"), "")
    ))

    window.import_layers()

    assert (GROUPS_NOT_IMPORTED in window.status_message) is (isolation == "isolate")
    imported = doc.layers[1:3]
    assert [layer.name for layer in imported] == ["outside", "member"]
    assert [layer.visible for layer in imported] == [True, False]
    assert all(layer.group_uid is None for layer in imported)
    assert doc.layer_groups == ()
    assert imported[1].opacity == 0.25 and imported[1].blend_mode is BlendMode.MULTIPLY
    assert doc.history.undo_description == "Import Layers"
    window.undo()
    assert list(doc.layers) == original
    assert not doc.history.can_undo
    window.redo()
    assert doc.layers[2] is imported[1] and not doc.layers[2].visible
    doc.validate()


def test_import_from_file_reports_existing_ora_loader_warnings(window, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QFileDialog

    source = _handmade_groups(
        tmp_path,
        '<stack isolation="auto"><layer src="r.png" name="overhang" x="-1" '
        'composite-op="krita:subtract"/></stack>',
    )
    window._adopt_document(three_layer_doc(), None, append=True)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(
        lambda *_: (str(tmp_path / "grouped.ora"), "")
    ))

    window.import_layers()

    assert len(source.warnings) == 2
    assert window.status_message == "; ".join(source.warnings)


def test_export_writes_nested_stacks_and_layers_in_top_first_xml_order(tmp_path):
    outer = LayerGroup(next_uid(), "Outer")
    inner = LayerGroup(next_uid(), "Inner", parent=outer.uid, visible=False,
                       opacity=0.75, blend_mode=BlendMode.SCREEN)
    doc = three_layer_doc()
    doc.layers[1].set_group(outer.uid)
    doc.layers[2].set_group(inner.uid)
    doc.layers.append(Layer(pixels=solid(RED), name="above", group_uid=outer.uid))
    doc.layer_groups = (outer, inner)

    path = saved(tmp_path, doc)
    root = stack_of(path).find("stack")
    assert root.attrib == {}
    assert [(item.tag, item.get("name")) for item in root] == [
        ("stack", "Outer"), ("layer", "bottom"),
    ]
    assert root[0].attrib == {"name": "Outer", "opacity": "1.0", "visibility": "visible",
                              "isolation": "auto"}
    assert [(item.tag, item.get("name")) for item in root[0]] == [
        ("layer", "above"), ("stack", "Inner"), ("layer", "middle"),
    ]
    assert root[0][1].attrib == {
        "name": "Inner", "opacity": "0.75", "visibility": "hidden",
        "isolation": "isolate", "composite-op": "svg:screen",
    }
    assert root[0][1][0].get("src") == ora_doc.layer_member(2)
    back = ora_doc.load(path)
    assert back.warnings == [] and ora_doc.losses(doc) == ()
    assert np.array_equal(save_flatten(doc), save_flatten(back))


@pytest.mark.parametrize("locked,collapsed,expected", [
    (True, False, ora_doc.GROUP_LOCKS_LOST),
    (False, True, ora_doc.GROUP_COLLAPSE_LOST),
])
def test_openraster_names_group_lock_and_collapse_losses_independently(locked, collapsed, expected):
    doc = three_layer_doc()
    group = LayerGroup(next_uid(), "Editing state", locked=locked)
    doc.layers[1].set_group(group.uid)
    doc.layer_groups = (group,)
    if collapsed:
        doc.collapsed_groups = frozenset({group.uid})

    assert ora_doc.losses(doc) == (expected,)


def test_faded_pass_through_export_warns_and_uses_one_approximation_for_tree_and_previews(
    window, tmp_path, monkeypatch,
):
    shown = _record_save_prompts(monkeypatch)
    doc = three_layer_doc()
    doc.layers.pop()  # Red backdrop, one Multiply member.
    group = LayerGroup(next_uid(), "Fade", opacity=0.5)
    doc.layers[1].set_group(group.uid)
    doc.layers[1].opacity = 1.0
    doc.layer_groups = (group,)
    window._adopt_document(doc, None, append=True)
    path = tmp_path / "fade.ora"

    assert window._write_to(path) is True
    assert len(shown) == 1 and ora_doc.FADED_PASS_THROUGH_LOST in shown[0]
    assert doc.layer_groups == (group,)
    assert tuple(save_flatten(doc)[0, 0]) == (128, 0, 0, 255)
    stack = stack_of(path).find("stack/stack")
    assert stack.get("isolation") == "isolate"
    assert stack.get("composite-op") == "svg:src-over"
    assert stack.get("opacity") == "0.5"
    back = ora_doc.load(path)
    assert back.layers[1].blend_mode is BlendMode.MULTIPLY
    assert back.layers[1].opacity == 1.0
    expected = (128, 128, 0, 255)
    assert np.all(save_flatten(back) == expected)
    with zipfile.ZipFile(path) as archive:
        for name in (ora_doc.MERGED_MEMBER, ora_doc.THUMBNAIL_MEMBER):
            assert np.all(png_codec.decode(archive.read(name)).pixels == expected), name


# ----------------------------------------------------------------------
# The merged image and the thumbnail
# ----------------------------------------------------------------------


def test_the_merged_image_is_the_flattened_stack(tmp_path):
    """Required by the spec, and what a viewer that does not composite shows.
    Compared against this program's own reference flatten rather than against
    a fixed colour, so it stays right as the compositor changes."""
    doc = three_layer_doc()
    path = saved(tmp_path, doc)

    with zipfile.ZipFile(path) as zf:
        merged = png_codec.decode(zf.read(ora_doc.MERGED_MEMBER))

    assert merged.color_type == 6
    assert np.array_equal(merged.pixels, flatten_rgba(doc.layers, doc.size))


def test_the_thumbnail_fits_the_spec_limit_and_keeps_the_shape(tmp_path):
    doc = Document(
        size=Size(600, 300),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=solid(RED, Size(600, 300)), name="Background")],
    )
    path = saved(tmp_path, doc)

    with zipfile.ZipFile(path) as zf:
        thumbnail = png_codec.decode(zf.read(ora_doc.THUMBNAIL_MEMBER))

    assert thumbnail.width == ora_doc.THUMBNAIL_MAX
    assert thumbnail.height == ora_doc.THUMBNAIL_MAX // 2
    assert tuple(thumbnail.pixels[0, 0]) == RED


def test_a_small_document_keeps_its_thumbnail_full_size(tmp_path):
    path = saved(tmp_path, three_layer_doc())

    with zipfile.ZipFile(path) as zf:
        thumbnail = png_codec.decode(zf.read(ora_doc.THUMBNAIL_MEMBER))

    assert (thumbnail.width, thumbnail.height) == (SIZE.w, SIZE.h)


# ----------------------------------------------------------------------
# Indexed documents, and what they cost
# ----------------------------------------------------------------------


def test_an_indexed_document_is_written_as_rgba_layers(tmp_path):
    """OpenRaster has no indexed mode at all: every layer is an RGBA PNG. The
    colours are exact, through the palette's own lookup, so what the format
    loses is the index identity rather than any pixel."""
    doc = indexed_doc()
    path = saved(tmp_path, doc)

    with zipfile.ZipFile(path) as zf:
        layer = png_codec.decode(zf.read(ora_doc.layer_member(0)))

    assert layer.color_type == 6
    expected = doc.palette.lut_straight[doc.layers[0].pixels]
    assert np.array_equal(layer.pixels, expected)


def test_an_openraster_file_always_opens_as_truecolour(tmp_path):
    """Never requantised back to indices, however on-palette the pixels look.
    Real Doom palettes hold byte-identical duplicate entries, and the
    transparent index (usually 247, which repeats the black at index 0) can duplicate an
    opaque colour, so a
    proximity-based match punches holes in a sprite by colour alone."""
    doc = ora_doc.load(saved(tmp_path, indexed_doc()))

    assert doc.kind is PixelKind.RGBA8
    assert doc.palette is None


def test_losses_names_the_index_loss_for_an_indexed_document():
    assert ora_doc.losses(indexed_doc()) == (ora_doc.INDEX_LOST,)


def test_the_window_names_the_index_loss_before_saving_an_indexed_image(
    window, tmp_path, monkeypatch
):
    shown = _record_save_prompts(monkeypatch)
    window._adopt_document(indexed_doc(), None, append=True)

    assert window._write_to(tmp_path / "sprite.ora") is True

    assert len(shown) == 1
    assert ora_doc.FORMAT_NAME in shown[0]
    assert ora_doc.INDEX_LOST in shown[0]


def test_losses_is_empty_for_a_plain_truecolour_document():
    assert ora_doc.losses(three_layer_doc()) == ()


def test_losses_names_the_index_loss_for_a_document_held_as_truecolour():
    """A document this program opened out of a palette saves back into it on
    an ordinary save, and cannot here. Staying silent about that would be the
    losslessness-by-omission the whole seam exists to prevent."""
    doc = three_layer_doc()
    doc.former_palette = indexed_doc().palette
    doc.restore_indexed_on_save = True

    assert ora_doc.INDEX_LOST in ora_doc.losses(doc)


def test_losses_names_the_frame_timing_a_document_carries():
    """**Read off the layers, not off the source chunks.** A document loaded
    from a GIF carries `FrameInfo` and no `SourceInfo` at all, so a
    chunk-only test would let its timing go with nothing said anywhere: this
    format keeps the layer stack, so the window's flatten and animation
    warnings both stay quiet and `losses` is the only thing that speaks."""
    doc = three_layer_doc()
    for delay, layer in enumerate(doc.layers):
        layer.frame = FrameInfo(delay_ms=100 + delay)

    assert ora_doc.ANIMATION_LOST in ora_doc.losses(doc)


def test_losses_names_the_animation_once_for_a_document_from_an_apng():
    """An APNG-derived document carries both the frame timing and the chunks
    that expressed it. Naming the same loss twice reads as two losses, so the
    metadata sentence covers only what the animation sentence does not."""
    doc = three_layer_doc()
    doc.layers[0].frame = FrameInfo(delay_ms=100)
    doc.source = SourceInfo(
        color_type=6,
        bit_depth=8,
        chunk_order=["IHDR"],
        ancillary=(("acTL", b"\0" * 8), ("fcTL", b"\0" * 26), ("pHYs", b"\0" * 9)),
    )

    drops = ora_doc.losses(doc)

    assert ora_doc.ANIMATION_LOST in drops
    assert ora_doc.METADATA_LOST.format(chunks="pHYs") in drops


def test_losses_names_sprite_offsets_and_png_metadata():
    doc = three_layer_doc()
    doc.offsets = Point(3, 4)
    doc.source = SourceInfo(
        color_type=6,
        bit_depth=8,
        chunk_order=["IHDR"],
        ancillary=(("grAb", b"\0" * 8), ("pHYs", b"\0" * 9)),
    )

    drops = ora_doc.losses(doc)

    assert ora_doc.OFFSETS_LOST in drops
    # grAb excluded: the offsets sentence above already covers it, and naming
    # the same loss twice reads as two losses.
    assert ora_doc.METADATA_LOST.format(chunks="pHYs") in drops


# ----------------------------------------------------------------------
# Files that cannot be read
# ----------------------------------------------------------------------


def test_a_zip_with_no_mimetype_member_is_refused(tmp_path):
    path = tmp_path / "plain.zip.ora"
    ora_fixtures.write_ora(
        path,
        ora_fixtures.stack_xml(SIZE.w, SIZE.h, [ora_fixtures.layer_xml("a.png")]),
        {"a.png": ora_fixtures.png_bytes(ora_fixtures.solid(SIZE.h, SIZE.w, RED))},
        mimetype=None,
    )

    with pytest.raises(OraError, match="no mimetype member"):
        ora_doc.load(path)


def test_a_zip_declaring_another_mimetype_is_refused(tmp_path):
    path = tmp_path / "odf.ora"
    ora_fixtures.write_ora(
        path,
        ora_fixtures.stack_xml(SIZE.w, SIZE.h, [ora_fixtures.layer_xml("a.png")]),
        {"a.png": ora_fixtures.png_bytes(ora_fixtures.solid(SIZE.h, SIZE.w, RED))},
        mimetype="application/vnd.oasis.opendocument.text",
    )

    with pytest.raises(OraError, match="declares itself as"):
        ora_doc.load(path)


def test_a_mimetype_written_the_wrong_way_round_is_still_read(tmp_path):
    """Deliberately lenient in the read direction only. The arrangement is
    what a *writer* owes the format, and a file that gets it wrong is still
    unambiguously an OpenRaster image to anything that unzips it, so refusing
    one would lose a user's work for a reason they cannot act on."""
    path = tmp_path / "sloppy.ora"
    ora_fixtures.write_ora(
        path,
        ora_fixtures.stack_xml(SIZE.w, SIZE.h, [ora_fixtures.layer_xml("a.png")]),
        {"a.png": ora_fixtures.png_bytes(ora_fixtures.solid(SIZE.h, SIZE.w, RED))},
        mimetype_first=False,
        mimetype_stored=False,
    )

    assert len(ora_doc.load(path).layers) == 1


def test_a_file_that_is_not_a_zip_at_all_is_refused(tmp_path):
    path = tmp_path / "actually-a-png.ora"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 40)

    with pytest.raises(OraError):
        ora_doc.load(path)


def test_a_container_with_no_stack_manifest_is_refused(tmp_path):
    path = tmp_path / "empty.ora"
    with zipfile.ZipFile(path, "w") as zf:
        info = zipfile.ZipInfo("mimetype", (1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_STORED
        zf.writestr(info, ora_doc.MIMETYPE)

    with pytest.raises(OraError, match="no stack.xml"):
        ora_doc.load(path)


def test_a_manifest_that_is_not_valid_xml_is_refused(tmp_path):
    path = tmp_path / "torn.ora"
    ora_fixtures.write_ora(path, "<image><stack>", {})

    with pytest.raises(OraError, match="not valid XML"):
        ora_doc.load(path)


def test_a_manifest_with_a_document_type_declaration_is_refused(tmp_path):
    """Entity declarations need a DTD, so refusing one closes the whole
    expansion-bomb family on a file the user only asked to look at."""
    path = tmp_path / "bomb.ora"
    ora_fixtures.write_ora(
        path,
        '<?xml version="1.0"?><!DOCTYPE image [<!ENTITY a "aaaa">]>'
        f'<image w="{SIZE.w}" h="{SIZE.h}"><stack/></image>',
        {},
    )

    with pytest.raises(OraError, match="document type declaration"):
        ora_doc.load(path)


def test_a_manifest_listing_no_layers_is_refused(tmp_path):
    path = tmp_path / "bare.ora"
    ora_fixtures.write_ora(path, ora_fixtures.stack_xml(SIZE.w, SIZE.h, []), {})

    with pytest.raises(OraError, match="lists no layers"):
        ora_doc.load(path)


def test_a_layer_naming_a_member_that_is_not_there_is_refused(tmp_path):
    path = tmp_path / "dangling.ora"
    ora_fixtures.write_ora(
        path,
        ora_fixtures.stack_xml(
            SIZE.w, SIZE.h, [ora_fixtures.layer_xml("missing.png")]
        ),
        {},
    )

    with pytest.raises(OraError, match="not in the file"):
        ora_doc.load(path)


def test_a_manifest_declaring_no_size_is_refused(tmp_path):
    path = tmp_path / "sizeless.ora"
    ora_fixtures.write_ora(
        path, "<image><stack><layer src=\"a.png\"/></stack></image>", {}
    )

    with pytest.raises(OraError, match="no usable image size"):
        ora_doc.load(path)


# ----------------------------------------------------------------------
# The dispatch seam
# ----------------------------------------------------------------------


def test_the_extension_is_registered_and_keeps_the_layer_stack(tmp_path):
    """`keeps_layers` rather than `is_native`: the save warning would
    otherwise tell the user an OpenRaster image "cannot hold a layer stack",
    which is exactly the false statement the three-category split exists to
    prevent."""
    assert formats.codec_for("a.ora") is ora_doc
    assert formats.keeps_layers("a.ora")
    assert not formats.is_native("a.ora")

    path = tmp_path / "through-dispatch.ora"
    formats.save_any(three_layer_doc(), path)

    assert len(formats.load_any(path).layers) == 3


def test_saving_the_same_document_twice_produces_the_same_bytes(tmp_path):
    """Fixed member timestamps, so a file does not rewrite itself on every
    save for no reason."""
    doc = three_layer_doc()
    first = saved(tmp_path, doc, "one.ora")
    second = saved(tmp_path, doc, "two.ora")

    assert first.read_bytes() == second.read_bytes()
