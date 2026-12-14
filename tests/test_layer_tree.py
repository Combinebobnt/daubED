"""Layer groups over a flat stack, and the readers that must honour them."""

from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path

import numpy as np
import pytest

from daubed.core import frames, geom_ops, importing
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind, layer_refusal, next_uid
from daubed.core.layer_tree import (
    MAX_GROUP_DEPTH,
    GroupNode,
    LayerGroup,
    Row,
    active_group,
    ancestors,
    compile_stack,
    display_rows,
    effectively_locked,
    effectively_visible,
    first_blocking_group,
    insertion_group,
    span,
)
from daubed.core.palette import Palette
from daubed.io import apng_doc, daub_doc, gif_doc, webp_doc
from daubed.ops import OPERATIONS
from daubed.ops.frame_hue_shift import HueShiftPerFrameOperation
from daubed.ops.invert import InvertOperation
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.macro_commands import MACRO_COMMANDS
from daubed.scripting import ScriptContext, ScriptEntry, run_script
from daubed.tools.base import ToolContext
from daubed.tools.pencil import PencilTool
from daubed.tools.shapes import ShapesTool


def group(name, **kwargs):
    return LayerGroup(next_uid(), name, **kwargs)


def document(*parents, groups=(), indexed=False):
    entries = np.array([(i, i * 23, i * 39, 255 if i != 5 else 0) for i in range(6)], np.uint8)
    palette = Palette(entries, trns_length=6)
    indices = np.array([[0, 1], [2, 3]], np.uint8)
    layers = [
        Layer(
            pixels=(indices + i) % 5 if indexed else entries[(indices + i) % 5],
            name=f"L{i}", frame=FrameInfo(100 + i * 10), group_uid=parent,
        )
        for i, parent in enumerate(parents)
    ]
    return Document(
        Size(2, 2), PixelKind.INDEX8 if indexed else PixelKind.RGBA8, layers,
        palette=palette if indexed else None, layer_groups=groups,
    )


@pytest.mark.parametrize("case, message", [
    ("duplicate", "duplicate layer group uid"),
    ("collision", "layer 'L0' shares a uid with a layer group"),
    ("unknown membership", "layer 'L0' has an unknown layer group"),
    ("unknown parent", "layer group 'Shading' has an unknown parent"),
    ("cycle", "is in a parent cycle"),
    ("empty", "layer group 'Shading' is empty"),
    ("split", "layer group 'Shading' is not contiguous"),
    ("opacity", "layer group 'Shading' has opacity outside 0..1"),
    ("nan opacity", "layer group 'Shading' has opacity outside 0..1"),
    ("blend", "layer group 'Shading' has an invalid blend mode"),
    ("indexed opacity", "indexed layer group 'Shading' must be Pass Through at opacity 1"),
    ("indexed blend", "indexed layer group 'Shading' must be Pass Through at opacity 1"),
])
def test_validate_names_the_broken_invariant(case, message):
    outer = group("Shading")
    inner = group("Ink", parent=outer.uid)
    doc = document(
        inner.uid, outer.uid, None, groups=(outer, inner), indexed=case.startswith("indexed")
    )
    if case == "duplicate":
        doc.layer_groups = (outer, inner, inner)
    elif case == "collision":
        doc.layers[0].uid = outer.uid
    elif case == "unknown membership":
        doc.layers[0].set_group(-1)
    elif case == "unknown parent":
        doc.layer_groups = (replace(outer, parent=-1), inner)
    elif case == "cycle":
        doc.layer_groups = (replace(outer, parent=inner.uid), inner)
    elif case == "empty":
        doc = document(None, groups=(outer,))
    elif case == "split":
        doc.layers[1], doc.layers[2] = doc.layers[2], doc.layers[1]
    else:
        field, value = {
            "opacity": ("opacity", -0.01), "nan opacity": ("opacity", float("nan")),
            "blend": ("blend_mode", "normal"), "indexed opacity": ("opacity", 0.5),
            "indexed blend": ("blend_mode", BlendMode.NORMAL),
        }[case]
        doc.layer_groups = (outer.with_field(field, value), inner)
    with pytest.raises(ValueError, match=message):
        doc.validate()


def test_the_depth_cap_counts_ancestors_including_the_direct_parent():
    groups = [group("Root")]
    for i in range(1, MAX_GROUP_DEPTH + 1):
        groups.append(group(f"G{i}", parent=groups[-1].uid))
    doc = document(groups[-2].uid, groups=tuple(groups[:-1]))
    doc.validate()
    doc.layers[0].set_group(groups[-1].uid)
    doc.layer_groups = tuple(groups)
    with pytest.raises(
        ValueError, match=f"layer group 'G{MAX_GROUP_DEPTH}' exceeds depth {MAX_GROUP_DEPTH}"
    ):
        doc.validate()


@pytest.fixture
def nested():
    outer = group("Shading")
    middle = group("Light", parent=outer.uid)
    inner = group("Glow", parent=middle.uid)
    doc = document(None, outer.uid, inner.uid, middle.uid, None, groups=(inner, outer, middle))
    return doc, outer, middle, inner


def test_three_levels_and_half_open_spans(nested):
    doc, outer, middle, inner = nested
    doc.validate()
    assert ancestors(doc.layer_groups, inner.uid) == (inner, middle, outer)
    assert ancestors(doc.layer_groups, None) == ()
    assert [span(doc.layers, doc.layer_groups, g.uid) for g in (outer, middle, inner)] == [
        (1, 4), (2, 4), (2, 3),
    ]


def test_group_fields_are_immutable_and_replacement_preserves_identity(nested):
    doc, outer, _, _ = nested
    with pytest.raises(FrozenInstanceError):
        outer.opacity = 0.25
    with pytest.raises(KeyError, match="parent"):
        outer.with_field("parent", None)
    updated = tuple(g.with_field("opacity", 0.25) if g is outer else g for g in doc.layer_groups)
    revision = doc.revision
    assert doc.set_document_field("layer_groups", updated)
    assert doc.revision == revision + 1
    assert doc.layer_groups == updated
    assert updated[1].uid == outer.uid and outer.opacity == 1.0


def test_compile_without_groups_preserves_every_layer_and_its_identity():
    doc = document(None, None)
    doc.layers[0].set_visible(False)
    doc.layers[1].set_opacity(0)
    assert compile_stack(doc.layers) == tuple(doc.layers)


def test_compile_inlines_pass_through_but_keeps_isolated_and_faded_nodes():
    fade = group("Fade", opacity=0.5)
    plain = group("Pass Through", parent=fade.uid)
    isolated = group("Isolated Normal", parent=plain.uid, blend_mode=BlendMode.NORMAL)
    hidden = group("Hide", parent=fade.uid, visible=False)
    hidden_child = group("Hide Child", parent=hidden.uid, opacity=0.7)
    doc = document(None, plain.uid, isolated.uid, hidden_child.uid, fade.uid, None,
                   groups=(hidden_child, isolated, fade, hidden, plain))
    doc.validate()
    a, b, c, _, e, f = doc.layers
    assert compile_stack(doc.layers, doc.layer_groups) == (
        a, GroupNode(fade, (b, GroupNode(isolated, (c,)), e)), f,
    )


def test_display_rows_reverse_siblings_without_hiding_hidden_rows(nested):
    doc, outer, middle, inner = nested
    a, b, c, d, e = doc.layers
    doc.layer_groups = tuple(
        g.with_field("visible", False) if g is middle else g for g in doc.layer_groups
    )
    assert display_rows(doc) == [
        Row("layer", e.uid, 0), Row("group", outer.uid, 0), Row("group", middle.uid, 1),
        Row("layer", d.uid, 2), Row("group", inner.uid, 2), Row("layer", c.uid, 3),
        Row("layer", b.uid, 1), Row("layer", a.uid, 0),
    ]
    doc.collapsed_groups = frozenset({middle.uid, -1})
    assert display_rows(doc) == [
        Row("layer", e.uid, 0), Row("group", outer.uid, 0), Row("group", middle.uid, 1),
        Row("layer", b.uid, 1), Row("layer", a.uid, 0),
    ]


def test_insertion_uses_the_anchor_side_of_every_flat_boundary(nested):
    doc, outer, middle, inner = nested
    assert [insertion_group(doc, i) for i in range(6)] == [
        None,
        None,
        outer.uid,
        inner.uid,
        middle.uid,
        None,
    ]
    assert [insertion_group(doc, i, below=True) for i in range(6)] == [
        None,
        outer.uid,
        inner.uid,
        middle.uid,
        None,
        None,
    ]
    doc.active_index, doc.active_group = 3, outer.uid
    assert insertion_group(doc, 4) == outer.uid
    assert insertion_group(doc, 4, use_active_group=False) == middle.uid
    assert insertion_group(doc, 4, below=True) is None
    with pytest.raises(IndexError, match="outside"):
        insertion_group(doc, 6)


def test_active_group_ignores_a_missing_uid_or_a_group_outside_the_active_run(nested):
    doc, outer, middle, _ = nested
    doc.active_index, doc.active_group = 3, outer.uid
    assert active_group(doc) is outer
    doc.active_index = 1
    for stale in (middle.uid, doc.active_layer.uid, -1):
        doc.active_group = stale
        doc.validate()
        assert active_group(doc) is None
    assert doc == replace(doc, active_group=None, collapsed_groups=frozenset({middle.uid}))


def test_rotating_a_grouped_document_keeps_every_replacement_field(nested):
    doc, _, _, inner = nested
    before = doc.layers[2]
    before.set_field("visible", False)
    before.set_field("locked", True)
    before.set_field("opacity", 0.4)
    before.set_field("blend_mode", BlendMode.SCREEN)
    assert before.group_uid == inner.uid

    commands.apply_geometry(doc, geom_ops.rotated_half(doc), description="Rotate 180")

    doc.validate()
    after = doc.layers[2]
    assert after.uid != before.uid and after.revision == 0
    np.testing.assert_array_equal(after.pixels, before.pixels[::-1, ::-1])
    assert after.pixels.flags.c_contiguous
    for f in fields(Layer):
        if f.name not in {"uid", "revision", "pixels"}:
            assert getattr(after, f.name) == getattr(before, f.name), f.name


def test_replacement_copy_modes_and_regrouping_keep_their_revision_contract(nested):
    doc, _, middle, inner = nested
    layer = doc.layers[2]
    layer.touch()
    layer.set_group(middle.uid)
    assert layer.revision == 1
    with pytest.raises(KeyError, match="group_uid"):
        layer.set_field("group_uid", inner.uid)
    replacement = layer.replacement(layer.pixels.copy(), keep_uid=True)
    snapshot = layer.clone_content()
    duplicate = layer.duplicate()
    assert replacement.uid == snapshot.uid == layer.uid
    assert replacement.revision == duplicate.revision == 0
    assert snapshot.revision == layer.revision
    assert duplicate.uid not in {layer.uid, *(g.uid for g in doc.layer_groups)}
    for result in (replacement, snapshot, duplicate):
        assert result.group_uid == middle.uid
        assert result is not layer and not np.shares_memory(result.pixels, layer.pixels)


@pytest.mark.parametrize("state", ["hidden", "locked"])
def test_painting_in_a_blocked_ancestor_refuses_with_the_group_name(state):
    outer = group("Shading", visible=state != "hidden", locked=state == "locked")
    inner = group("Highlights", parent=outer.uid)
    doc = document(inner.uid, groups=(inner, outer))
    layer = doc.active_layer
    before = layer.pixels.copy()
    messages = []
    ctx = ToolContext(doc, show_status=messages.append)

    tool = PencilTool()
    tool.on_press(ctx, 0, 0)
    tool.on_release(ctx, 0, 0)

    assert messages == [f'Layer group "Shading" is {state}.']
    assert layer_refusal(layer) == ""
    assert first_blocking_group(doc, layer) is outer
    assert effectively_visible(doc, layer) == (state != "hidden")
    assert effectively_locked(doc, layer) == (state == "locked")
    np.testing.assert_array_equal(layer.pixels, before)
    assert not doc.history.can_undo


def test_group_selection_refuses_implicit_edits_but_not_explicit_targets(nested):
    doc, outer, _, _ = nested
    doc.active_index, doc.active_group = 3, outer.uid
    layer = doc.active_layer
    reason = '"Shading" is a layer group. Select a layer to paint on it.'
    ctx = ToolContext(doc)
    assert layer_refusal(layer, doc) == reason
    assert layer_refusal(doc.layers[1], doc) == ""
    assert not InvertOperation().can_run(doc).enabled
    assert InvertOperation().can_run(doc).reason == reason
    assert HueShiftPerFrameOperation().can_run(doc).enabled
    assert ctx.can_paint() == (False, reason)
    assert ctx.can_paint(layer) == (True, "")
    assert ctx.check_commit_to(layer.uid)


@pytest.mark.parametrize("locked", [False, True])
def test_a_live_shape_lands_on_its_latched_layer_unless_its_group_locks(locked):
    outer = group("Shading")
    doc = document(outer.uid, groups=(outer,))
    messages = []
    ctx = ToolContext(doc, primary_color=(255, 0, 0, 255), show_status=messages.append)
    tool = ShapesTool()
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, 1, 1)
    tool.on_release(ctx, 1, 1)
    assert tool.is_live
    assert not doc.history.can_undo

    doc.active_group = outer.uid
    doc.layer_groups = (outer.with_field("locked", locked),)
    tool.commit(ctx)

    assert doc.history.can_undo is not locked
    if locked:
        assert messages[-1] == 'Not applied: Layer group "Shading" is locked.'
    else:
        assert (doc.active_layer.pixels[..., 0] == 255).any()


def test_named_layer_write_checks_locks_even_behind_a_hidden_ancestor():
    outer = group("Shading", locked=True)
    inner = group("Highlights", visible=False, parent=outer.uid)
    doc = document(inner.uid, groups=(inner, outer))
    doc.active_group = outer.uid
    pixels = doc.active_layer.pixels.copy()
    with pytest.raises(
        commands.LayerWriteRefused, match='Layer group "Shading" is locked'
    ) as raised:
        commands.put_layer_check(doc, "L0", pixels)
    assert raised.value.reason == "locked"
    doc.layer_groups = (inner, outer.with_field("locked", False))
    commands.put_layer_check(doc, "L0", pixels)


def test_scripting_distinguishes_an_implicit_layer_from_an_explicit_target():
    outer = group("Shading")
    doc = document(outer.uid, groups=(outer,))
    doc.active_group = outer.uid
    entry = ScriptEntry("paint", "Paint", Path("paint.py"))

    def run(target):
        text = f"with daub.edit_pixels({target}) as pixels:\n    pixels[:] = 42\n"
        return run_script(entry, text.encode(), ScriptContext((doc,), doc))

    implicit = run("")
    assert not implicit.ok and '"Shading" is a layer group' in implicit.detail
    assert not doc.history.can_undo
    explicit = run("0")
    assert explicit.ok and doc.history.can_undo
    assert (doc.active_layer.pixels == 42).all()
    doc.layer_groups = (outer.with_field("locked", True),)
    locked = run("0")
    assert not locked.ok and 'Layer group "Shading" is locked.' in locked.detail


def test_a_group_lock_greys_the_layer_geometry_action_and_names_the_reason(window):
    outer = group("Shading", locked=True)
    doc = document(None, outer.uid, groups=(outer,))
    doc.active_index = 1
    window._adopt_document(doc, None)
    action = window._actions["layer-rotate-180"]
    reason = 'Layer group "Shading" is locked.'
    assert not action.isEnabled()
    assert action.statusTip() == reason
    before = doc.active_layer.pixels.copy()
    window.rotate_layer_180()
    assert window.status_message == reason
    assert not doc.history.can_undo
    np.testing.assert_array_equal(doc.active_layer.pixels, before)


def test_history_clears_group_selection_only_when_an_item_runs(tmp_path):
    outer = group("Shading")
    doc = document(outer.uid, groups=(outer,))
    doc.active_group = outer.uid
    assert doc.history.undo(doc) is None and doc.active_group == outer.uid
    commands.add_layer(doc, Layer(doc.active_layer.pixels.copy(), name="Added"))
    # Add Layer activates the new leaf; selecting its group uses that top index.
    doc.active_group = outer.uid
    assert doc.history.redo(doc) is None and doc.active_group == outer.uid

    assert doc.history.undo(doc) is not None
    assert doc.active_group is None
    doc.validate()
    path = tmp_path / "after-undo.daub"
    daub_doc.save(doc, path)
    np.testing.assert_array_equal(daub_doc.load(path).layers[0].pixels, doc.layers[0].pixels)
    doc.active_group = outer.uid
    assert doc.history.redo(doc) is not None
    assert doc.active_group is None
    doc.validate()


def test_macro_layer_selection_clears_the_group_even_at_the_same_index():
    outer = group("Shading")
    doc = document(outer.uid, groups=(outer,))
    doc.active_group = outer.uid
    assert MACRO_COMMANDS["layer-select-top"].run(doc)
    assert doc.active_group is None
    assert doc.active_index == 0 and not doc.history.can_undo


def test_refused_macro_restores_the_layer_index_and_clears_group_selection():
    outer = group("Shading")
    doc = document(outer.uid, groups=(outer,))
    doc.active_group = outer.uid
    macro = Macro("invert", "Invert", (MacroStep("invert", {}),))
    outcome = replay(macro, doc, OPERATIONS)
    assert outcome.refused_at == 0 and '"Shading" is a layer group' in outcome.reason
    assert doc.active_group is None and doc.active_index == 0
    assert not doc.history.can_undo


def test_frames_and_import_skip_or_hide_layers_hidden_only_by_an_ancestor():
    outer = group("Shading", visible=False)
    inner = group("Highlights", parent=outer.uid)
    doc = document(None, inner.uid, outer.uid, None, groups=(inner, outer))
    assert frames.frame_sequence(doc) == [0, 3]
    assert [frames.frame_position(doc, i) for i in range(4)] == [0, None, None, 1]
    assert frames.frame_step(doc, 0, +1) == 3
    assert frames.frame_step(doc, 1, +1) == 3
    assert frames.frame_step(doc, 2, -1) == 0
    assert frames.frame_step(doc, 3, +1) == 0
    target = document(None)
    imported = importing.plan_import(doc, target, size=target.size)
    assert [layer.visible for layer in imported.layers] == [True, False, False, True]
    assert all(layer.group_uid is None for layer in imported.layers)


@pytest.mark.parametrize("codec", [apng_doc, gif_doc, webp_doc], ids=["apng", "gif", "webp"])
def test_animated_writer_skips_hidden_group_frames(codec, tmp_path):
    outer = group("Shading", visible=False)
    inner = group("Highlights", parent=outer.uid)
    doc = document(None, inner.uid, None, groups=(inner, outer), indexed=codec is gif_doc)
    doc.loop_count = 2
    path = tmp_path / f"animation.{codec.__name__.split('.')[-1].split('_')[0]}"
    codec.save(doc, path)
    saved = codec.load(path)
    assert [layer.frame.delay_ms for layer in saved.layers] == [100, 120]
    for actual, original in zip(saved.layers, (doc.layers[0], doc.layers[2]), strict=True):
        np.testing.assert_array_equal(actual.pixels, original.pixels)


@pytest.mark.parametrize("codec", [apng_doc, gif_doc, webp_doc], ids=["apng", "gif", "webp"])
def test_animated_codec_refuses_if_all_frames_are_hidden_by_a_group(codec):
    hidden = group("Shading", visible=False)
    doc = document(hidden.uid, hidden.uid, groups=(hidden,), indexed=codec is gif_doc)
    doc.loop_count = 2
    assert codec.refusal(doc) == apng_doc.ALL_HIDDEN_REFUSED


@pytest.mark.parametrize("codec", [apng_doc, gif_doc, webp_doc], ids=["apng", "gif", "webp"])
def test_animated_losses_do_not_count_properties_of_hidden_frames(codec):
    hidden = group("Shading", visible=False)
    doc = document(None, hidden.uid, None, groups=(hidden,))
    doc.layers[1].set_field("opacity", 0.5)
    doc.layers[1].set_field("frame", FrameInfo(1 << 25))
    assert codec.OPACITY_BLEND_LOST not in codec.losses(doc)
    if codec is webp_doc:
        assert codec.DELAY_CLAMPED not in codec.losses(doc)


def test_apng_with_one_effectively_visible_frame_bakes_only_that_layers_opacity():
    hidden = group("Shading", visible=False)
    doc = document(None, hidden.uid, groups=(hidden,))
    doc.active_layer.set_opacity(0.5)
    assert apng_doc.bakes_blending(doc)
    frame, = apng_doc.document_to_apng(doc).frames
    expected = doc.active_layer.pixels.copy()
    expected[:, :, 3] = 128
    np.testing.assert_array_equal(frame.pixels, expected)
