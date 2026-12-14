"""Liquify under Mirror: every copy laid in one dab, from the field as it was.

The property the whole arrangement exists for is exact: on a field that is
its own mirror image, a mirrored dab leaves it its own mirror image, bit for
bit, including where copies overlap on a line. Both halves are then one
nearest pick of mirrored sources, so a symmetric picture stays symmetric to
the byte. That holds at one node per pixel, where the node grid is its own
mirror image; a coarser grid is not in general, and nothing here claims it.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from daubed.core import liquify
from daubed.core.document import Document
from daubed.core.geometry import MirrorAxes, Rect, Size, Symmetry
from daubed.core.layer import Layer, PixelKind
from daubed.core.liquify import (
    BLOAT,
    MODES,
    PUCKER,
    PUSH,
    RESTORE,
    TWIRL_LEFT,
    TWIRL_RIGHT,
    LiquifyField,
    merge_boxes,
    mirror_copies,
)
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.warp import BILINEAR
from daubed.tools.liquify import MODE_OPTION, SAMPLING_OPTION, LiquifyTool
from tests.test_liquify import context_for, hold, make_tool, push, warped

H = Symmetry(horizontal=True)
V = Symmetry(vertical=True)
HV = Symmetry(horizontal=True, vertical=True)
MIRRORS = {"h": H, "v": V, "hv": HV}


def _mirror_residual(d: np.ndarray, symmetry: Symmetry) -> float:
    """How far a field is from its own mirror image: 0.0 when it is exact."""
    worst = 0.0
    if symmetry.horizontal:
        worst = max(worst, np.abs(d[0] + d[0][:, ::-1]).max())
        worst = max(worst, np.abs(d[1] - d[1][:, ::-1]).max())
    if symmetry.vertical:
        worst = max(worst, np.abs(d[0] - d[0][::-1]).max())
        worst = max(worst, np.abs(d[1] + d[1][::-1]).max())
    return float(worst)


def _wander(field: LiquifyField, symmetry: Symmetry, seed: int, dabs: int = 600) -> None:
    """Mixed dabs along a path pulled back to the vertical line every third
    step and the horizontal one every fifth, so copies overlap often, and
    all four do near the crossing."""
    rng = np.random.default_rng(seed)
    side = field.size.w
    at = np.array([side * 0.3, side * 0.4])
    for step in range(dabs):
        mode = MODES[rng.integers(0, len(MODES))]
        move = rng.normal(0, 1.5, 2)
        at = np.clip(at + move, -3, side + 3)
        if step % 3 == 0:
            at[0] = side / 2 + rng.normal(0, 4)
        if step % 5 == 0:
            at[1] = side / 2 + rng.normal(0, 4)
        field.dabs(
            mirror_copies(tuple(at), mode, tuple(move), field.size, symmetry),
            rng.uniform(3, 14),
            rng.uniform(0.2, 1.0),
            hardness=rng.uniform(0, 1),
            rate=rng.uniform(0.02, 0.4),
        )


# ----------------------------------------------------------------------
# The copies
# ----------------------------------------------------------------------


def test_a_copy_reflects_the_centre_the_motion_and_a_twirls_sense():
    size = Size(40, 30)
    copies = mirror_copies((10.25, 4.5), TWIRL_RIGHT, (3.0, -2.0), size, HV)
    assert copies == [
        ((10.25, 4.5), TWIRL_RIGHT, (3.0, -2.0)),
        ((29.75, 4.5), TWIRL_LEFT, (-3.0, -2.0)),
        ((10.25, 25.5), TWIRL_LEFT, (3.0, 2.0)),
        ((29.75, 25.5), TWIRL_RIGHT, (-3.0, 2.0)),
    ]
    # Only a twirl has a sense to reverse.
    for mode in (PUSH, PUCKER, BLOAT, RESTORE):
        assert {copy[1] for copy in mirror_copies((1, 1), mode, (0, 0), size, HV)} == {mode}


def test_a_dab_on_the_line_keeps_its_twin():
    """The twin shares the position and has the opposite motion. Dropping it
    as a duplicate, as the paint tools' copies are, would leave a push along
    the line pushing sideways too."""
    copies = mirror_copies((20.0, 7.0), PUSH, (3.0, 1.0), Size(40, 30), H)
    assert [copy[0] for copy in copies] == [(20.0, 7.0), (20.0, 7.0)]
    assert [copy[2] for copy in copies] == [(3.0, 1.0), (-3.0, 1.0)]


def test_tiling_adds_no_copy_and_a_moved_line_is_the_one_reflected_through():
    size = Size(40, 30)
    tiled = Symmetry(tile_horizontal=True, tile_vertical=True)
    assert mirror_copies((10.0, 4.0), PUSH, (1.0, 0.0), size, tiled) == [
        ((10.0, 4.0), PUSH, (1.0, 0.0))
    ]
    assert (
        len(
            mirror_copies(
                (10.0, 4.0), PUSH, (1.0, 0.0), size, dataclasses.replace(H, tile_horizontal=True)
            )
        )
        == 2
    )
    # The line at x = 12 (24 half pixels), placed at this size.
    moved = Symmetry(horizontal=True, axes=MirrorAxes(x2=24, size=size))
    assert mirror_copies((10.0, 4.0), PUSH, (1.0, 0.0), size, moved)[1][0] == (14.0, 4.0)


def test_a_centre_is_held_to_the_subpixel_grid_before_it_is_mirrored():
    (cx, _cy), _mode, _delta = mirror_copies((10.3, 4.0), PUSH, (0, 0), Size(40, 30), H)[0]
    assert cx * 256 == round(cx * 256) and abs(cx - 10.3) <= 1 / 512
    (mx, _my), _mode, _delta = mirror_copies((10.3, 4.0), PUSH, (0, 0), Size(40, 30), H)[1]
    assert mx == 40 - cx


# ----------------------------------------------------------------------
# The field
# ----------------------------------------------------------------------


def test_a_mirrored_read_of_the_field_agrees_to_the_bit():
    """Before any rounding to float32 hides it: the read at the mirrored node
    and the negated offset is the mirror of the read, exactly. From an
    absolute coordinate the blend fractions round differently on each side."""
    rng = np.random.default_rng(3)
    d = rng.normal(0, 3.0, (2, 9, 65))
    mirrored = d[:, :, ::-1] * np.array([-1.0, 1.0])[:, None, None]
    i, j = np.arange(65)[None, :], np.arange(9)[:, None]
    ox, oy = rng.normal(0, 2.5, (9, 65)), rng.normal(0, 1.5, (9, 65))

    here = liquify._read_offset(d, i, j, ox, oy)
    there = liquify._read_offset(mirrored, i, j, -ox[:, ::-1], oy[:, ::-1])

    np.testing.assert_array_equal(there[0], -here[0][:, ::-1])
    np.testing.assert_array_equal(there[1], here[1][:, ::-1])


@pytest.mark.parametrize("side", [64, 65])
@pytest.mark.parametrize("mirror", sorted(MIRRORS))
def test_a_mirrored_field_stays_its_own_mirror_image_to_the_bit(mirror, side):
    """Odd and even: on an odd side the middle column is its own twin, and
    the motion across the line has to cancel there to exactly zero."""
    symmetry = MIRRORS[mirror]
    for seed in range(4):
        field = LiquifyField(Size(side, side))
        assert field.cell == 1
        _wander(field, symmetry, seed)
        assert np.abs(field.d).max() > 2.0, "the wander barely moved anything"
        assert _mirror_residual(field.d, symmetry) == 0.0


@pytest.mark.parametrize("mode", [PUSH, TWIRL_RIGHT, PUCKER, BLOAT, RESTORE])
def test_copies_that_do_not_overlap_are_each_the_dab_alone(mode):
    """Far from the lines nothing is combined: each copy's nodes hold exactly
    what one `dab` at that copy's centre, sense and motion would write."""
    size = Size(96, 96)
    rng = np.random.default_rng(5)
    start = rng.normal(0, 2.0, (2, 96, 96)).astype(np.float32)
    copies = mirror_copies((20.3, 17.6), mode, (2.5, -1.5), size, HV)

    field = LiquifyField(size)
    field.d[:] = start
    boxes = field.dabs(copies, 9.0, 0.8, hardness=0.3, rate=0.4)
    assert len(boxes) == 4 and merge_boxes(boxes) == boxes

    expected = start.copy()
    for centre, copy_mode, delta in copies:
        alone = LiquifyField(size)
        alone.d[:] = start
        i0, j0, i1, j1 = alone.dab(
            centre, 9.0, copy_mode, 0.8, delta=delta, hardness=0.3, rate=0.4
        )
        expected[:, j0 : j1 + 1, i0 : i1 + 1] = alone.d[:, j0 : j1 + 1, i0 : i1 + 1]
    assert not np.array_equal(expected, start)
    np.testing.assert_array_equal(field.d, expected)


def test_a_push_along_the_line_does_not_drift_across_it():
    """Centred on the line, the two copies' sideways motion cancels to zero
    and their motion along the line adds."""
    size = Size(64, 64)
    field = LiquifyField(size)
    field.dabs(mirror_copies((32.0, 20.0), PUSH, (3.0, 2.0), size, H), 10.0, 0.5)

    alone = LiquifyField(size)
    alone.dab((32.0, 20.0), 10.0, PUSH, 0.5, delta=(3.0, 2.0))
    assert alone.d[0].any()
    assert not field.d[0].any()
    np.testing.assert_array_equal(field.d[1], 2 * alone.d[1])


def test_restore_on_the_line_settles_at_zero():
    """Two full-strength copies each leave nothing. Summed like the other
    modes they would leave minus the field, and the next dab would bring it
    back: a Restore that never settles."""
    size = Size(64, 64)
    field = LiquifyField(size)
    rng = np.random.default_rng(9)
    field.d[:] = rng.normal(0, 3.0, field.d.shape).astype(np.float32)
    middle = (slice(None), slice(18, 23), slice(30, 34))
    assert np.abs(field.d[middle]).min() > 0

    copies = mirror_copies((32.0, 20.0), RESTORE, (0.0, 0.0), size, H)
    for _dab in range(2):
        field.dabs(copies, 10.0, 1.0, hardness=1.0, rate=1.0)
        assert not field.d[middle].any()


def test_copies_stacked_on_both_lines_cannot_fold_a_bloat_through_its_centre():
    """Four coincident copies after a stall each take a quarter of the cap."""
    size = Size(64, 64)
    field = LiquifyField(size)
    field.dabs(
        mirror_copies((32.0, 32.0), BLOAT, (0.0, 0.0), size, HV), 12.0, 1.0, hardness=1.0, rate=5.0
    )
    source_x = np.arange(64) + 0.5 + field.d[0]
    source_y = np.arange(64)[:, None] + 0.5 + field.d[1]
    assert np.abs(field.d).max() > 1.0
    assert (np.diff(source_x, axis=1) > 0).all() and (np.diff(source_y, axis=0) > 0).all()


def test_a_long_mirrored_drag_through_the_crossing_stays_bounded():
    """Overlapping copies are one map, read once. Summing each copy's own
    result reads the field once per copy and takes the unmoved value away as
    often, which amplifies the field's fine detail on every dab: at this size
    a drag through the crossing overflowed within a dozen moves."""
    doc, tool = _symmetric_doc(256, HV, PixelKind.INDEX8), make_tool(size=128)
    ctx, _said = _mirrored_context(doc, HV)
    points = [(48 + 12 * n, 122) for n in range(14)]
    push(tool, ctx, *points, *reversed(points))

    d = tool._session.field.d
    travelled = 2 * 13 * 12
    assert np.isfinite(d).all()
    assert 1.0 < np.abs(d).max() < travelled
    assert _mirror_residual(d, HV) == 0.0


def test_restore_cannot_share_a_dab_with_another_mode():
    field = LiquifyField(Size(16, 16))
    with pytest.raises(ValueError, match="Restore"):
        field.dabs([((4, 4), RESTORE, (0, 0)), ((9, 9), PUCKER, (0, 0))], 3.0, 0.5)


def test_overlapping_boxes_merge_and_far_ones_stay_apart():
    a, b, far = (0, 0, 4, 4), (4, 4, 9, 9), (20, 0, 24, 4)
    assert sorted(merge_boxes([a, far, b])) == [(0, 0, 9, 9), far]
    # A box that bridges two others brings all three together.
    left, right, bridge = (0, 0, 3, 3), (6, 0, 9, 3), (3, 0, 6, 3)
    assert merge_boxes([left, right, bridge]) == [(0, 0, 9, 3)]
    assert merge_boxes([]) == []


# ----------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------


def _symmetric_pixels(side: int, symmetry: Symmetry, kind: PixelKind) -> np.ndarray:
    rng = np.random.default_rng(21)
    if kind is PixelKind.INDEX8:
        pixels = rng.choice(np.array((1, 2, 3, 7, 9), dtype=np.uint8), size=(side, side))
    else:
        pixels = rng.integers(0, 256, (side, side, 4), dtype=np.uint8)
        pixels[..., 3] = np.where(rng.random((side, side)) < 0.1, 0, 255)
    half = side // 2
    if symmetry.horizontal:
        pixels[:, side - half :] = pixels[:, :half][:, ::-1]
    if symmetry.vertical:
        pixels[side - half :] = pixels[:half][::-1]
    return pixels


def _symmetric_doc(side: int, symmetry: Symmetry, kind: PixelKind) -> Document:
    palette = None
    if kind is PixelKind.INDEX8:
        entries = np.zeros((16, 4), dtype=np.uint8)
        for i in range(16):
            entries[i] = ((i * 37) % 256, (i * 91) % 256, (i * 53) % 256, 255)
        entries[5, 3] = 0
        palette = Palette(entries=entries, trns_length=16)
    return Document(
        size=Size(side, side),
        kind=kind,
        layers=[Layer(pixels=_symmetric_pixels(side, symmetry, kind))],
        palette=palette,
    )


def _mirrored_context(doc: Document, symmetry: Symmetry):
    ctx, said = context_for(doc)
    ctx.symmetry = symmetry
    return ctx, said


def _is_its_mirror_image(pixels: np.ndarray, symmetry: Symmetry) -> bool:
    ok = True
    if symmetry.horizontal:
        ok = ok and np.array_equal(pixels, pixels[:, ::-1])
    if symmetry.vertical:
        ok = ok and np.array_equal(pixels, pixels[::-1])
    return bool(ok)


def _strokes_across_the_line(tool: LiquifyTool, ctx) -> None:
    push(tool, ctx, (14, 22), (27, 26), (38, 30), (46, 24))
    hold(tool, ctx, TWIRL_RIGHT, (29, 28))
    hold(tool, ctx, BLOAT, (33, 20))
    hold(tool, ctx, PUCKER, (20, 40))


@pytest.mark.parametrize("side", [64, 65])
@pytest.mark.parametrize("mirror", sorted(MIRRORS))
@pytest.mark.parametrize("kind", [PixelKind.INDEX8, PixelKind.RGBA8])
def test_mirrored_strokes_across_the_line_leave_a_mirror_image(kind, mirror, side):
    """Byte for byte, at nearest sampling, and still one warp of the original."""
    symmetry = MIRRORS[mirror]
    doc, tool = _symmetric_doc(side, symmetry, kind), make_tool()
    ctx, _said = _mirrored_context(doc, symmetry)
    before = doc.layers[0].pixels.copy()
    assert _is_its_mirror_image(before, symmetry)

    _strokes_across_the_line(tool, ctx)

    after = doc.layers[0].pixels
    session = tool._session
    assert (after != before).mean() > 0.1
    assert _mirror_residual(session.field.d, symmetry) == 0.0
    assert _is_its_mirror_image(after, symmetry)
    np.testing.assert_array_equal(after, warped(before, session))


def test_a_mirrored_bilinear_warp_is_one_warp_of_the_original():
    doc, tool = _symmetric_doc(64, H, PixelKind.RGBA8), make_tool()
    tool.set_option(SAMPLING_OPTION, BILINEAR)
    ctx, _said = _mirrored_context(doc, H)
    before = doc.layers[0].pixels.copy()
    _strokes_across_the_line(tool, ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, warped(before, tool._session))


def test_the_mirror_setting_is_latched_at_the_press():
    doc, tool = _symmetric_doc(64, H, PixelKind.INDEX8), make_tool()
    plain, _said = context_for(doc)
    mirrored, _said = _mirrored_context(doc, H)
    tool.set_option(MODE_OPTION, PUSH)

    # Pressed with Mirror off, toggled on mid-drag: the stroke stays single.
    tool.on_press(plain, 10, 20)
    tool.on_move(mirrored, 20, 24)
    tool.on_release(mirrored, 20, 24)
    field = tool._session.field
    assert field.d[:, :, :32].any() and not field.d[:, :, 40:].any()

    # The next press takes the setting as it stands.
    tool.on_press(mirrored, 10, 44)
    tool.on_move(plain, 20, 48)
    tool.on_release(plain, 20, 48)
    assert field.d[:, 36:, 40:].any()


def test_tiling_alone_leaves_the_stroke_under_the_pointer_only():
    fields = []
    for symmetry in (Symmetry(), Symmetry(tile_horizontal=True, tile_vertical=True)):
        doc, tool = _symmetric_doc(64, H, PixelKind.INDEX8), make_tool()
        ctx, _said = _mirrored_context(doc, symmetry)
        push(tool, ctx, (2, 20), (12, 24))
        fields.append(tool._session.field.d.copy())
    assert fields[0].any()
    np.testing.assert_array_equal(fields[0], fields[1])


def test_copies_far_apart_are_rendered_apart():
    """One rect per copy. A single rect spanning them would resample, note
    and repaint everything in between on every dab."""
    side = 256
    doc, tool = _symmetric_doc(side, HV, PixelKind.INDEX8), make_tool(size=21)
    ctx, said = _mirrored_context(doc, HV)
    tool.set_option(MODE_OPTION, PUSH)
    tool.on_press(ctx, 30, 40)
    tool.on_move(ctx, 36, 44)
    tool.on_release(ctx, 36, 44)

    assert len(said.rects) == 4
    assert all(rect.w < 40 and rect.h < 40 for rect in said.rects)
    corners = {(rect.x < side // 2, rect.y < side // 2) for rect in said.rects}
    assert len(corners) == 4


def test_copies_that_meet_on_the_line_are_rendered_once():
    doc, tool = _symmetric_doc(64, H, PixelKind.INDEX8), make_tool(size=21)
    ctx, said = _mirrored_context(doc, H)
    hold(tool, ctx, BLOAT, (30, 30), ticks=1)
    assert said.rects and len(said.rects) == 2  # the press dab, then one tick
    assert all(rect.x < 32 < rect.right for rect in said.rects)


def test_a_step_back_takes_every_copy_of_the_stroke():
    doc, tool = _symmetric_doc(64, HV, PixelKind.INDEX8), make_tool(size=15)
    ctx, _said = _mirrored_context(doc, HV)
    before = doc.layers[0].pixels.copy()
    push(tool, ctx, (10, 12), (18, 16))
    after = doc.layers[0].pixels.copy()
    assert (after[40:, 40:] != before[40:, 40:]).any()

    assert tool.undo_step(ctx)
    assert not tool._session.field.d.any()
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert tool.redo_step(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_each_copy_is_held_by_the_selection_where_it_lands():
    """The selection is not mirrored: a copy landing outside it moves nothing."""
    doc, tool = _symmetric_doc(64, H, PixelKind.INDEX8), make_tool(size=15)
    doc.selection = Selection.from_rect(Rect(0, 0, 32, 64))
    ctx, _said = _mirrored_context(doc, H)
    before = doc.layers[0].pixels.copy()
    push(tool, ctx, (10, 20), (20, 24))

    after = doc.layers[0].pixels
    assert (after[:, :32] != before[:, :32]).any()
    np.testing.assert_array_equal(after[:, 32:], before[:, 32:])
    assert not tool._session.field.d[:, :, 32:].any()


def test_the_outline_follows_mirror_and_not_tiling():
    assert LiquifyTool.footprint_follows_symmetry is True
    assert LiquifyTool.footprint_follows_tiling is False
