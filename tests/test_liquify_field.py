"""The Liquify displacement field: exact where it must be, smooth where it writes."""

import math

import numpy as np
import pytest

from daubed.core import liquify
from daubed.core.edges import EdgeBehaviour
from daubed.core.geometry import Rect, Size
from daubed.core.liquify import (
    BLOAT,
    MODES,
    PUCKER,
    PUSH,
    RESTORE,
    TWIRL_LEFT,
    TWIRL_RIGHT,
    FieldSteps,
    LiquifyField,
    cell_for,
    falloff,
)
from daubed.core.warp import BILINEAR, NEAREST, SUPERSAMPLE, sample_warp

MAP_MODES = (PUSH, TWIRL_RIGHT, TWIRL_LEFT, PUCKER, BLOAT)


def _rgba(rng, h, w):
    source = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    source[: h // 4, :, 3] = 0  # hidden RGB under alpha 0 must survive too
    return source


def _labelled(h, w):
    """Opaque RGBA whose every pixel names its own column and row."""
    source = np.zeros((h, w, 4), dtype=np.uint8)
    source[..., 0] = np.arange(w)[None, :]
    source[..., 1] = np.arange(h)[:, None]
    source[..., 3] = 255
    return source


def _rough(rng, field, amplitude=3.0):
    field.d[:] = rng.uniform(-amplitude, amplitude, field.d.shape).astype(np.float32)


def _node_t2(field, centre, radius):
    px = (np.arange(field.w) * field.cell + 0.5)[None, :]
    py = (np.arange(field.h) * field.cell + 0.5)[:, None]
    return ((px - centre[0]) ** 2 + (py - centre[1]) ** 2) / radius**2


def _amplitude(mode, radius, rate, delta, start):
    """The furthest one full-strength dab can move a node, in pixels."""
    if mode == PUSH:
        return math.hypot(*delta)
    if mode == RESTORE:
        return start * rate
    return radius * rate


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


def test_the_cell_is_one_up_to_2048_square_and_a_power_of_two_past_it():
    assert cell_for(Size(2048, 2048)) == 1
    assert cell_for(Size(2100, 2100)) == 2
    assert cell_for(Size(4096, 4096)) == 2
    assert cell_for(Size(5000, 5000)) == 4
    assert cell_for(Size(1, 1)) == 1


@pytest.mark.parametrize("cell", [1, 2, 4, 8])
@pytest.mark.parametrize("extent", [1, 2, 7, 8, 9, 33])
def test_every_pixel_centre_lies_within_the_node_grid(cell, extent):
    field = LiquifyField(Size(extent, 3), cell)
    last_node = (field.w - 1) * cell
    assert last_node >= extent - 1
    assert field.w == 1 or (field.w - 2) * cell < extent - 1  # and no spare node


# ---------------------------------------------------------------------------
# A zero field is the image
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell", [1, 2, 4])
@pytest.mark.parametrize("sampling", [NEAREST, BILINEAR])
def test_a_zero_field_returns_the_source_byte_for_byte(cell, sampling):
    rng = np.random.default_rng(426)
    rgba = _rgba(rng, 37, 53)
    indexed = rng.integers(0, 256, (37, 53), dtype=np.uint8)
    field = LiquifyField(Size(53, 37), cell)
    whole = Rect(0, 0, 53, 37)

    for source in (rgba, indexed):
        out = sample_warp(source, whole, field.mapper(), sampling=sampling,
                          edge=EdgeBehaviour.TRANSPARENT, clear_index=5)
        assert np.array_equal(out, source)

    # Through a crop too, with the map made local to it.
    crop = Rect(9, 6, 30, 20)
    out = sample_warp(rgba[crop.slices()], crop, field.mapper((crop.x, crop.y)),
                      sampling=sampling)
    assert np.array_equal(out, rgba[crop.slices()])


def test_a_crop_local_map_reads_the_same_pixels_as_the_whole_source():
    rng = np.random.default_rng(7)
    source = _rgba(rng, 64, 64)
    for cell in (1, 2):
        field = LiquifyField(Size(64, 64), cell)
        field.dab((32.5, 32.5), 12, PUSH, 1.0, delta=(5.0, -3.0))
        rect = Rect(20, 20, 24, 24)
        crop = Rect(10, 10, 44, 44)  # holds every read: the push is under 6 px
        for sampling in (NEAREST, BILINEAR, SUPERSAMPLE):
            whole = sample_warp(source, rect, field.mapper(), sampling=sampling)
            local = sample_warp(source[crop.slices()], rect,
                                field.mapper((crop.x, crop.y)), sampling=sampling,
                                origin=(crop.x, crop.y))
            assert np.array_equal(whole, local)


# ---------------------------------------------------------------------------
# Push
# ---------------------------------------------------------------------------


def test_a_full_push_shows_at_its_centre_the_pixel_behind_the_motion():
    source = _labelled(96, 96)
    field = LiquifyField(Size(96, 96))
    centre, radius = (48.5, 48.5), 20
    box = field.dab(centre, radius, PUSH, 1.0, delta=(6.0, 0.0))
    assert box is not None
    out = sample_warp(source, Rect(0, 0, 96, 96), field.mapper(), sampling=NEAREST)

    assert tuple(out[48, 48]) == tuple(source[48, 42])
    outside = _node_t2(field, centre, radius) >= 1.0
    assert np.array_equal(out[outside], source[outside])
    assert not np.array_equal(out, source)


# ---------------------------------------------------------------------------
# No tear
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell", [1, 2])
@pytest.mark.parametrize("hardness", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("mode", MODES)
def test_a_dab_fades_to_nothing_at_its_rim(mode, hardness, cell):
    size = Size(160, 160)
    centre, radius, rate, delta, start = (80.5, 78.5), 40.0, 0.5, (6.0, -2.0), 3.0
    amplitude = _amplitude(mode, radius, rate, delta, start)
    field = LiquifyField(size, cell)
    if mode == RESTORE:
        field.d[:] = np.float32(start / math.sqrt(2))
    before = field.d.copy()

    box = field.dab(centre, radius, mode, 1.0, delta=delta, hardness=hardness, rate=rate)
    assert box is not None
    moved = np.hypot(*(field.d.astype(np.float64) - before))
    t = np.sqrt(_node_t2(field, centre, radius))

    assert moved.max() > 0.2 * amplitude  # the dab did something
    assert np.array_equal(field.d[:, t >= 1.0], before[:, t >= 1.0])
    # The last ring of nodes inside the rim has all but arrived at zero.
    ring = (t >= 1.0 - cell / radius) & (t < 1.0)
    assert ring.any()
    assert moved[ring].max() <= (4 * cell / radius) ** 2 * amplitude + 1e-6
    # And no two neighbours are further apart than the falloff's slope allows.
    slope = 3.5 * cell / radius * amplitude + 1e-6
    for axis in (1, 2):
        assert np.abs(np.diff(field.d - before, axis=axis)).max() <= slope


def test_the_falloff_is_one_at_the_centre_and_zero_from_the_rim_out():
    for hardness in (0.0, 0.3, 1.0):
        assert falloff(0.0, hardness) == 1.0
        assert falloff(1.0, hardness) == 0.0
        assert falloff(4.0, hardness) == 0.0
    t2 = np.linspace(0, 1, 50)
    assert (np.diff(falloff(t2, 0.0)) < 0).all()
    assert (falloff(t2, 1.0) >= falloff(t2, 0.0)).all()


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------

#: Measured over this exact pair of dabs: composing through `d(q)` leaves
#: 0.0101 px, reading `d` at the node being written instead leaves 3.37 px.
#: (At one nominal tick's turn the two are 0.0013 and 0.094, too close to a
#: loose bound to tell apart, which is why the turn here is a large one.)
TWIRL_ROUND_TRIP_RESIDUAL = 0.05


def test_a_twirl_and_its_opposite_cancel_to_interpolation_error():
    field = LiquifyField(Size(128, 128))
    centre, radius, rate = (64.5, 64.5), 40.0, 0.6
    field.dab(centre, radius, TWIRL_RIGHT, 1.0, rate=rate)
    assert np.abs(field.d).max() > 5.0
    field.dab(centre, radius, TWIRL_LEFT, 1.0, rate=rate)
    assert np.abs(field.d).max() < TWIRL_ROUND_TRIP_RESIDUAL


def _scalar_read(before, gx, gy):
    h, w = before.shape[1:]
    gx, gy = min(max(gx, 0.0), w - 1.0), min(max(gy, 0.0), h - 1.0)
    i, j = int(math.floor(gx)), int(math.floor(gy))
    i1, j1 = min(i + 1, w - 1), min(j + 1, h - 1)
    fx, fy = gx - i, gy - j
    top = before[:, j, i] * (1 - fx) + before[:, j, i1] * fx
    bottom = before[:, j1, i] * (1 - fx) + before[:, j1, i1] * fx
    return top * (1 - fy) + bottom * fy


def _scalar_dab(before, cell, centre, radius, mode, strength, delta, hardness, rate):
    """One dab, node by node, every read taken from the explicit `before`."""
    before = before.astype(np.float64)
    out = before.copy()
    cx, cy = centre
    for j in range(before.shape[1]):
        for i in range(before.shape[2]):
            px, py = i * cell + 0.5, j * cell + 0.5
            dx, dy = px - cx, py - cy
            t2 = (dx * dx + dy * dy) / radius**2
            if t2 >= 1.0:
                continue
            soft, hard = (1 - t2) ** 3, (1 - t2 * t2) ** 2
            k = strength * (soft + (hard - soft) * hardness)
            if mode == PUSH:
                qx, qy = px - k * delta[0], py - k * delta[1]
            elif mode in (TWIRL_RIGHT, TWIRL_LEFT):
                a = k * rate * (-1 if mode == TWIRL_RIGHT else 1)
                qx = cx + dx * math.cos(a) - dy * math.sin(a)
                qy = cy + dx * math.sin(a) + dy * math.cos(a)
            else:
                scale = 1 + k * rate * (1 if mode == PUCKER else -1)
                qx, qy = cx + dx * scale, cy + dy * scale
            old = _scalar_read(before, (qx - 0.5) / cell, (qy - 0.5) / cell)
            out[:, j, i] = (qx + old[0] - px, qy + old[1] - py)
    return out


@pytest.mark.parametrize("cell", [1, 2])
@pytest.mark.parametrize("mode", MAP_MODES)
def test_a_dab_reads_the_field_as_it_was_before_the_dab(mode, cell):
    rng = np.random.default_rng(11)
    field = LiquifyField(Size(48 * cell, 40 * cell), cell)
    _rough(rng, field)
    before = field.d.copy()
    centre, radius = (22.3 * cell, 19.1 * cell), 13.0 * cell
    delta, rate = (2.5 * cell, 6.0 * cell), 0.4

    field.dab(centre, radius, mode, 0.8, delta=delta, hardness=0.3, rate=rate)
    expected = _scalar_dab(before, cell, centre, radius, mode, 0.8, delta, 0.3, rate)

    assert not np.array_equal(field.d, before)
    assert np.abs(field.d - expected).max() < 1e-4


# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------


def test_restore_reaches_exactly_zero_and_the_image_reads_back_untouched():
    rng = np.random.default_rng(3)
    source = _rgba(rng, 96, 96)
    field = LiquifyField(Size(96, 96))
    field.dab((48.5, 48.5), 10, PUSH, 1.0, delta=(6.0, 4.0))
    field.dab((50.5, 47.5), 12, TWIRL_RIGHT, 1.0, rate=0.5)
    assert np.abs(field.d).max() > 4.0

    for _ in range(100):
        field.dab((48.5, 48.5), 45, RESTORE, 1.0)

    assert not field.d.any()
    out = sample_warp(source, Rect(0, 0, 96, 96), field.mapper(), sampling=BILINEAR)
    assert np.array_equal(out, source)


def test_restore_scales_toward_zero_without_reading_elsewhere():
    field = LiquifyField(Size(64, 64))
    field.d[0], field.d[1] = 4.0, -2.0
    field.dab((32.5, 32.5), 20, RESTORE, 1.0, rate=0.25)
    # The centre node sits at the centre exactly, so its weight is 1.
    assert field.d[:, 32, 32] == pytest.approx((3.0, -1.5))
    assert np.abs(field.d[0]).max() == 4.0 and field.d[0].min() >= 3.0


# ---------------------------------------------------------------------------
# Weight
# ---------------------------------------------------------------------------


def test_a_weight_scales_the_dab_node_by_node():
    def dabbed(weight):
        field = LiquifyField(Size(64, 64))
        box = field.dab((32.5, 32.5), 16, PUSH, 1.0, delta=(5.0, 2.0), weight=weight)
        return field, box

    full, box = dabbed(None)
    asked = []

    def half(node_box):
        asked.append(node_box)
        i0, j0, i1, j1 = node_box
        return np.full((j1 - j0 + 1, i1 - i0 + 1), 0.5)

    halved, _ = dabbed(half)
    assert asked == [box]
    assert np.array_equal(halved.d, full.d * np.float32(0.5))
    assert np.array_equal(dabbed(lambda node_box: None)[0].d, full.d)


def test_a_zero_weight_leaves_a_node_untouched():
    rng = np.random.default_rng(5)
    field = LiquifyField(Size(64, 64))
    _rough(rng, field)
    before = field.d.copy()

    def left_half_held(node_box):
        i0, j0, i1, j1 = node_box
        columns = np.arange(i0, i1 + 1)[None, :] >= 32
        return np.broadcast_to(columns, (j1 - j0 + 1, i1 - i0 + 1)).astype(np.float64)

    for mode in MODES:
        field.dab((32.5, 32.5), 16, mode, 1.0, delta=(5.0, 2.0), weight=left_half_held)
    assert np.array_equal(field.d[:, :, :32], before[:, :, :32])
    assert not np.array_equal(field.d[:, :, 32:], before[:, :, 32:])

    nothing = LiquifyField(Size(64, 64))
    assert nothing.dab((32.5, 32.5), 16, PUSH, 1.0, delta=(5.0, 0.0),
                       weight=lambda node_box: np.zeros((31, 31))) is None


# ---------------------------------------------------------------------------
# Off the grid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell", [1, 4])
def test_a_dab_off_the_grid_is_clipped_or_nothing_and_never_raises(cell):
    field = LiquifyField(Size(80, 60), cell)
    for mode in MODES:
        assert field.dab((-500.0, 30.0), 20, mode, 1.0, delta=(3.0, 0.0)) is None
        assert field.dab((40.0, 1e12), 20, mode, 1.0, delta=(3.0, 0.0)) is None
    assert not field.d.any()

    box = field.dab((-4.0, 70.0), 20, PUSH, 1.0, delta=(3.0, 3.0))
    assert box is not None
    i0, j0, i1, j1 = box
    assert i0 == 0 and j1 == field.h - 1 and 0 <= j0 and i1 < field.w
    for mode in MAP_MODES:  # reads past every edge clamp, they do not raise
        for centre in ((0.5, 0.5), (79.5, 59.5), (79.5, 0.5), (0.5, 59.5)):
            field.dab(centre, 30, mode, 1.0, delta=(25.0, -25.0), rate=0.8)
    assert np.isfinite(field.d).all()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_non_finite_dab_is_refused(bad):
    field = LiquifyField(Size(32, 32))
    with pytest.raises(ValueError):
        field.dab((bad, 16.0), 8, PUSH, 1.0, delta=(1.0, 0.0))
    with pytest.raises(ValueError):
        field.dab((16.0, 16.0), bad, PUSH, 1.0, delta=(1.0, 0.0))
    with pytest.raises(ValueError):
        field.dab((16.0, 16.0), 8, PUSH, 1.0, delta=(bad, 0.0))
    with pytest.raises(ValueError):
        field.dab((16.0, 16.0), 8, "smear", 1.0)
    assert not field.d.any()


# ---------------------------------------------------------------------------
# Which pixels a node box can change
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell", [1, 2, 4])
def test_the_pixel_rect_is_exactly_the_reach_of_its_nodes(cell):
    source = _labelled(40, 40)
    whole = Rect(0, 0, 40, 40)
    for box in ((3, 4, 3, 4), (0, 0, 1, 0), (2, 3, 5, 6)):
        field = LiquifyField(Size(40, 40), cell)
        i0, j0, i1, j1 = box
        field.d[:, j0 : j1 + 1, i0 : i1 + 1] = 9.0
        out = sample_warp(source, whole, field.mapper(), sampling=BILINEAR,
                          edge=EdgeBehaviour.TRANSPARENT)
        changed = (out != source).any(axis=-1)
        rect = field.pixel_rect(box)
        inside = np.zeros_like(changed)
        inside[rect.slices()] = True
        assert not (changed & ~inside).any()
        # Tight: the rect's own border rows and columns hold changed pixels.
        window = changed[rect.slices()]
        assert window[0].any() and window[-1].any()
        assert window[:, 0].any() and window[:, -1].any()


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def _stroke(field, steps, points, radius=10, mode=PUSH):
    steps.begin()
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        field.dab((x0, y0), radius, mode, 1.0, delta=(x1 - x0, y1 - y0))
    return steps.close()


def test_stepping_back_and_forward_restores_the_field_exactly():
    field = LiquifyField(Size(200, 200))
    steps = FieldSteps(field)
    states = [field.d.copy()]
    for row in (40.5, 90.5, 150.5):
        assert _stroke(field, steps, [(30.5 + 4 * n, row) for n in range(30)]) is not None
        states.append(field.d.copy())
    assert not steps.is_open and field.before_write is None

    for expected in (states[2], states[1]):
        rects = steps.undo()
        assert rects and np.array_equal(field.d, expected)
    assert steps.can_undo and steps.can_redo
    for expected in (states[2], states[3]):
        assert steps.redo() and np.array_equal(field.d, expected)
    assert steps.redo() is None and not steps.can_redo

    # Swapping one record twice is the identity.
    assert steps.undo()
    step = steps._redo[-1]
    steps.swap(step)
    steps.swap(step)
    assert np.array_equal(field.d, states[2])


def test_a_step_covers_every_pixel_its_stroke_changed():
    source = _labelled(200, 200)
    whole = Rect(0, 0, 200, 200)
    for cell in (1, 4):
        field = LiquifyField(Size(200, 200), cell)
        steps = FieldSteps(field, tile=8)
        before = sample_warp(source, whole, field.mapper(), sampling=NEAREST)
        _stroke(field, steps, [(30.5 + 5 * n, 60.5 + 3 * n) for n in range(20)])
        after = sample_warp(source, whole, field.mapper(), sampling=NEAREST)
        covered = np.zeros((200, 200), dtype=bool)
        for rect in steps.undo():
            covered[rect.slices()] = True
        changed = (before != after).any(axis=-1)
        assert changed.any() and not (changed & ~covered).any()
        assert not covered.all()  # and it is not simply the whole layer


def test_a_new_stroke_drops_the_redo_and_an_empty_one_does_not():
    field = LiquifyField(Size(120, 120))
    steps = FieldSteps(field)
    _stroke(field, steps, [(20.5, 20.5), (30.5, 20.5)])
    _stroke(field, steps, [(60.5, 60.5), (70.5, 60.5)])
    steps.undo()

    steps.begin()
    assert field.dab((-90.0, -90.0), 10, PUSH, 1.0, delta=(4.0, 0.0)) is None
    assert steps.close() is None
    assert steps.can_redo

    _stroke(field, steps, [(90.5, 90.5), (100.5, 90.5)])
    assert not steps.can_redo and steps.redo() is None

    with pytest.raises(RuntimeError):
        steps.touch((0, 0, 1, 1))
    steps.begin()
    with pytest.raises(RuntimeError):
        steps.undo()
    steps.close()


def test_a_diagonal_stroke_stores_only_the_tiles_it_touched():
    field = LiquifyField(Size(2048, 2048))
    steps = FieldSteps(field)
    points = [(8.5 + 8 * n, 8.5 + 8 * n) for n in range(254)]
    step = _stroke(field, steps, points, radius=32.5)
    whole_field_tiles = (2048 // liquify.STEP_TILE) ** 2
    assert 32 <= len(step.tiles) < whole_field_tiles // 8
    assert step.nbytes == steps.nbytes < 16 * 1024 * 1024


def test_the_budget_drops_the_oldest_step_and_never_the_newest():
    field = LiquifyField(Size(256, 256))
    one_tile = 2 * 64 * 64 * 4
    steps = FieldSteps(field, budget=2 * one_tile)
    states = [field.d.copy()]
    for n in range(4):  # each stroke stays inside one 64-node tile
        _stroke(field, steps, [(20.5, 20.5 + n), (26.5, 20.5 + n)], radius=6)
        states.append(field.d.copy())
        assert steps.dropped == (n >= 2)

    assert steps.nbytes == 2 * one_tile
    assert steps.undo() and np.array_equal(field.d, states[3])
    assert steps.undo() and np.array_equal(field.d, states[2])
    assert steps.undo() is None and not steps.can_undo

    # One stroke larger than the whole budget is still kept.
    tight = FieldSteps(field, budget=1)
    _stroke(field, tight, [(20.5, 20.5), (200.5, 200.5)], radius=30)
    assert tight.can_undo and not tight.dropped
