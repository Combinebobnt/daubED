"""The windowed-kernel seam: `read_window`'s four edge behaviours,
`apply_kernel`'s contract, and the seam's two positive controls:
a tiled kernel's output is bit-identical to the same kernel run untiled, and
a selection reads real neighbour pixels outside its own bounds while writing
only inside it.

Qt-free, like the rest of `daubed.ops`: every test here builds a plain
`Document` and drives `apply_kernel` directly, never a window.
"""

from __future__ import annotations

import threading
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.flatten import flatten_indices, flatten_rgba
from daubed.core.geometry import Rect
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.layer import Layer
from daubed.core.preview import WindowPreview, previewed_indices, previewed_window
from daubed.core.progress import Cancelled, RecordingProgress
from daubed.core.selection import Selection
from daubed.ops import kernel as kernel_module
from daubed.ops.kernel import (
    EdgeBehaviour,
    apply_kernel,
    kernel_preview,
    kernel_window,
    read_window,
    separable,
    tiled,
    unplaced,
)
from tests.ops_fixtures import (
    assert_blended_through,
    indexed_doc,
    multi_layer_rgba_doc,
    opaque_rgba_doc,
    rgba_doc,
)
from tests.separable_reference import allocating_separable, spy_strips

# ----------------------------------------------------------------------
# read_window: one edge behaviour at a time, on a tiny array whose values
# make each remap distinguishable at a glance.
# ----------------------------------------------------------------------


def _ramp(size: int = 4) -> np.ndarray:
    return np.arange(size, dtype=np.uint8).reshape(1, size, 1)


def test_read_window_clamp_repeats_the_edge_pixel():
    array = _ramp(4)  # [0, 1, 2, 3]
    window = read_window(array, Rect(-2, 0, 8, 1), EdgeBehaviour.CLAMP)
    np.testing.assert_array_equal(window[0, :, 0], [0, 0, 0, 1, 2, 3, 3, 3])


def test_read_window_wrap_reads_the_opposite_edge():
    array = _ramp(4)
    window = read_window(array, Rect(-2, 0, 8, 1), EdgeBehaviour.WRAP)
    np.testing.assert_array_equal(window[0, :, 0], [2, 3, 0, 1, 2, 3, 0, 1])


def test_read_window_mirror_reflects_without_repeating_the_edge_pixel():
    array = _ramp(4)
    window = read_window(array, Rect(-3, 0, 10, 1), EdgeBehaviour.MIRROR)
    # Period 2*(4-1)=6, so the sequence starting three pixels left of the
    # array folds as 3, 2, 1, 0, 1, 2, 3, 2, 1, 0: index 0 is never repeated.
    np.testing.assert_array_equal(window[0, :, 0], [3, 2, 1, 0, 1, 2, 3, 2, 1, 0])


def test_read_window_transparent_reads_zero_past_the_edge():
    array = _ramp(4)
    window = read_window(array, Rect(-2, 0, 8, 1), EdgeBehaviour.TRANSPARENT)
    np.testing.assert_array_equal(window[0, :, 0], [0, 0, 0, 1, 2, 3, 0, 0])


def test_read_window_mirror_on_a_one_pixel_wide_axis_does_not_divide_by_zero():
    array = np.full((1, 1, 1), 5, dtype=np.uint8)
    window = read_window(array, Rect(-3, 0, 5, 1), EdgeBehaviour.MIRROR)
    np.testing.assert_array_equal(window[0, :, 0], [5, 5, 5, 5, 5])


def test_read_window_on_indexed_channel_shape_round_trips_through_apply_kernel():
    """`read_window` is exercised through `apply_kernel` on a genuinely
    2-D-pixel (indexed) layer elsewhere in this file; this is the direct
    unit check that a (h, w, 1) array behaves the same as any other channel
    count."""
    array = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
    window = read_window(array, Rect(0, 0, 3, 2), EdgeBehaviour.CLAMP)
    np.testing.assert_array_equal(window, array)


# ----------------------------------------------------------------------
# apply_kernel: contract (touch-before-record, unchanged is unrecorded,
# a misbehaving kernel is rejected rather than silently reshaped or cast)
# ----------------------------------------------------------------------


def _identity_kernel(array: np.ndarray) -> np.ndarray:
    return array


def test_apply_kernel_records_exactly_one_snapshot_with_touch_before_record():
    doc = rgba_doc()
    layer = doc.layers[0]
    revision_before = layer.revision
    changed = apply_kernel(
        doc,
        unplaced(separable([1, 2, 1])),
        radius=1,
        edge=EdgeBehaviour.CLAMP,
        description="Test Blur",
    )
    assert changed is True
    # touch() bumped the revision exactly once, before the item was pushed.
    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Test Blur"


def test_apply_kernel_on_an_identity_kernel_changes_nothing_and_records_nothing():
    doc = indexed_doc()
    pixels_before = doc.layers[0].pixels.copy()
    changed = apply_kernel(
        doc,
        unplaced(_identity_kernel),
        radius=2,
        edge=EdgeBehaviour.CLAMP,
        description="No-op",
    )
    assert changed is False
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels_before)
    assert doc.history.undo_items() == ()


def test_apply_kernel_rejects_a_kernel_that_changes_shape():
    doc = rgba_doc()

    def _bad(array: np.ndarray) -> np.ndarray:
        return array[:, :-1]

    with pytest.raises(ValueError, match="shape"):
        apply_kernel(
            doc, unplaced(_bad), radius=1, edge=EdgeBehaviour.CLAMP, description="Bad"
        )


def test_apply_kernel_rejects_a_kernel_that_changes_dtype():
    doc = rgba_doc()

    def _bad(array: np.ndarray) -> np.ndarray:
        return array.astype(np.float32)

    with pytest.raises(ValueError, match="dtype"):
        apply_kernel(
            doc, unplaced(_bad), radius=1, edge=EdgeBehaviour.CLAMP, description="Bad"
        )


def test_apply_kernel_on_an_indexed_document_writes_through_the_channel_view():
    """`indexed_doc`'s transparent index is 4, not 0 (`ops_fixtures.py`), so a
    kernel that happened to zero everything instead of writing its real
    result would read as index 0 painted over the document, not as a no-op."""
    doc = indexed_doc()
    changed = apply_kernel(
        doc,
        unplaced(_identity_kernel),
        radius=1,
        edge=EdgeBehaviour.CLAMP,
        description="Identity",
    )
    assert changed is False  # identity really is a no-op, the control this asserts
    assert doc.layers[0].pixels.ndim == 2  # unreshaped: the (h, w, 1) view was transient


# ----------------------------------------------------------------------
# Control: a tiled kernel's output is bit-identical to the same kernel run
# untiled.
#
# Verified by reverting `tiled`'s halo growth (`read_rect =
# tile_rect.expanded(radius)` back to `read_rect = tile_rect`) and watching
# this test fail: an array with a ragged final tile on both axes and
# non-uniform data, run through a kernel whose reach exceeds one tile's
# width, so a dropped halo shows up as a real pixel difference rather than
# by luck.
# ----------------------------------------------------------------------


def _whole_array_rect(array: np.ndarray) -> Rect:
    """The document rect a standalone test array stands in for, origin at 0, 0.

    `tiled`'s wrapped kernel requires this rect rather than assuming it,
    because assuming it is correct here and wrong for every tile of a real
    document, where the rect is what tells a kernel where on the canvas its
    window sits.
    """
    return Rect(0, 0, array.shape[1], array.shape[0])


def _box_average(width: int):
    return separable([1.0] * width)


def test_tiled_output_is_bit_identical_to_untiled():
    rng = np.random.default_rng(11)
    array = rng.integers(0, 256, size=(14, 20, 4), dtype=np.uint8)
    kernel = _box_average(5)  # radius 2, reaches well past an 8-pixel tile
    edge = EdgeBehaviour.CLAMP

    direct = kernel(array)
    via_tiles = tiled(unplaced(kernel), radius=2, edge=edge, tile=8)(
        array, _whole_array_rect(array)
    )

    np.testing.assert_array_equal(via_tiles, direct)


def test_tiled_is_bit_identical_to_untiled_on_an_indexed_shaped_channel_too():
    """`separable`'s own boundary handling is fixed at CLAMP (its docstring
    states this), so `edge` here has to be CLAMP too for the identity to
    hold: a mismatched `edge` is a real precondition of this control, not
    something `tiled` can paper over."""
    rng = np.random.default_rng(13)
    array = rng.integers(0, 8, size=(11, 17, 1), dtype=np.uint8)
    kernel = _box_average(3)
    edge = EdgeBehaviour.CLAMP

    direct = kernel(array)
    via_tiles = tiled(unplaced(kernel), radius=1, edge=edge, tile=6)(
        array, _whole_array_rect(array)
    )

    np.testing.assert_array_equal(via_tiles, direct)


# ----------------------------------------------------------------------
# Controls: threading `tiled` changes the schedule and nothing else.
#
# Each was verified by reverting the code it guards and watching it turn red:
# the halo growth (`read_rect = tile_rect`), the crop that discards the halo
# again (`inset = Rect(0, 0, tile_rect.w, tile_rect.h)`, which keeps the shapes
# valid so the failure is a pixel difference rather than a broadcast error),
# `pool.map` (iterating `pool.submit` results and discarding them), the
# single-tile guard (removed), the call-time resolution of `workers=None`
# (hoisted out of `_tiled_kernel` into `tiled`'s own body), and the worker cap
# (a bare `8` returned from `_default_workers`).
# ----------------------------------------------------------------------


def _ragged_array(seed: int = 17) -> np.ndarray:
    """14x20 at `tile=8` is 8+6 rows by 8+8+4 columns, so the final tile is
    ragged on *both* axes: a geometry bug confined to a short tile has
    somewhere to show itself."""
    return np.random.default_rng(seed).integers(0, 256, size=(14, 20, 4), dtype=np.uint8)


def _normalised_box(width: int):
    """A box average whose weights sum to one, unlike `_box_average`'s.

    Measured on the array above: unnormalised weights multiply a uint8 by
    `width ** 2` and every one of the 1120 cells saturates to 255, so the
    output is a *constant* array and a tile written at the wrong offset still
    compares equal. Normalised weights keep 105 distinct values, which is what
    makes a misplaced tile visible as a pixel difference rather than only as a
    shape error.
    """
    return separable([1.0 / width] * width)


@pytest.mark.parametrize("workers", [1, 4, 8, None])
def test_tiled_is_bit_identical_to_untiled_at_every_worker_count(workers):
    """`None` is the cap case, whatever `_default_workers()` resolves to on
    the machine running this."""
    array = _ragged_array()
    kernel = _normalised_box(5)  # radius 2, so every interior tile edge needs its halo

    direct = kernel(array)
    via_tiles = tiled(
        unplaced(kernel), radius=2, edge=EdgeBehaviour.CLAMP, tile=8, workers=workers
    )(array, _whole_array_rect(array))

    np.testing.assert_array_equal(via_tiles, direct)


@pytest.mark.parametrize("reporting", [False, True])
def test_a_kernel_error_raised_inside_a_worker_reaches_the_caller(reporting):
    """Both calling paths must read worker outcomes, not just wait for them."""
    array = _ragged_array()
    ran_on_main_thread = set()

    def _bad(window: np.ndarray) -> np.ndarray:
        ran_on_main_thread.add(threading.current_thread() is threading.main_thread())
        return window[:, :-1].copy()

    with pytest.raises(ValueError, match="shape"):
        tiled(unplaced(_bad), radius=2, edge=EdgeBehaviour.CLAMP, tile=8, workers=4,
              progress=RecordingProgress() if reporting else None)(array, _whole_array_rect(array))

    # The error came from a pool thread, not from a tile that ran inline.
    assert ran_on_main_thread == {False}


def _record_pool_construction(monkeypatch) -> list[int]:
    """Swap `kernel.ThreadPoolExecutor` for a subclass that notes its
    `max_workers` and then behaves exactly like the real one, so a test can
    assert on construction without giving up a correct threaded result."""
    constructed: list[int] = []

    class _RecordingPool(ThreadPoolExecutor):
        def __init__(self, max_workers=None, **kwargs):
            constructed.append(max_workers)
            super().__init__(max_workers=max_workers, **kwargs)

    monkeypatch.setattr(kernel_module, "ThreadPoolExecutor", _RecordingPool)
    return constructed


def test_a_single_tile_array_runs_inline_with_no_pool_constructed(monkeypatch):
    constructed = _record_pool_construction(monkeypatch)
    array = _ragged_array()
    kernel = _normalised_box(5)

    via_tiles = tiled(
        unplaced(kernel), radius=2, edge=EdgeBehaviour.CLAMP, tile=256, workers=4
    )(array, _whole_array_rect(array))

    np.testing.assert_array_equal(via_tiles, kernel(array))
    assert constructed == []


def test_a_multi_tile_array_does_construct_a_pool(monkeypatch):
    """The other half of the control above: without this one it would pass
    just as well if `tiled` never built a pool at all."""
    constructed = _record_pool_construction(monkeypatch)
    array = _ragged_array()
    kernel = _normalised_box(5)

    via_tiles = tiled(
        unplaced(kernel), radius=2, edge=EdgeBehaviour.CLAMP, tile=8, workers=4
    )(array, _whole_array_rect(array))

    np.testing.assert_array_equal(via_tiles, kernel(array))
    assert constructed == [4]


def test_workers_none_resolves_the_default_when_the_kernel_runs_not_when_it_is_built(
    monkeypatch,
):
    """Resolving at construction time would put the count out of a test's
    reach, since no `Operation.apply` passes `workers` through and
    monkeypatching `_default_workers` is the only seam left."""
    constructed = _record_pool_construction(monkeypatch)
    kernel = tiled(
        unplaced(_normalised_box(5)), radius=2, edge=EdgeBehaviour.CLAMP, tile=8
    )

    monkeypatch.setattr(kernel_module, "_default_workers", lambda: 3)
    array = _ragged_array()
    kernel(array, _whole_array_rect(array))

    assert constructed == [3]


def test_default_workers_is_a_cap_not_a_literal(monkeypatch):
    """A bare 8 oversubscribes a two-core machine for no gain, so the constant
    is a ceiling applied to what the machine actually offers. conftest
    lowers the cap for the suite, so the shipped 8 is restored here."""
    monkeypatch.setattr(kernel_module, "_MAX_WORKERS", 8)
    affinity = "sched_getaffinity"  # absent off Linux, so set it rather than replace it
    monkeypatch.setattr(kernel_module.os, affinity, lambda _pid: set(range(2)), raising=False)
    assert kernel_module._default_workers() == 2

    monkeypatch.setattr(kernel_module.os, affinity, lambda _pid: set(range(32)), raising=False)
    assert kernel_module._default_workers() == 8


def test_default_workers_falls_back_to_cpu_count_off_linux(monkeypatch):
    """`os.sched_getaffinity` is Linux-only, and the fallback branch is
    unreachable on the machine this suite normally runs on."""
    monkeypatch.setattr(kernel_module, "_MAX_WORKERS", 8)
    monkeypatch.delattr(kernel_module.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(kernel_module.os, "cpu_count", lambda: 3)
    assert kernel_module._default_workers() == 3

    monkeypatch.setattr(kernel_module.os, "cpu_count", lambda: None)
    assert kernel_module._default_workers() == 1


# ----------------------------------------------------------------------
# Controls: the placed contract carries document coordinates.
#
# Each was verified by reverting the code it guards and watching it turn red:
# `apply_kernel`'s `kernel(window, read_rect)` (handing `Rect(0, 0, window_w,
# window_h)` instead), the tile rect's document offset (dropping `rect.x` and
# `rect.y`), the tile rect's halo (dropping `.expanded(radius)`), and
# `unplaced`'s discarded rect (cropping the array to it instead).
#
# None of those reverts changes a pixel, which is why these controls assert on
# the rects a kernel was handed rather than on output: a misplaced rect has no
# pixel signature until an effect actually reads one.
# ----------------------------------------------------------------------


def test_apply_kernel_hands_the_kernel_the_read_rect_in_document_coordinates():
    """The rect is the selection's bounds clipped to the document and grown by
    `radius`, in the document's own coordinates rather than the window's own
    `(0, 0)`. A selection away from the origin is what tells the two apart."""
    doc = rgba_doc(w=10, h=8)
    interior = Rect(3, 3, 3, 2)
    doc.selection = Selection.from_rect(interior)
    seen: list[tuple[Rect, tuple[int, ...]]] = []

    def _record(window: np.ndarray, rect: Rect) -> np.ndarray:
        seen.append((rect, window.shape))
        return window

    apply_kernel(doc, _record, radius=1, edge=EdgeBehaviour.CLAMP, description="Record")

    assert [rect for rect, _ in seen] == [interior.expanded(1)] == [Rect(2, 2, 5, 4)]
    # And it describes the window actually handed over, halo included.
    assert [shape[:2] for _, shape in seen] == [(4, 5)]


def test_tiled_hands_each_tile_its_absolute_document_rect():
    """Both halos compose: the tile's own offset inside the window `tiled` was
    handed, then that tile's own halo. `_ragged_array` at `tile=8` is three
    columns by two rows with a short tile on each axis, so a rect built from
    the wrong origin, or without its halo, cannot match by coincidence."""
    array = _ragged_array()  # 14 rows by 20 columns
    window_rect = Rect(100, 50, 20, 14)  # away from the origin on both axes
    seen: list[tuple[Rect, tuple[int, ...]]] = []

    def _record(window: np.ndarray, rect: Rect) -> np.ndarray:
        seen.append((rect, window.shape))
        return window

    tiled(_record, radius=2, edge=EdgeBehaviour.CLAMP, tile=8, workers=1)(
        array, window_rect
    )

    assert sorted((rect.x, rect.y, rect.w, rect.h) for rect, _ in seen) == [
        (98, 48, 12, 12),
        (98, 56, 12, 10),
        (106, 48, 12, 12),
        (106, 56, 12, 10),
        (114, 48, 8, 12),
        (114, 56, 8, 10),
    ]
    assert all(shape[:2] == (rect.h, rect.w) for rect, shape in seen)


@pytest.mark.parametrize("workers", [1, 2])
def test_tiled_reports_each_completed_tile_on_the_calling_thread(workers):
    caller = threading.get_ident()
    reports = []
    completed = []

    def change(window, rect):
        completed.append(rect)
        return window + 1

    class Progress:
        def report(self, done, total):
            assert threading.get_ident() == caller
            assert (not completed) if done == 0 else len(completed) >= done
            reports.append((done, total))

    pixels = np.zeros((1, 6, 1), dtype=np.uint8)
    render = tiled(change, radius=0, edge=EdgeBehaviour.CLAMP, tile=1,
                   workers=workers, progress=Progress())
    rect = Rect(0, 0, 6, 1)
    result = render(pixels, rect)
    assert reports == [(done, 6) for done in range(7)]
    baseline = tiled(change, radius=0, edge=EdgeBehaviour.CLAMP, tile=1, workers=workers)
    np.testing.assert_array_equal(result, baseline(pixels, rect))
    np.testing.assert_array_equal(result, pixels + 1)


def test_tiled_cancel_joins_running_work_without_entering_waiting_tiles(monkeypatch):
    entered = []
    submitted = []
    running = threading.Event()
    poised = threading.Event()
    exit_pool = threading.Event()
    running_finished = threading.Event()

    class ControlledPool(ThreadPoolExecutor):
        def submit(self, fn, tile_rect):
            submitted.append(tile_rect.x)

            def invoke():
                if tile_rect.x == 2:
                    # This future has started, but has not entered the tiler.
                    poised.set()
                    assert exit_pool.wait(5)
                fn(tile_rect)

            return super().submit(invoke)

        def __exit__(self, *exc):
            exit_pool.set()
            return super().__exit__(*exc)

    def change(window, rect):
        entered.append(rect.x)
        if rect.x == 1:
            running.set()
            assert exit_pool.wait(5)
            running_finished.set()
        return window + 1

    class Progress:
        def report(self, done, total):
            if done:
                assert running.wait(5)
                assert poised.wait(5)
                assert not running_finished.is_set()
                raise Cancelled

    monkeypatch.setattr(kernel_module, "ThreadPoolExecutor", ControlledPool)
    pixels = np.zeros((1, 8, 1), dtype=np.uint8)
    render = tiled(change, radius=0, edge=EdgeBehaviour.CLAMP, tile=1,
                   workers=3, progress=Progress())
    with pytest.raises(Cancelled):
        render(pixels, Rect(0, 0, 8, 1))
    assert running_finished.is_set()
    assert submitted == [0, 1, 2]
    assert sorted(entered) == [0, 1]
    assert not pixels.any()


def test_unplaced_ignores_the_rect_and_is_otherwise_the_identity_adapter():
    """Two different rects, because an adapter that quietly used the rect as an
    array-local crop would still agree with the direct call on the one rect
    that happens to span the whole array."""
    array = _ragged_array()
    kernel = _normalised_box(3)
    placed = unplaced(kernel)
    expected = kernel(array)

    np.testing.assert_array_equal(placed(array, _whole_array_rect(array)), expected)
    np.testing.assert_array_equal(placed(array, Rect(-7, 13, 20, 14)), expected)


# ----------------------------------------------------------------------
# Control: a selection reads real neighbour pixels outside its own bounds
# while writing only inside it.
#
# Verified by reverting `apply_kernel`'s read-window growth (`read_rect =
# write_rect.expanded(radius)` back to `read_rect = write_rect`, i.e.
# clamping the read to the selection) and watching both tests below fail.
# ----------------------------------------------------------------------


def test_selection_read_grows_past_its_own_bounds_while_writing_stays_inside():
    doc_full = rgba_doc(w=10, h=8)
    baseline_pixels = doc_full.layers[0].pixels.copy()
    kernel = _box_average(3)  # radius 1
    apply_kernel(
        doc_full, unplaced(kernel), radius=1, edge=EdgeBehaviour.CLAMP, description="Blur"
    )
    unselected_result = doc_full.layers[0].pixels.copy()

    doc_sel = rgba_doc(w=10, h=8)
    np.testing.assert_array_equal(doc_sel.layers[0].pixels, baseline_pixels)
    interior = Rect(3, 3, 3, 2)  # strictly inside the 10x8 canvas, away from any edge
    doc_sel.selection = Selection.from_rect(interior)
    apply_kernel(
        doc_sel, unplaced(kernel), radius=1, edge=EdgeBehaviour.CLAMP, description="Blur"
    )
    selected_result = doc_sel.layers[0].pixels

    # Inside the selection: matches what the unselected blur produced there,
    # because the read window grew into real neighbour data instead of
    # clamping at the selection's own edge.
    np.testing.assert_array_equal(
        selected_result[interior.slices()], unselected_result[interior.slices()]
    )
    # Outside the selection: untouched.
    outside = np.ones((8, 10), dtype=bool)
    outside[interior.slices()] = False
    np.testing.assert_array_equal(selected_result[outside], baseline_pixels[outside])


def test_selection_mask_writes_only_the_masked_cells_inside_its_bounds():
    """The rectangular case above never reaches the masked composite branch:
    `Selection.window` answers a rectangle with `None` (no clipping needed),
    so a non-rectangular mask is what actually drives `np.where` in
    `apply_kernel`."""
    doc_full = rgba_doc(w=10, h=8)
    baseline_pixels = doc_full.layers[0].pixels.copy()
    kernel = _box_average(3)
    apply_kernel(
        doc_full, unplaced(kernel), radius=1, edge=EdgeBehaviour.CLAMP, description="Blur"
    )
    unselected_result = doc_full.layers[0].pixels.copy()

    doc_sel = rgba_doc(w=10, h=8)
    bounds = Rect(3, 3, 4, 3)
    mask = np.zeros((bounds.h, bounds.w), dtype=bool)
    mask[0, :] = True  # top row of the bounding rect
    mask[:, -1] = True  # and its right column
    doc_sel.selection = Selection.from_mask(bounds, mask)
    assert doc_sel.selection.bounds == bounds  # the mask's own bbox spans it, so untrimmed
    apply_kernel(
        doc_sel, unplaced(kernel), radius=1, edge=EdgeBehaviour.CLAMP, description="Blur"
    )
    selected_result = doc_sel.layers[0].pixels

    full_mask = np.zeros((8, 10), dtype=bool)
    full_mask[bounds.slices()] = mask

    np.testing.assert_array_equal(selected_result[full_mask], unselected_result[full_mask])
    np.testing.assert_array_equal(selected_result[~full_mask], baseline_pixels[~full_mask])


def test_a_feathered_rectangle_still_blends_at_its_edge():
    """Every cell at or above 50% leaves `packed` None, the shape `window()`
    answers None for when unfeathered. Revert: take the unclipped fast path
    whenever `packed is None`, which writes the soft edge at full strength."""
    doc_full = opaque_rgba_doc(w=12, h=10)
    before = doc_full.layers[0].pixels.copy()
    kernel = unplaced(_box_average(3))
    apply_kernel(doc_full, kernel, radius=1, edge=EdgeBehaviour.CLAMP, description="Blur")
    full = doc_full.layers[0].pixels.copy()

    bounds = Rect(2, 2, 8, 6)
    coverage = np.full((bounds.h, bounds.w), 255, dtype=np.uint8)
    coverage[0, :] = coverage[-1, :] = coverage[:, 0] = coverage[:, -1] = 160
    selection = Selection.from_coverage(bounds, coverage)
    assert selection.packed is None and selection.coverage is not None

    doc_sel = opaque_rgba_doc(w=12, h=10)
    doc_sel.selection = selection
    assert apply_kernel(
        doc_sel, kernel, radius=1, edge=EdgeBehaviour.CLAMP, description="Blur"
    ) is True

    assert_blended_through(doc_sel.layers[0].pixels, before, full, selection)


# ----------------------------------------------------------------------
# separable's `round_output` opt-out.
#
# Control 1a: a float caller gets its accumulator back intact. Control 1b,
# that every existing uint8 caller is byte-for-byte unchanged, is the whole
# of test_blur.py, test_drop_shadow.py and test_feather.py staying green,
# plus the explicit capture-before/compare-after check run when the keyword
# was added.
# ----------------------------------------------------------------------


def test_separable_rounds_a_float_array_by_default():
    """The default is unchanged behaviour: a float caller that does not ask
    for the accumulator still gets whole numbers back."""
    array = np.zeros((1, 3, 1), dtype=np.float64)
    array[0, 1, 0] = 1.0

    result = separable([0.25, 0.5, 0.25])(array)

    # 0.25 rounds to 0 and 0.5 rounds away from zero to 1: the fractional
    # answer is gone, which is exactly what the float caller cannot afford.
    np.testing.assert_array_equal(result[0, :, 0], [0.0, 1.0, 0.0])


def test_separable_with_round_output_false_keeps_the_fractional_accumulator():
    """Revert: drop the `round_output` branch and round unconditionally.

    The values here are deliberately all under 1.0, so an unconditional
    `np.floor(x + 0.5)` flattens every one of them to zero and the whole
    convolution silently becomes a no-op.
    """
    array = np.zeros((1, 3, 1), dtype=np.float64)
    array[0, 1, 0] = 1.0

    result = separable([0.25, 0.5, 0.25], round_output=False)(array)

    np.testing.assert_allclose(result[0, :, 0], [0.25, 0.5, 0.25])


def test_round_output_false_is_exact_where_the_rounded_path_loses_precision():
    """The case Sharpen's alpha-weighted divide actually depends on: a small
    convolved alpha as the denominator, where half a unit in the numerator is
    tens of levels in the quotient."""
    numerator = np.full((1, 3, 1), 3.0, dtype=np.float64)

    exact = separable([1 / 3, 1 / 3, 1 / 3], round_output=False)(numerator)
    rounded = separable([1 / 3, 1 / 3, 1 / 3])(numerator)

    np.testing.assert_allclose(exact, 3.0)
    np.testing.assert_array_equal(rounded, np.full((1, 3, 1), 3.0))
    # And the float path carries a value the integer path could not express.
    fractional = separable([0.5, 0.25, 0.25], round_output=False)(
        np.array([[[0.0], [1.0], [0.0]]], dtype=np.float64)
    )
    assert not np.array_equal(fractional, np.floor(fractional + 0.5))


# ----------------------------------------------------------------------
# separable's working arrays: the accumulator is the first tap and one
# scratch strip is reused, instead of two fresh temporaries per tap.
# ----------------------------------------------------------------------


@pytest.mark.parametrize("round_output", [True, False])
@pytest.mark.parametrize("shape", [(9, 13), (7, 11, 4), (2, 3, 1)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float64])
@pytest.mark.parametrize("width", [1, 3, 5, 7, 9, 11])
def test_separable_matches_the_allocating_reference(width, dtype, shape, round_output):
    """Revert: drop `acc *= weight` on the first tap.

    `(2, 3, 1)` is shorter than every kernel past width 3 on both axes, so most
    taps there read clamped edge pixels. The negative weights can turn a
    `0.0 + x` into a bare `-0.0`, which `array_equal` treats as equal and no
    real caller can produce (all pass non-negative gaussian weights).
    """
    rng = np.random.default_rng(width * 1000 + len(shape) * 10 + round_output)
    if dtype is np.uint8:
        array = rng.integers(0, 256, size=shape, dtype=np.uint8)
    else:
        array = rng.uniform(-300.0, 300.0, size=shape)
    signed = rng.uniform(-1.0, 1.0, size=width)
    signed[width // 2] = 1.0

    np.testing.assert_array_equal(
        separable(signed, round_output=round_output)(array),
        allocating_separable(signed, round_output=round_output)(array),
    )
    if dtype is np.uint8:
        positive = np.abs(signed)
        positive /= positive.sum()
        result = separable(positive, round_output=round_output)(array)
        expected = allocating_separable(positive, round_output=round_output)(array)
        assert result.tobytes() == expected.tobytes()


class _AllocationsPerTap:
    """A progress sink that measures, for each tap, how far traced memory rose
    above where the previous report left it."""

    def __init__(self):
        self.rises: list[int] = []
        self.peak = 0
        self._start = 0

    def begin(self):
        tracemalloc.reset_peak()
        self._start = tracemalloc.get_traced_memory()[0]

    def report(self, done, total):
        current, peak = tracemalloc.get_traced_memory()
        self.rises.append(peak - self._start)
        self.peak = max(self.peak, peak)
        tracemalloc.reset_peak()
        self._start = current


def test_separable_reuses_its_working_arrays(monkeypatch):
    """Only the first report sees an allocation (pass 1's pad, output and
    scratch; pass 2's are offset by pass 1's frees), and every later tap
    reuses them, at the shipped strip budget.

    Revert: multiply each later tap without `out=` and then `acc +=` the
    product, a fresh strip-sized temporary on every tap. The peak alone
    cannot catch it, since each temporary is freed before the next; the
    per-tap rises show the churn. Unrounded, so the rounding tail stays out.
    """
    array = np.random.default_rng(7).uniform(0.0, 255.0, size=(512, 512, 4))
    weights = [0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05]
    calls = spy_strips(monkeypatch)
    sink = _AllocationsPerTap()
    kernel = separable(weights, round_output=False, progress=sink)

    tracemalloc.start()
    try:
        sink.begin()
        kernel(array)
        peak = max(sink.peak, tracemalloc.get_traced_memory()[1])
    finally:
        tracemalloc.stop()

    strips1, strips2 = calls
    assert len(strips1) > 1 and len(strips2) > 1
    strip_bytes = (strips1[0][1] - strips1[0][0]) * array[0].nbytes
    allocating_taps = sum(rise > strip_bytes // 2 for rise in sink.rises)
    assert len(sink.rises) == len(weights) * (len(strips1) + len(strips2))
    assert allocating_taps == 1
    assert peak < array.nbytes * 3.5


# ----------------------------------------------------------------------
# separable's row strips: each pass walks the output in
# strips of about `_STRIP_BYTES`, so its working set stays cache-sized.
# ----------------------------------------------------------------------


def _signed_case(width, dtype, shape, round_output):
    rng = np.random.default_rng(width * 1000 + len(shape) * 10 + round_output)
    if dtype is np.uint8:
        array = rng.integers(0, 256, size=shape, dtype=np.uint8)
    else:
        array = rng.uniform(-300.0, 300.0, size=shape)
    signed = rng.uniform(-1.0, 1.0, size=width)
    signed[width // 2] = 1.0
    return array, signed


@pytest.mark.parametrize("round_output", [True, False])
@pytest.mark.parametrize("shape", [(9, 13), (7, 11, 4), (2, 3, 1)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float64])
@pytest.mark.parametrize("width", [1, 3, 5, 7, 9, 11])
def test_separable_strips_match_the_allocating_reference(
    monkeypatch, width, dtype, shape, round_output
):
    """Four-row strips on pass 2 (fewer on pass 1, whose rows are padded
    wider), so strip boundaries and a short last strip land inside every shape
    taller than four rows.

    Revert either: pair pass 2's tap `k` with `weights[size - 1 - k]`, or skip
    the last strip with `out` from `np.zeros`.
    """
    array, signed = _signed_case(width, dtype, shape, round_output)
    channels = shape[2] if len(shape) == 3 else 1
    monkeypatch.setattr(kernel_module, "_STRIP_BYTES", 4 * shape[1] * channels * 8)
    calls = spy_strips(monkeypatch)

    np.testing.assert_array_equal(
        separable(signed, round_output=round_output)(array),
        allocating_separable(signed, round_output=round_output)(array),
    )
    if shape == (9, 13):
        assert len(calls) == 2 and all(len(strips) > 1 for strips in calls)


def test_separable_strips_match_at_the_shipped_budget():
    """Wide enough that the shipped budget gives several strips and a short last one."""
    array, signed = _signed_case(7, np.uint8, (130, 2048, 4), True)
    strips = kernel_module._strips(130, 2048 * 4 * 8)
    assert len(strips) > 1 and strips[-1][1] - strips[-1][0] < strips[0][1] - strips[0][0]

    np.testing.assert_array_equal(separable(signed)(array), allocating_separable(signed)(array))


@pytest.mark.parametrize("shape", [(9, 13), (7, 11, 4)])
def test_separable_with_a_progress_sink_matches_the_allocating_reference(shape):
    """A reporting caller gets the same strips and bytes; both shapes are one strip a pass."""
    array, signed = _signed_case(7, np.uint8, shape, True)
    progress = RecordingProgress()

    result = separable(signed, progress=progress)(array)

    np.testing.assert_array_equal(result, allocating_separable(signed)(array))
    assert len(progress.calls) == 2 * len(signed)


def test_separable_strip_path_holds_three_arrays_at_most(monkeypatch):
    """The padded pass 1 result, the output and one strip of scratch, plus
    slack. The caller's input predates tracing, so it is not counted.

    Revert either: keep pass 1 referenced through pass 2 (+1 array), or
    allocate the scratch full-size (+0.75 array at four strips).
    """
    strip_rows, width, channels = 32, 512, 4
    weights = [0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05]
    half = len(weights) // 2
    array = np.random.default_rng(7).uniform(0.0, 255.0, size=(4 * strip_rows, width, channels))
    row_bytes = width * channels * 8
    kernel = separable(weights, round_output=False)
    monkeypatch.setattr(kernel_module, "_STRIP_BYTES", strip_rows * row_bytes)

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        start = tracemalloc.get_traced_memory()[0]
        kernel(array)
        peak = tracemalloc.get_traced_memory()[1] - start
    finally:
        tracemalloc.stop()

    padded_pass1 = (array.shape[0] + 2 * half) * row_bytes
    expected = padded_pass1 + array.nbytes + strip_rows * row_bytes
    assert peak < expected + array.nbytes // 2


@pytest.mark.parametrize("shape", [(0, 5, 4), (5, 0, 4), (5, 5, 0)])
def test_separable_returns_an_array_with_an_empty_axis_unchanged(shape):
    array = np.zeros(shape, dtype=np.uint8)
    result = separable([0.25, 0.5, 0.25])(array)
    assert result.shape == array.shape and result.dtype == array.dtype


# ----------------------------------------------------------------------
# kernel_window / kernel_preview: a preview of a kernel equals committing it.
#
# `apply_kernel` answers from `kernel_window` over the whole write region and
# `kernel_preview` from the same function over whatever rect the canvas asks
# for, so the oracle is the composite after a real `apply_kernel` against the
# previewed composite over the same rect, on two-layer documents so the
# previewed layer is not the only one flattened.
#
# Control: verified by shrinking `kernel_window`'s halo to `radius - 1` and
# watching the sub-rect cases turn red. The kernel's reach is exactly its
# radius with a non-negligible end weight, so a short halo shows as a pixel
# difference at every interior window boundary rather than rounding away.
# Also verified by dropping the selection `kernel_preview` captures (render
# unmasked, commit still masked): every case that meets a selection turns red.
# Dropping the mask inside `kernel_window` instead cannot turn this oracle red,
# since commit and preview share it; the selection tests above catch that one.
# ----------------------------------------------------------------------

_PREVIEW_W, _PREVIEW_H = 24, 18
_PREVIEW_RADIUS = 2


def _phase_marked_box(window: np.ndarray, rect: Rect) -> np.ndarray:
    """A radius-2 box blur with every third absolute diagonal's low bit
    flipped, so a window handed the wrong placed rect shows as a difference."""
    blurred = _normalised_box(2 * _PREVIEW_RADIUS + 1)(window)
    ys, xs = np.mgrid[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w]
    flip = ((xs + 2 * ys) % 3 == 0).astype(np.uint8)
    return blurred ^ flip[:, :, None]


def _two_layer_truecolour() -> Document:
    return multi_layer_rgba_doc(w=_PREVIEW_W, h=_PREVIEW_H)


def _two_layer_indexed() -> Document:
    """`indexed_doc`'s palette puts the transparent index at 4, not 0; the
    top layer is transparent on every other column so the bottom shows."""
    document = indexed_doc(w=_PREVIEW_W, h=_PREVIEW_H)
    top = np.array(document.layers[0].pixels, copy=True)
    top[:, ::2] = 4
    bottom = np.random.default_rng(29).integers(0, 8, size=top.shape, dtype=np.uint8)
    document.layers = [Layer(pixels=bottom, name="L0"), Layer(pixels=top, name="L1")]
    document.active_index = 1
    return document


def _stripe_selection() -> Selection:
    bounds = Rect(5, 4, 13, 10)
    mask = np.zeros((bounds.h, bounds.w), dtype=bool)
    mask[::3, :] = True
    mask[:, 1::4] = True
    return Selection.from_mask(bounds, mask)


_PREVIEW_SELECTIONS = {
    "none": lambda: None,
    "rect": lambda: Selection.from_rect(Rect(4, 3, 12, 9)),
    "mask": _stripe_selection,
}

_PREVIEW_RECTS = {
    "whole": Rect(0, 0, _PREVIEW_W, _PREVIEW_H),
    "interior": Rect(7, 5, 6, 4),
    "left_edge": Rect(0, 6, 5, 5),
    "top_edge": Rect(8, 0, 5, 4),
    "right_edge": Rect(_PREVIEW_W - 5, 7, 5, 5),
    "bottom_edge": Rect(9, _PREVIEW_H - 4, 6, 4),
    "one_by_one": Rect(11, 8, 1, 1),
    "straddles_selection": Rect(2, 2, 6, 5),
    "outside_selection": Rect(19, 15, 5, 3),
}


def _flatten(document: Document, rect: Rect) -> np.ndarray:
    if document.palette is None:
        return flatten_rgba(document.layers, document.size, rect)
    return flatten_indices(document.layers, document.size, document.palette, rect)


@pytest.mark.parametrize(
    "make", [_two_layer_truecolour, _two_layer_indexed], ids=["truecolour", "indexed"]
)
@pytest.mark.parametrize("selection_name", list(_PREVIEW_SELECTIONS))
@pytest.mark.parametrize("rect_name", list(_PREVIEW_RECTS))
def test_a_kernel_preview_equals_the_composite_after_apply_kernel(
    make, selection_name, rect_name
):
    rect = _PREVIEW_RECTS[rect_name]
    kernel = tiled(_phase_marked_box, radius=_PREVIEW_RADIUS, edge=EdgeBehaviour.CLAMP, tile=7)

    applied = make()
    applied.selection = _PREVIEW_SELECTIONS[selection_name]()
    assert apply_kernel(
        applied, kernel, radius=_PREVIEW_RADIUS, edge=EdgeBehaviour.CLAMP, description="k"
    )
    oracle = _flatten(applied, rect)

    document = make()
    document.selection = _PREVIEW_SELECTIONS[selection_name]()
    render = kernel_preview(document, kernel, radius=_PREVIEW_RADIUS, edge=EdgeBehaviour.CLAMP)
    spec = WindowPreview(
        layer_uid=document.layers[document.active_index].uid,
        render=render,
        selection=document.selection,
    )
    if document.palette is None:
        previewed = previewed_window(document, spec, rect)
    else:
        previewed, _ = previewed_indices(document, spec, rect)

    np.testing.assert_array_equal(previewed, oracle)


@pytest.mark.parametrize(
    "make", [_two_layer_truecolour, _two_layer_indexed], ids=["truecolour", "indexed"]
)
def test_a_kernel_preview_renders_the_layers_own_shape_and_touches_nothing(make):
    document = make()
    document.selection = _stripe_selection()
    layer = document.layers[document.active_index]
    before_pixels = layer.pixels.copy()
    before_revision = layer.revision
    before_undo = len(document.history.undo_items())
    render = kernel_preview(
        document, _phase_marked_box, radius=_PREVIEW_RADIUS, edge=EdgeBehaviour.CLAMP
    )

    rect = _PREVIEW_RECTS["interior"]
    rendered = render(rect)

    assert rendered.shape == layer.pixels[rect.slices()].shape
    assert not np.shares_memory(rendered, layer.pixels)
    assert not np.array_equal(rendered, before_pixels[rect.slices()])
    np.testing.assert_array_equal(layer.pixels, before_pixels)
    assert layer.revision == before_revision
    assert len(document.history.undo_items()) == before_undo


def test_kernel_window_outside_the_write_region_is_the_original_pixels():
    """And a fresh copy of them, so a stand-in layer never aliases the live one."""
    document = rgba_doc(w=_PREVIEW_W, h=_PREVIEW_H)
    channels = document.layers[0].pixels
    rect = _PREVIEW_RECTS["outside_selection"]

    final = kernel_window(
        channels,
        _phase_marked_box,
        radius=_PREVIEW_RADIUS,
        edge=EdgeBehaviour.CLAMP,
        doc_rect=document.rect,
        selection=Selection.from_rect(Rect(4, 3, 12, 9)),
        rect=rect,
    )

    np.testing.assert_array_equal(final, channels[rect.slices()])
    assert not np.shares_memory(final, channels)


# ----------------------------------------------------------------------
# A stepped kernel: the stride of the full one, in samples
# ----------------------------------------------------------------------


def _position_marked(window: np.ndarray, rect: Rect, step: int = 1) -> np.ndarray:
    """A function of the pixel and of where it is, nothing else."""
    xx = np.arange(rect.x, rect.x + rect.w, step)[None, :]
    yy = np.arange(rect.y, rect.y + rect.h, step)[:, None]
    out = window.copy()
    out[..., 0] = (window[..., 0] + xx * 7 + yy * 13) % 251
    return out


@pytest.mark.parametrize("step", [2, 3, 8])
@pytest.mark.parametrize(
    "rect", [Rect(0, 0, 180, 200), Rect(7, 5, 150, 163)], ids=["whole", "offset"]
)
def test_a_stepped_tiled_kernel_is_the_stride_of_the_full_one(rect, step):
    """Tiles are counted in samples, so each one sits `step` times further on
    in the document than its place in the window."""
    channels = np.random.default_rng(41).integers(0, 256, size=(200, 180, 4), dtype=np.uint8)
    wrapped = tiled(_position_marked, radius=0, edge=EdgeBehaviour.CLAMP, tile=16)
    full = wrapped(channels[rect.slices()], rect)
    stepped = wrapped(channels[rect.slices()][::step, ::step], rect, step)
    assert np.array_equal(stepped, full[::step, ::step])


def test_a_stepped_kernel_window_refuses_a_radius():
    document = rgba_doc(w=_PREVIEW_W, h=_PREVIEW_H)
    with pytest.raises(ValueError):
        kernel_window(
            document.layers[0].pixels,
            _position_marked,
            radius=1,
            edge=EdgeBehaviour.CLAMP,
            doc_rect=document.rect,
            selection=None,
            rect=document.rect,
            step=2,
        )


def test_a_selection_between_the_samples_leaves_the_stepped_window_alone():
    document = rgba_doc(w=40, h=40)
    channels = document.layers[0].pixels
    final = kernel_window(
        channels,
        _position_marked,
        radius=0,
        edge=EdgeBehaviour.CLAMP,
        doc_rect=document.rect,
        selection=Selection.from_rect(Rect(9, 9, 2, 2)),
        rect=document.rect,
        step=8,
    )
    assert np.array_equal(final, channels[::8, ::8])
    assert not np.shares_memory(final, channels)
