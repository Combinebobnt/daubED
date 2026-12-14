"""`daubed.core.texture_transfer`: quilting over plain arrays.

The oracle below is a scalar, loop-only quilt written from the algorithm's
description rather than from the module: lists of ints, one cell at a time,
no vectorised scoring, no chunking, no integral images. The module has to
match it byte for byte, which is what pins the scoring terms, the tie rule,
the seams and the seeded draw all at once.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from daubed.core import texture_transfer
from daubed.core.geometry import Rect
from daubed.core.histogram import luma_levels
from daubed.core.progress import (
    CancelAfter,
    Cancelled,
    CancelToken,
    RecordingProgress,
    cancel_scope,
)
from daubed.core.texture_transfer import (
    NoStylePatch,
    coherence_weight,
    estimate_blocks,
    has_style_patch,
    pass_geometry,
    transfer,
)


def _mean_and_deviation(levels: list[int]) -> tuple[float, float]:
    count = len(levels)
    first = sum(levels)
    second = sum(v * v for v in levels)
    return first / count, math.sqrt((count * second - first * first) / (count * count))


def _seam_columns(cost: list[list[int]]) -> list[int]:
    """Column of the cheapest top-to-bottom path per row, leftmost on ties."""
    rows, cols = len(cost), len(cost[0])
    total = [list(cost[0])]
    for r in range(1, rows):
        line = []
        for c in range(cols):
            above = [total[r - 1][n] for n in (c - 1, c, c + 1) if 0 <= n < cols]
            line.append(cost[r][c] + min(above))
        total.append(line)
    column = total[-1].index(min(total[-1]))
    path = [0] * rows
    path[-1] = column
    for r in range(rows - 2, -1, -1):
        neighbours = [n for n in (column - 1, column, column + 1) if 0 <= n < cols]
        column = min(neighbours, key=lambda n: (total[r][n], n))
        path[r] = column
    return path


def oracle(target_scoring, writable, style_pixels, style_scoring, style_valid, *,
           patch_size, structure, passes, seed, candidates=texture_transfer.CANDIDATES):
    height, width = writable.shape
    hs, ws = style_valid.shape
    channels = style_pixels.shape[2]
    result = np.zeros((height, width, channels), dtype=np.uint8)
    cells = [(y, x) for y in range(height) for x in range(width) if writable[y, x]]
    if not cells:
        return result
    y0, y1 = min(y for y, _ in cells), max(y for y, _ in cells) + 1
    x0, x1 = min(x for _, x in cells), max(x for _, x in cells) + 1
    bh, bw = y1 - y0, x1 - x0
    can_write = [[bool(writable[y0 + y, x0 + x]) for x in range(bw)] for y in range(bh)]
    valid = style_valid.tolist()

    def candidates_of(patch):
        return [
            (sy, sx)
            for sy in range(hs - patch + 1)
            for sx in range(ws - patch + 1)
            if all(valid[sy + dy][sx + dx] for dy in range(patch) for dx in range(patch))
        ]

    if not candidates_of(patch_size):
        raise NoStylePatch

    t_luma = luma_levels(target_scoring)[y0:y1, x0:x1].tolist()
    s_raw = luma_levels(style_scoring).tolist()
    mean_t, dev_t = _mean_and_deviation(
        [t_luma[y][x] for y in range(bh) for x in range(bw) if can_write[y][x]]
    )
    mean_s, dev_s = _mean_and_deviation(
        [s_raw[y][x] for y in range(hs) for x in range(ws) if valid[y][x]]
    )
    gain = dev_t / dev_s if dev_s else 0.0
    lut = [min(255, max(0, math.floor((v - mean_s) * gain + mean_t + 0.5))) for v in range(256)]
    s_luma = [[lut[v] for v in line] for line in s_raw]
    s_rgb = style_scoring.tolist()
    s_pix = style_pixels.tolist()

    out = [[[0] * channels for _ in range(bw)] for _ in range(bh)]
    out_rgb = [[[0, 0, 0] for _ in range(bw)] for _ in range(bh)]
    prev_rgb = None
    rng = np.random.default_rng(seed)

    for index in range(passes):
        patch = max(4, math.floor(patch_size * (2 / 3) ** index + 0.5))
        overlap = max(2, patch // 3)
        step = patch - overlap
        ceiling = 100 - structure
        weight = ceiling if passes == 1 else 5 + (ceiling - 5) * index // (passes - 1)
        pool = candidates_of(patch)
        placed = [[False] * bw for _ in range(bh)]
        for by in range(0, max(bh - overlap, 1), step):
            for bx in range(0, max(bw - overlap, 1), step):
                block = [
                    (dy, dx) for dy in range(patch) for dx in range(patch)
                    if by + dy < bh and bx + dx < bw
                ]
                wr = [(dy, dx) for dy, dx in block if can_write[by + dy][bx + dx]]
                if not wr:
                    continue
                was = [(dy, dx) for dy, dx in block if placed[by + dy][bx + dx]]
                if len(pool) <= candidates:
                    scored = pool
                else:
                    scored = [pool[k] for k in rng.integers(0, len(pool), size=candidates).tolist()]
                best, best_score = None, None
                for sy, sx in scored:
                    corr = sum(
                        (s_luma[sy + dy][sx + dx] - t_luma[by + dy][bx + dx]) ** 2 for dy, dx in wr
                    )
                    seen = sum(
                        (s_rgb[sy + dy][sx + dx][ch] - out_rgb[by + dy][bx + dx][ch]) ** 2
                        for dy, dx in was for ch in range(3)
                    )
                    previous = 0
                    if prev_rgb is not None:
                        previous = sum(
                            (s_rgb[sy + dy][sx + dx][ch] - prev_rgb[by + dy][bx + dx][ch]) ** 2
                            for dy, dx in wr for ch in range(3)
                        )
                    score = (100 - weight) * corr + weight * (seen + previous // 3)
                    if best_score is None or score < best_score:
                        best, best_score = (sy, sx), score
                sy, sx = best
                rows_in = min(patch, bh - by)
                cols_in = min(patch, bw - bx)

                def cost(dy, dx):
                    if not placed[by + dy][bx + dx]:
                        return 0
                    return sum(
                        (s_rgb[sy + dy][sx + dx][ch] - out_rgb[by + dy][bx + dx][ch]) ** 2
                        for ch in range(3)
                    )

                left = top = None
                if bx > 0:
                    left = _seam_columns(
                        [[cost(dy, dx) for dx in range(overlap)] for dy in range(rows_in)]
                    )
                if by > 0:
                    top = _seam_columns(
                        [[cost(dy, dx) for dy in range(overlap)] for dx in range(cols_in)]
                    )
                taking = []
                for dy, dx in wr:
                    take = True
                    if placed[by + dy][bx + dx]:
                        if left is not None and dx < overlap and dx < left[dy]:
                            take = False
                        if top is not None and dy < overlap and dy < top[dx]:
                            take = False
                    if take:
                        taking.append((dy, dx))
                for dy, dx in taking:
                    out[by + dy][bx + dx] = list(s_pix[sy + dy][sx + dx])
                    out_rgb[by + dy][bx + dx] = list(s_rgb[sy + dy][sx + dx])
                    placed[by + dy][bx + dx] = True
        prev_rgb = [[list(cell) for cell in line] for line in out_rgb]

    result[y0:y1, x0:x1] = np.array(out, dtype=np.uint8)
    return result


def _noise(shape, seed, levels=None):
    rng = np.random.default_rng(seed)
    values = rng.integers(0, 256, size=shape, dtype=np.uint8)
    if levels:
        # Few distinct values, so equal scores (and the tie rule) actually occur.
        values = (values // (256 // levels) * (255 // (levels - 1))).astype(np.uint8)
    return values


def _holed(height, width):
    writable = np.ones((height, width), dtype=bool)
    writable[5:9, 6:11] = False
    writable[0, :3] = False
    return writable


def _inset(height, width):
    """A box of 13 by 11, a multiple of no pass's step, so clipped blocks occur."""
    writable = np.zeros((height, width), dtype=bool)
    writable[2:15, 3:14] = True
    writable[7, 8] = False
    return writable


def _rgb_case(seed, *, levels=None, stripe=False):
    target = _noise((16, 16, 3), seed, levels)
    style = _noise((12, 12, 3), seed + 1, levels)
    valid = np.ones((12, 12), dtype=bool)
    if stripe:
        valid[:, 9] = False
    return target, style, style, valid


def _plane_case(seed):
    """Single-plane copies scored on a palette's RGB, as an indexed caller's."""
    palette = _noise((8, 3), seed + 2)
    plane = np.random.default_rng(seed + 3).integers(0, 8, size=(12, 12), dtype=np.uint8)
    target = _noise((16, 16, 3), seed)
    return target, plane[:, :, None], palette[plane], np.ones((12, 12), dtype=bool)


def _twins_case(seed):
    """A style whose right half repeats the left in twin indices of the same
    colours, as a palette with duplicate entries allows: the two halves score
    equal everywhere and differ only in what gets copied."""
    palette = np.tile(_noise((4, 3), seed + 2), (2, 1))
    half = np.random.default_rng(seed + 3).integers(0, 4, size=(12, 6), dtype=np.uint8)
    plane = np.concatenate([half, half + 4], axis=1)
    target = _noise((16, 16, 3), seed)
    return target, plane[:, :, None], palette[plane], np.ones((12, 12), dtype=bool)


CASES = [
    pytest.param(case, mask, patch, passes, structure, candidates, id=name)
    for name, case, mask, patch, passes, structure, candidates in [
        ("rgb-p6-1pass", _rgb_case(1), _holed(16, 16), 6, 1, 60, 4096),
        ("rgb-p6-2pass", _rgb_case(2), _holed(16, 16), 6, 2, 60, 4096),
        ("rgb-p6-3pass", _rgb_case(3), _inset(16, 16), 6, 3, 30, 4096),
        ("rgb-p4-2pass", _rgb_case(4), _inset(16, 16), 4, 2, 0, 4096),
        ("rgb-p4-3pass-all", _rgb_case(5), np.ones((16, 16), dtype=bool), 4, 3, 95, 4096),
        ("rgb-ties", _rgb_case(6, levels=2), _holed(16, 16), 6, 2, 60, 4096),
        ("rgb-stripe", _rgb_case(7, stripe=True), _inset(16, 16), 6, 2, 60, 4096),
        ("rgb-drawn", _rgb_case(8), _holed(16, 16), 6, 2, 60, 10),
        ("rgb-drawn-stripe", _rgb_case(9, stripe=True), _inset(16, 16), 4, 3, 45, 7),
        ("plane-p6-2pass", _plane_case(10), _holed(16, 16), 6, 2, 60, 4096),
        ("plane-p4-1pass", _plane_case(11), _inset(16, 16), 4, 1, 80, 4096),
        ("plane-drawn", _plane_case(12), _inset(16, 16), 6, 3, 60, 12),
        ("plane-twins", _twins_case(13), _holed(16, 16), 6, 2, 60, 4096),
    ]
]


@pytest.mark.parametrize("case, writable, patch, passes, structure, candidates", CASES)
def test_the_quilt_matches_a_scalar_oracle(case, writable, patch, passes, structure, candidates):
    target, pixels, scoring, valid = case
    arguments = dict(
        patch_size=patch, structure=structure, passes=passes, seed=3, candidates=candidates
    )
    expected = oracle(target, writable, pixels, scoring, valid, **arguments)
    actual = transfer(target, writable, pixels, scoring, valid, **arguments)
    np.testing.assert_array_equal(actual, expected)
    assert not actual[~writable].any()


@pytest.mark.parametrize("case", [_rgb_case(6, levels=2), _twins_case(13)], ids=["rgb", "twins"])
def test_scoring_in_chunks_of_one_candidate_changes_nothing(monkeypatch, case):
    """Against the oracle, and on the twins: only there do equal scores in
    different chunks copy different bytes, so only there does it show which
    of them a chunked search keeps."""
    target, pixels, scoring, valid = case
    arguments = dict(patch_size=6, structure=60, passes=2, seed=1)
    expected = oracle(target, _holed(16, 16), pixels, scoring, valid, **arguments)
    monkeypatch.setattr(texture_transfer, "CHUNK_ELEMENTS", 1)
    chunked = transfer(target, _holed(16, 16), pixels, scoring, valid, **arguments)
    np.testing.assert_array_equal(chunked, expected)


def test_luma_taken_one_row_at_a_time_still_matches_the_oracle(monkeypatch):
    target, pixels, scoring, valid = _rgb_case(2)
    arguments = dict(patch_size=6, structure=60, passes=2, seed=3)
    expected = oracle(target, _holed(16, 16), pixels, scoring, valid, **arguments)
    monkeypatch.setattr(texture_transfer, "_LUMA_BAND_PIXELS", 1)
    banded = transfer(target, _holed(16, 16), pixels, scoring, valid, **arguments)
    np.testing.assert_array_equal(banded, expected)


def test_a_patch_never_contains_an_invalid_style_pixel():
    target = _noise((20, 20, 3), 20)
    style = _noise((16, 16, 3), 21) // 2
    valid = np.ones((16, 16), dtype=bool)
    valid[:, 7:9] = False
    # A colour found nowhere else. The target is flat, so brightness tells no
    # candidate from another and only the validity mask keeps the stripe out.
    style[~valid] = (255, 254, 253)
    target[:] = 250
    out = transfer(target, np.ones((20, 20), dtype=bool), style, style, valid, patch_size=6)
    assert not (out == (255, 254, 253)).all(axis=2).any()


def test_what_a_target_hides_under_an_unwritable_pixel_cannot_steer_the_quilt():
    writable = _holed(16, 16)
    target, pixels, scoring, valid = _rgb_case(30)
    loud, quiet = target.copy(), target.copy()
    loud[~writable] = (255, 0, 255)
    quiet[~writable] = (0, 0, 0)
    arguments = dict(patch_size=6, structure=60, passes=2, seed=1)
    np.testing.assert_array_equal(
        transfer(loud, writable, pixels, scoring, valid, **arguments),
        transfer(quiet, writable, pixels, scoring, valid, **arguments),
    )


def test_a_seed_repeats_and_another_seed_differs_once_candidates_are_drawn():
    target, pixels, scoring, valid = _rgb_case(40)
    writable = np.ones((16, 16), dtype=bool)

    def run(seed, candidates=5):
        return transfer(target, writable, pixels, scoring, valid, patch_size=6, seed=seed,
                        candidates=candidates)

    np.testing.assert_array_equal(run(1), run(1))
    assert not np.array_equal(run(1), run(2))
    # With every candidate scored the seed has no say.
    np.testing.assert_array_equal(run(1, 4096), run(2, 4096))


def test_every_written_value_is_a_valid_style_pixel():
    target, pixels, scoring, valid = _rgb_case(50, stripe=True)
    writable = _inset(16, 16)
    out = transfer(target, writable, pixels, scoring, valid, patch_size=6, passes=3)
    allowed = {tuple(pixel) for pixel in pixels[valid].tolist()}
    assert {tuple(pixel) for pixel in out[writable].tolist()} <= allowed


def test_progress_counts_exactly_the_blocks_that_hold_a_writable_pixel():
    target, pixels, scoring, valid = _rgb_case(60)
    writable = np.zeros((16, 16), dtype=bool)
    writable[0:3, 0:3] = True
    writable[12:16, 13:16] = True
    recorder = RecordingProgress()
    transfer(target, writable, pixels, scoring, valid, patch_size=6, passes=2, progress=recorder)
    totals = {total for _done, total, _note in recorder.calls}
    assert len(totals) == 1
    assert [done for done, _total, _note in recorder.calls] == list(range(1, totals.pop() + 1))
    # The two far corners leave the blocks between them unscored.
    assert len(recorder.calls) < estimate_blocks(Rect(0, 0, 16, 16), 6, 2)


@pytest.mark.parametrize(
    "size, patch, passes", [((16, 16), 6, 2), ((13, 11), 4, 3), ((5, 40), 24, 1)]
)
def test_the_estimate_is_the_block_count_of_a_fully_writable_rect(size, patch, passes):
    height, width = size
    target = _noise((height, width, 3), 70)
    style = _noise((30, 30, 3), 71)
    recorder = RecordingProgress()
    transfer(target, np.ones(size, dtype=bool), style, style, np.ones((30, 30), dtype=bool),
             patch_size=patch, passes=passes, progress=recorder, candidates=4)
    assert len(recorder.calls) == estimate_blocks(Rect(3, 9, width, height), patch, passes)


def test_cancelling_stops_within_one_block():
    target, pixels, scoring, valid = _rgb_case(80)
    writable = np.ones((16, 16), dtype=bool)
    with pytest.raises(Cancelled):
        transfer(target, writable, pixels, scoring, valid, patch_size=6, progress=CancelAfter(3))

    token = CancelToken()

    class SetOnThird(RecordingProgress):
        def report(self, done, total, note=""):
            super().report(done, total, note)
            if done == 3:
                token.cancel()

    watcher = SetOnThird()
    with cancel_scope(token), pytest.raises(Cancelled):
        transfer(target, writable, pixels, scoring, valid, patch_size=6, progress=watcher)
    assert len(watcher.calls) == 3


def test_a_style_with_no_whole_visible_patch_is_refused():
    target = _noise((16, 16, 3), 90)
    writable = np.ones((16, 16), dtype=bool)
    small = _noise((5, 12, 3), 91)
    with pytest.raises(NoStylePatch):
        transfer(target, writable, small, small, np.ones((5, 12), dtype=bool), patch_size=6)
    assert not has_style_patch(np.ones((5, 12), dtype=bool), 6)

    style = _noise((12, 12, 3), 92)
    holed = np.ones((12, 12), dtype=bool)
    holed[::5, ::5] = False
    assert not has_style_patch(holed, 6)
    with pytest.raises(NoStylePatch):
        transfer(target, writable, style, style, holed, patch_size=6)
    # The same style at a patch that fits between the holes.
    assert has_style_patch(holed, 4)
    transfer(target, writable, style, style, holed, patch_size=4)


def test_nothing_writable_gives_an_empty_result_without_reading_the_style():
    target = _noise((8, 8, 3), 95)
    style = _noise((2, 2, 3), 96)
    out = transfer(target, np.zeros((8, 8), dtype=bool), style, style, np.zeros((2, 2), dtype=bool))
    assert out.shape == (8, 8, 3) and not out.any()


def test_a_flat_target_and_a_flat_style_still_quilt():
    """No spread on either side: the brightness remap has nothing to divide by."""
    target = np.full((12, 12, 3), 90, dtype=np.uint8)
    style = _noise((10, 10, 3), 97)
    flat = np.full((10, 10, 3), 200, dtype=np.uint8)
    writable = np.ones((12, 12), dtype=bool)
    valid = np.ones((10, 10), dtype=bool)
    with np.errstate(all="raise"):
        transfer(target, writable, style, style, valid, patch_size=4)
        out = transfer(target, writable, flat, flat, valid, patch_size=4)
    assert (out == 200).all()


def test_pass_sizes_and_weights():
    assert [pass_geometry(12, i) for i in range(3)] == [(12, 4, 8), (8, 2, 6), (5, 2, 3)]
    assert [pass_geometry(4, i) for i in range(3)] == [(4, 2, 2)] * 3
    assert pass_geometry(24, 0) == (24, 8, 16)
    # One pass uses Structure directly; several ramp up to it from 5.
    assert coherence_weight(60, 0, 1) == 40
    assert [coherence_weight(60, i, 3) for i in range(3)] == [5, 22, 40]
    assert [coherence_weight(95, i, 2) for i in range(2)] == [5, 5]


@pytest.mark.parametrize("override", [
    {"patch_size": 3}, {"patch_size": 25}, {"structure": 96}, {"structure": -1},
    {"passes": 0}, {"passes": 4}, {"candidates": 0},
])
def test_out_of_range_settings_are_refused(override):
    target, pixels, scoring, valid = _rgb_case(99)
    with pytest.raises(ValueError):
        transfer(target, np.ones((16, 16), dtype=bool), pixels, scoring, valid, **override)


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    patch=st.integers(4, 7),
    passes=st.integers(1, 3),
    structure=st.integers(0, 95),
    candidates=st.sampled_from([3, 4096]),
)
def test_any_quilt_copies_only_valid_style_pixels_and_fills_every_writable_one(
    seed, patch, passes, structure, candidates,
):
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 256, size=(14, 15, 3), dtype=np.uint8)
    plane = rng.integers(1, 6, size=(11, 12, 1), dtype=np.uint8)
    palette = rng.integers(0, 256, size=(6, 3), dtype=np.uint8)
    valid = rng.random((11, 12)) > 0.03
    valid[:7, :7] = True
    writable = rng.random((14, 15)) > 0.3
    out = transfer(target, writable, plane, palette[plane[:, :, 0]], valid, patch_size=patch,
                   passes=passes, structure=structure, seed=seed, candidates=candidates)
    # 0 is in no style pixel, so a writable pixel left unwritten would show.
    assert set(np.unique(out[writable]).tolist()) <= set(np.unique(plane[valid]).tolist())
    assert not out[~writable].any()


def _digest_inputs():
    """Three fixed runs whose output bytes are pinned below: an indexed plane,
    truecolour with transparent style pixels, and a selection-shaped writable."""
    rng = np.random.default_rng(423)
    palette = rng.integers(0, 256, size=(16, 3), dtype=np.uint8)
    plane = rng.integers(0, 16, size=(40, 40, 1), dtype=np.uint8)
    target = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
    indexed = (target, np.ones((48, 48), dtype=bool), plane, palette[plane[:, :, 0]],
               np.ones((40, 40), dtype=bool))
    rgba = rng.integers(0, 256, size=(40, 40, 4), dtype=np.uint8)
    rgba[5:12, 20:30, 3] = 0
    truecolour = (target, np.ones((48, 48), dtype=bool), rgba, np.ascontiguousarray(rgba[:, :, :3]),
                  rgba[:, :, 3] > 0)
    writable = np.zeros((48, 48), dtype=bool)
    yy, xx = np.mgrid[:48, :48]
    writable[(yy - 24) ** 2 + (xx - 20) ** 2 < 300] = True
    shaped = (
        target,
        writable,
        rgba,
        np.ascontiguousarray(rgba[:, :, :3]),
        np.ones((40, 40), dtype=bool),
    )
    return [("indexed", indexed), ("truecolour", truecolour), ("shaped", shaped)]


#: sha256 of `transfer`'s output bytes, recorded before its quilting primitives
#: moved to a shared module, so that move provably changed nothing.
_DIGESTS = {
    "indexed": "4d75faf2cc009426e43471e670ee0a22893e1442a4e7f862f72b33486bb49307",
    "truecolour": "25eebcc0e93a4299265cce756df05c82516377e8b22e5f2b3bc5921857d6be3e",
    "shaped": "36e61d250e1aa9c12897de592ebfd28a89330569d12cdf1a64f98c8e7d1c5052",
}


@pytest.mark.parametrize(
    "name, case", _digest_inputs(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_the_output_is_byte_identical_to_its_recorded_digest(name, case):
    import hashlib
    out = transfer(*case, patch_size=10, structure=60, passes=3, seed=7, candidates=300)
    assert hashlib.sha256(out.tobytes()).hexdigest() == _DIGESTS[name]
