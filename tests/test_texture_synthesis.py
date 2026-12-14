"""`daubed.core.texture_synthesis`: quilting a new texture from a sample.

The oracle below is a scalar, loop-only quilter written from the algorithm's
description: lists of ints, one cell at a time, no chunking, no masks. The
module has to match it byte for byte, which pins the layout, the scoring,
the near-best pick and all four seams at once.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import texture_synthesis
from daubed.core.progress import (
    CancelAfter,
    Cancelled,
    CancelToken,
    RecordingProgress,
    cancel_scope,
)
from daubed.core.texture_synthesis import (
    LayoutRefused,
    NoStylePatch,
    axis_origins,
    estimate_blocks,
    layout_refused,
    synthesise,
)


def _seam_columns(cost):
    """Column of the cheapest top-to-bottom path per row, leftmost on ties."""
    rows, cols = len(cost), len(cost[0])
    total = [list(cost[0])]
    for r in range(1, rows):
        total.append([
            cost[r][c] + min(total[r - 1][n] for n in (c - 1, c, c + 1) if 0 <= n < cols)
            for c in range(cols)
        ])
    column = total[-1].index(min(total[-1]))
    path = [0] * rows
    path[-1] = column
    for r in range(rows - 2, -1, -1):
        column = min((n for n in (column - 1, column, column + 1) if 0 <= n < cols),
                     key=lambda n: (total[r][n], n))
        path[r] = column
    return path


def _lead(flags):
    run = 0
    for flag in flags:
        if not flag:
            break
        run += 1
    return run


def oracle(pixels, scoring, valid, height, width, *, patch, variation, seed, wrap_x, wrap_y):
    hs, ws = valid.shape
    overlap = max(2, patch // 3)
    step = patch - overlap

    def origins(extent, wrap):
        if not wrap:
            return list(range(0, max(extent - overlap, 1), step))
        count = -(-extent // step)
        return [i * extent // count for i in range(count)]

    def cells(origin, extent, wrap):
        return [(origin + k) % extent for k in range(patch)] if wrap else [
            origin + k for k in range(patch) if origin + k < extent
        ]

    ok = valid.tolist()
    rgb = scoring.tolist()
    src = pixels.tolist()
    cands = [
        (sy, sx)
        for sy in range(hs - patch + 1)
        for sx in range(ws - patch + 1)
        if all(ok[sy + dy][sx + dx] for dy in range(patch) for dx in range(patch))
    ]
    rng = np.random.default_rng(seed) if variation else None
    out = [[[0] * pixels.shape[2] for _ in range(width)] for _ in range(height)]
    out_rgb = [[[0, 0, 0] for _ in range(width)] for _ in range(height)]
    placed = [[False] * width for _ in range(height)]
    for by in origins(height, wrap_y):
        ys = cells(by, height, wrap_y)
        for bx in origins(width, wrap_x):
            xs = cells(bx, width, wrap_x)
            h, w = len(ys), len(xs)
            was = [[placed[ys[i]][xs[j]] for j in range(w)] for i in range(h)]
            spots = [(i, j) for i in range(h) for j in range(w) if was[i][j]]
            if not spots:
                pick = int(rng.integers(len(cands))) if rng is not None else 0
            else:
                scores = [
                    sum(
                        (rgb[sy + i][sx + j][c] - out_rgb[ys[i]][xs[j]][c]) ** 2
                        for i, j in spots for c in range(3)
                    )
                    for sy, sx in cands
                ]
                best = min(scores)
                if rng is None:
                    pick = scores.index(best)
                else:
                    near = [k for k, v in enumerate(scores) if v <= best + best * variation // 100]
                    pick = near[int(rng.integers(len(near)))]
            sy, sx = cands[pick]
            new = [[True] * w for _ in range(h)]
            if all(all(line) for line in was):
                new = [[False] * w for _ in range(h)]
            elif spots:
                cost = [
                    [
                        sum(
                            (rgb[sy + i][sx + j][c] - out_rgb[ys[i]][xs[j]][c]) ** 2
                            for c in range(3)
                        )
                        if was[i][j]
                        else 0
                        for j in range(w)
                    ]
                    for i in range(h)
                ]
                full_col = [all(was[i][j] for i in range(h)) for j in range(w)]
                full_row = [all(was[i]) for i in range(h)]
                left, right = _lead(full_col), _lead(full_col[::-1])
                top, bottom = _lead(full_row), _lead(full_row[::-1])
                if left:
                    path = _seam_columns([[cost[i][j] for j in range(left)] for i in range(h)])
                    for i in range(h):
                        for j in range(left):
                            new[i][j] = new[i][j] and j >= path[i]
                if right:
                    path = _seam_columns(
                        [[cost[i][w - 1 - j] for j in range(right)] for i in range(h)]
                    )
                    for i in range(h):
                        for j in range(right):
                            new[i][w - 1 - j] = new[i][w - 1 - j] and j >= path[i]
                if top:
                    path = _seam_columns([[cost[i][j] for i in range(top)] for j in range(w)])
                    for j in range(w):
                        for i in range(top):
                            new[i][j] = new[i][j] and i >= path[j]
                if bottom:
                    path = _seam_columns(
                        [[cost[h - 1 - i][j] for i in range(bottom)] for j in range(w)]
                    )
                    for j in range(w):
                        for i in range(bottom):
                            new[h - 1 - i][j] = new[h - 1 - i][j] and i >= path[j]
            for i in range(h):
                for j in range(w):
                    if not was[i][j] or new[i][j]:
                        out[ys[i]][xs[j]] = list(src[sy + i][sx + j])
                        out_rgb[ys[i]][xs[j]] = list(rgb[sy + i][sx + j])
                        placed[ys[i]][xs[j]] = True
    return np.array(out, dtype=np.uint8)


def _noise(shape, seed, levels=None):
    values = np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)
    if levels:
        # Few distinct values, so equal scores (and the tie rule) actually occur.
        values = (values // (256 // levels) * (255 // (levels - 1))).astype(np.uint8)
    return values


def _rgb(seed, side=16, *, levels=None, holes=False):
    style = _noise((side, side, 3), seed, levels)
    valid = np.ones((side, side), dtype=bool)
    if holes:
        valid[3, 12] = False
        valid[side - 2, 1:3] = False
    return style, style, valid


def _indexed(seed, side=15):
    """Indices copied, scored on a palette whose second half repeats the first,
    so equal scores copy different bytes. The transparent index is 5, and
    invalid there, so no fixture gets index 0's zeros for free."""
    palette = np.tile(_noise((6, 3), seed), (2, 1))
    plane = np.random.default_rng(seed + 1).integers(0, 12, size=(side, side), dtype=np.uint8)
    valid = plane != 5
    valid[:9, :9] = True
    plane[:9, :9][plane[:9, :9] == 5] = 4
    return plane[:, :, None], palette[plane], valid


ORACLE_CASES = [
    pytest.param(case, size, patch, variation, seed, wrap, id=name)
    for name, case, size, patch, variation, seed, wrap in [
        ("rgb-both-v0", _rgb(1), (20, 23), 8, 0, 1, (True, True)),
        ("rgb-both-v10", _rgb(2), (20, 23), 8, 10, 4, (True, True)),
        ("rgb-none-v10", _rgb(3), (21, 17), 8, 10, 2, (False, False)),
        ("rgb-h-v100", _rgb(4, holes=True), (19, 22), 8, 100, 9, (True, False)),
        ("rgb-v-v30", _rgb(5, holes=True), (24, 19), 9, 30, 3, (False, True)),
        ("rgb-ties", _rgb(6, levels=2), (20, 20), 8, 0, 1, (True, True)),
        ("rgb-ties-v10", _rgb(7, levels=3), (20, 20), 8, 10, 1, (True, True)),
        ("e19-p9", _rgb(8, 18), (19, 19), 9, 10, 5, (True, True)),
        ("indexed-both", _indexed(9), (18, 21), 8, 10, 7, (True, True)),
        ("indexed-none-v0", _indexed(10), (17, 18), 8, 0, 7, (False, False)),
    ]
]


@pytest.mark.parametrize("case, size, patch, variation, seed, wrap", ORACLE_CASES)
def test_the_texture_matches_a_scalar_oracle(case, size, patch, variation, seed, wrap):
    pixels, scoring, valid = case
    arguments = dict(patch=patch, variation=variation, seed=seed, wrap_x=wrap[0], wrap_y=wrap[1])
    expected = oracle(pixels, scoring, valid, *size, **arguments)
    actual = synthesise(
        pixels,
        scoring,
        valid,
        *size,
        patch_size=patch,
        variation=variation,
        seed=seed,
        wrap_x=wrap[0],
        wrap_y=wrap[1],
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("variation", [0, 10])
def test_scoring_in_chunks_of_one_candidate_changes_nothing(monkeypatch, variation):
    """On the twin palette, where only the kept tie decides which bytes copy."""
    pixels, scoring, valid = _indexed(11)
    arguments = dict(patch_size=8, variation=variation, seed=3)
    whole = synthesise(pixels, scoring, valid, 20, 20, **arguments)
    monkeypatch.setattr(texture_synthesis, "CHUNK_ELEMENTS", 1)
    chunked = synthesise(pixels, scoring, valid, 20, 20, **arguments)
    np.testing.assert_array_equal(chunked, whole)
    assert np.array_equal(
        whole,
        oracle(
            pixels,
            scoring,
            valid,
            20,
            20,
            patch=8,
            variation=variation,
            seed=3,
            wrap_x=True,
            wrap_y=True,
        ),
    )


def test_every_pixel_is_a_valid_sample_pixel_never_the_transparent_one():
    pixels, scoring, valid = _indexed(12, side=24)
    for wrap in (True, False):
        out = synthesise(pixels, scoring, valid, 40, 33, patch_size=8, variation=20, seed=2,
                         wrap_x=wrap, wrap_y=not wrap)
        assert set(np.unique(out).tolist()) <= set(np.unique(pixels[valid]).tolist())
        assert 5 not in np.unique(out)


def test_a_seed_repeats_another_differs_and_variation_0_ignores_it():
    pixels, scoring, valid = _rgb(13, 24)
    def run(variation, seed):
        return synthesise(pixels, scoring, valid, 40, 40, patch_size=8,
                          variation=variation, seed=seed)

    np.testing.assert_array_equal(run(10, 4), run(10, 4))
    assert not np.array_equal(run(10, 4), run(10, 5))
    np.testing.assert_array_equal(run(0, 4), run(0, 5))


def _layout_failures(extent, patch):
    """Blocks of a wrapped 1-D layout that would land wholly on placed cells."""
    origins = axis_origins(extent, patch, True)
    placed = bytearray(extent)
    stale = []
    for origin in origins:
        end = origin + patch
        head, tail = placed[origin:min(end, extent)], placed[: max(0, end - extent)]
        if head.count(0) + tail.count(0) == 0:
            stale.append(origin)
        placed[origin:min(end, extent)] = b"\1" * (min(end, extent) - origin)
        placed[: max(0, end - extent)] = b"\1" * max(0, end - extent)
    return stale


def test_the_wrapped_layout_refusal_is_exact_over_every_size_and_patch():
    """Allowed: every block has something new to place. Refused: some block
    has nothing, or there are fewer than two blocks to wrap between."""
    wrong = []
    for patch in range(
        texture_synthesis.PATCH_SIZE_RANGE[0], texture_synthesis.PATCH_SIZE_RANGE[1] + 1
    ):
        for extent in range(texture_synthesis.SIZE_RANGE[0], texture_synthesis.SIZE_RANGE[1] + 1):
            bad = (
                bool(_layout_failures(extent, patch)) or len(axis_origins(extent, patch, True)) < 2
            )
            if bad != layout_refused(extent, patch):
                wrong.append((extent, patch))
    assert wrong == []


@pytest.mark.parametrize(
    "height, width, patch", [(16, 40, 8), (19, 19, 9), (30, 21, 10), (64, 64, 21)]
)
def test_a_two_axis_layout_gives_every_block_new_cells_and_every_later_block_a_cut(
    monkeypatch,
    height,
    width,
    patch,
):
    """The 1-D refusal covers 2-D, since a corner block's new cells are its
    new rows times its new columns. Revert: test a band with `any`."""
    assert not layout_refused(height, patch) and not layout_refused(width, patch)
    pixels, scoring, valid = _rgb(14, 24)
    seen = []
    real = texture_synthesis.seam_mask

    def recording(cand_rgb, out_rgb, was_placed):
        mask, sides = real(cand_rgb, out_rgb, was_placed)
        seen.append((bool(was_placed.all()), sides))
        return mask, sides

    monkeypatch.setattr(texture_synthesis, "seam_mask", recording)
    synthesise(pixels, scoring, valid, height, width, patch_size=patch, variation=10, seed=1)
    blocks = estimate_blocks(height, width, patch, True, True)
    assert not any(full for full, _sides in seen)
    assert sum(1 for _full, sides in seen if sides) == blocks - 1


def _blurred(seed, side=48, radius=3):
    """A spatially correlated field: on raw noise every neighbour pair differs
    alike, so a seam across the wrap would be no worse than any other step."""
    field = _noise((side + 2 * radius, side + 2 * radius, 3), seed).astype(np.float64)
    kernel = np.ones(2 * radius + 1) / (2 * radius + 1)
    for axis in (0, 1):
        field = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), axis, field)
    return np.clip(field * 3 - 255, 0, 255).astype(np.uint8)


def _wrap_ratio(image):
    """Mean squared step across the wrap edges over the mean interior step."""
    f = image.astype(np.float64)
    inner = (np.mean((f[:, 1:] - f[:, :-1]) ** 2) + np.mean((f[1:] - f[:-1]) ** 2)) / 2
    edge = (np.mean((f[:, 0] - f[:, -1]) ** 2) + np.mean((f[0] - f[-1]) ** 2)) / 2
    return edge / inner


def test_a_tileable_texture_wraps_as_smoothly_as_its_interior_and_an_untiled_one_does_not():
    """Revert: give a wrapped axis the unwrapped origins and clipped blocks."""
    style = _blurred(15)
    valid = np.ones(style.shape[:2], dtype=bool)

    def mean_ratio(wrap):
        return np.mean(
            [
                _wrap_ratio(
                    synthesise(
                        style,
                        style,
                        valid,
                        96,
                        96,
                        patch_size=16,
                        variation=10,
                        seed=seed,
                        wrap_x=wrap,
                        wrap_y=wrap,
                    )
                )
                for seed in range(1, 6)
            ]
        )

    assert mean_ratio(True) < 1.3
    assert mean_ratio(False) > 1.5


def test_progress_reports_each_block_once():
    pixels, scoring, valid = _rgb(16, 20)
    recorder = RecordingProgress()
    synthesise(pixels, scoring, valid, 30, 41, patch_size=8, wrap_x=False, progress=recorder)
    blocks = estimate_blocks(30, 41, 8, False, True)
    assert [done for done, _total, _note in recorder.calls] == list(range(1, blocks + 1))
    assert {total for _done, total, _note in recorder.calls} == {blocks}


def test_cancelling_stops_within_one_scoring_chunk(monkeypatch):
    pixels, scoring, valid = _rgb(17, 20)
    with pytest.raises(Cancelled):
        synthesise(pixels, scoring, valid, 30, 30, patch_size=8, progress=CancelAfter(2))

    monkeypatch.setattr(texture_synthesis, "CHUNK_ELEMENTS", 1)
    token = CancelToken()
    checks = []
    real = texture_synthesis.placed_ssd

    def counting(*args):
        checks.append(1)
        if len(checks) == 5:
            token.cancel()
        return real(*args)

    monkeypatch.setattr(texture_synthesis, "placed_ssd", counting)
    recorder = RecordingProgress()
    with cancel_scope(token), pytest.raises(Cancelled):
        synthesise(pixels, scoring, valid, 30, 30, patch_size=8, progress=recorder)
    # Five chunks of one candidate each: still inside the second block.
    assert len(checks) == 5
    assert len(recorder.calls) == 1


def test_a_sample_with_no_whole_valid_patch_is_refused():
    pixels, scoring, valid = _rgb(18, 20)
    valid[::7, :] = False
    with pytest.raises(NoStylePatch):
        synthesise(pixels, scoring, valid, 32, 32, patch_size=8)
    with pytest.raises(NoStylePatch):
        synthesise(pixels[:7, :7], scoring[:7, :7], valid[:7, :7].copy(), 32, 32, patch_size=8)


def test_a_wrapped_axis_too_short_for_its_patch_is_refused_and_an_unwrapped_one_is_not():
    pixels, scoring, valid = _rgb(19, 40)
    assert layout_refused(16, 16)
    with pytest.raises(LayoutRefused):
        synthesise(pixels, scoring, valid, 64, 16, patch_size=16, wrap_x=True, wrap_y=False)
    out = synthesise(pixels, scoring, valid, 64, 16, patch_size=16, wrap_x=False, wrap_y=True)
    assert out.shape == (64, 16, 3)


@pytest.mark.parametrize("override", [
    dict(height=7), dict(width=1025), dict(patch_size=7), dict(patch_size=65),
    dict(variation=-1), dict(variation=101), dict(seed=-1), dict(seed=100000),
])
def test_out_of_range_settings_are_refused(override):
    pixels, scoring, valid = _rgb(20, 20)
    arguments = dict(height=32, width=32, patch_size=8, variation=10, seed=1) | override
    with pytest.raises(ValueError):
        synthesise(pixels, scoring, valid, **arguments)


def test_a_sample_over_the_cap_is_refused():
    side = texture_synthesis.SAMPLE_MAX + 1
    style = np.zeros((side, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        synthesise(style, style, np.ones((side, 8), dtype=bool), 32, 32, patch_size=8)
