"""Background finding: candidate colours, the sampled ring and contiguity."""

import numpy as np
import pytest

from daubed.core import background
from daubed.core.background import (
    background_mask,
    candidates_indexed,
    candidates_rgb,
    edge_samples,
    ring_samples,
    uses_table,
)
from daubed.core.palette import Palette
from daubed.core.progress import (
    NULL_PROGRESS,
    CancelAfter,
    Cancelled,
    CancelToken,
    RecordingProgress,
    cancel_scope,
)


def _chebyshev_oracle(rgb, samples, limit):
    apart = np.abs(rgb[:, :, None, :3].astype(int) - np.asarray(samples, int)[None, None, :, :3])
    return (apart.max(axis=3) <= limit).any(axis=2)


@pytest.fixture(scope="module")
def noisy():
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, (23, 29, 4), dtype=np.uint8)
    # Pin colours at the ends of the range, where a window clamps.
    rgb[0, :4, :3] = [[0, 0, 0], [255, 255, 255], [0, 255, 3], [254, 1, 128]]
    samples = np.concatenate([rgb[0, :4, :3], rng.integers(0, 256, (9, 3), dtype=np.uint8)])
    return rgb, samples


@pytest.mark.parametrize("limit", [0, 3, 17, 255])
def test_the_direct_and_table_paths_agree_with_a_chebyshev_oracle(noisy, limit):
    rgb, samples = noisy
    unique = background._unique_rows(samples)
    direct = background._candidates_direct(rgb, unique, limit, NULL_PROGRESS)
    table = background._candidates_table(rgb, unique, limit, NULL_PROGRESS)
    expected = _chebyshev_oracle(rgb, samples, limit)
    assert np.array_equal(direct, expected)
    assert np.array_equal(table, expected)
    if limit == 0:
        equal = (rgb[:, :, None, :3] == samples[None, None]).all(axis=3).any(axis=2)
        assert np.array_equal(table, equal)
    if limit == 255:
        assert table.all()


@pytest.mark.parametrize("cells", [1, 64])
def test_small_row_bands_change_no_answer(monkeypatch, noisy, cells):
    """Every other fixture fits one row band of the shipped size, so the banded
    table gather and the banded marking are only exercised here."""
    from daubed.core import components

    rgb, samples = noisy
    unique = background._unique_rows(samples)
    candidate = background._candidates_table(rgb, unique, 40, NULL_PROGRESS)
    ring = edge_samples(candidate.shape)
    whole = background_mask(candidate, ring, None, 6)
    monkeypatch.setattr(components, "BAND_CELLS", cells)
    banded = background._candidates_table(rgb, unique, 40, NULL_PROGRESS)
    assert np.array_equal(banded, _chebyshev_oracle(rgb, samples, 40))
    assert np.array_equal(background_mask(banded, ring, None, 6), whole)
    assert whole.any() and not whole.all()


def test_alpha_is_not_part_of_the_colour_compare(noisy):
    rgb, samples = noisy
    other = rgb.copy()
    other[..., 3] = 7
    assert np.array_equal(candidates_rgb(rgb, samples, 9), candidates_rgb(other, samples, 9))


def test_a_sprite_takes_the_direct_path_and_a_large_image_the_table():
    # A 128x128 border holds at most 508 distinct colours.
    assert not uses_table(508, 128 * 128)
    assert uses_table(19291, 5000 * 5000)


def test_the_public_call_routes_by_work(monkeypatch, noisy):
    rgb, samples = noisy
    taken = []
    for name in ("_candidates_direct", "_candidates_table"):
        real = getattr(background, name)
        monkeypatch.setattr(
            background, name, lambda *a, _real=real, _name=name: taken.append(_name) or _real(*a)
        )
    candidates_rgb(rgb, samples, 5)
    monkeypatch.setattr(background, "DIRECT_MAX_WORK", 0)
    candidates_rgb(rgb, samples, 5)
    assert taken == ["_candidates_direct", "_candidates_table"]


def test_invisible_pixels_are_candidates_and_no_samples_means_none(noisy):
    rgb, samples = noisy
    visible = rgb[..., 3] >= 128
    plain = candidates_rgb(rgb, samples, 4)
    got = candidates_rgb(rgb, samples, 4, visible=visible)
    assert np.array_equal(got, plain | ~visible)
    assert not candidates_rgb(rgb, np.zeros((0, 3), np.uint8), 4, visible=visible).any()


def _indexed_palette():
    return Palette(np.array([
        (10, 10, 10, 255),   # 0
        (200, 0, 0, 255),    # 1, the background
        (200, 0, 0, 255),    # 2, same colour as 1 at another index
        (205, 4, 0, 255),    # 3, near 1
        (0, 0, 200, 255),    # 4
        (200, 0, 0, 0),      # 5, transparent, the colour of 1
        (90, 90, 90, 0),     # 6, a second transparent entry
        (40, 40, 40, 128),   # 7, partly visible
    ], dtype=np.uint8), trns_length=8)


def test_indexed_limit_zero_matches_indices_not_colours():
    palette = _indexed_palette()
    indices = np.arange(256, dtype=np.uint8).reshape(16, 16)
    got = candidates_indexed(indices, [1], palette, 0)
    # Index 1, and every invisible index: 5, 6 and those past the palette's end.
    assert np.flatnonzero(got.reshape(-1)).tolist() == [1, 5, 6] + list(range(8, 256))


def test_indexed_above_zero_compares_palette_colours():
    palette = _indexed_palette()
    indices = np.arange(8, dtype=np.uint8)[None]
    assert np.flatnonzero(candidates_indexed(indices, [1], palette, 4)).tolist() == [1, 2, 5, 6]
    assert np.flatnonzero(candidates_indexed(indices, [1], palette, 5)).tolist() == [1, 2, 3, 5, 6]


def test_indexed_never_samples_an_invisible_index():
    palette = _indexed_palette()
    indices = np.arange(8, dtype=np.uint8)[None]
    # Sampling 5 (transparent, holding 1's colour) teaches nothing, so 1 stays.
    assert not candidates_indexed(indices, [5, 6, 200], palette, 10).any()
    assert np.flatnonzero(candidates_indexed(indices, [5, 7], palette, 0)).tolist() == [5, 6, 7]


@pytest.mark.parametrize("sides, cells", [
    (("top",), {(0, x) for x in range(5)}),
    (("left", "right"), {(y, x) for y in range(4) for x in (0, 4)}),
    (("top", "left", "right"),
     {(0, x) for x in range(5)} | {(y, x) for y in range(4) for x in (0, 4)}),
    (background.SIDES,
     {(y, x) for y in range(4) for x in range(5) if y in (0, 3) or x in (0, 4)}),
])
def test_the_image_border_on_the_chosen_sides(sides, cells):
    ring = edge_samples((4, 5), None, sides)
    assert set(zip(*np.nonzero(ring))) == cells
    # A filled rectangle samples its own border the same way.
    allowed = np.zeros((10, 12), dtype=bool)
    allowed[3:7, 2:7] = True
    ring = edge_samples((10, 12), allowed, sides)
    assert set(zip(*np.nonzero(ring))) == {(y + 3, x + 2) for y, x in cells}


def _scalar_boundary(allowed):
    h, w = allowed.shape
    out = np.zeros_like(allowed)
    for y, x in zip(*np.nonzero(allowed)):
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if not (0 <= ny < h and 0 <= nx < w) or not allowed[ny, nx]:
                out[y, x] = True
    return out


@pytest.mark.parametrize("seed", range(4))
def test_a_shaped_region_samples_its_whole_boundary(seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:17, 0:21]
    allowed = (yy - 8) ** 2 + (xx - rng.integers(0, 21)) ** 2 < rng.integers(20, 120)
    allowed |= rng.random(allowed.shape) < 0.15
    ring = edge_samples(allowed.shape, allowed, ("top",))
    assert np.array_equal(ring, _scalar_boundary(allowed))


def test_a_rectangle_is_judged_inside_its_own_box_and_honours_sides():
    """A filled rectangle smaller than the array is not shaped, and the ring
    is that rectangle's chosen sides; one missing corner makes it shaped."""
    allowed = np.zeros((7, 9), dtype=bool)
    allowed[2:6, 3:8] = True
    assert not background.is_shaped(allowed) and not background.is_shaped(None)
    ring = edge_samples(allowed.shape, allowed, ("top",))
    expected = np.zeros_like(allowed)
    expected[2, 3:8] = True
    assert np.array_equal(ring, expected)
    allowed[2, 3] = False
    assert background.is_shaped(allowed)
    assert np.array_equal(edge_samples(allowed.shape, allowed, ("top",)), _scalar_boundary(allowed))


def test_an_empty_region_has_no_ring():
    assert not edge_samples((3, 3), np.zeros((3, 3), dtype=bool)).any()


def test_ring_samples_skip_invisible_pixels():
    rgb = np.zeros((3, 3, 4), dtype=np.uint8)
    rgb[...] = (9, 9, 9, 255)
    rgb[0, 0] = (250, 0, 0, 0)
    ring = edge_samples((3, 3))
    assert ring_samples(rgb, ring, rgb[..., 3] > 0).tolist() == [[9, 9, 9]]
    rgb[..., 3] = 0
    assert ring_samples(rgb, ring, rgb[..., 3] > 0).shape == (0, 3)
    indices = np.array([[5, 1, 1], [1, 0, 6], [1, 1, 1]], dtype=np.uint8)
    visible = _indexed_palette().opaque_lut[indices]
    assert ring_samples(indices, ring, visible).tolist() == [1]


def _subject_with_holes():
    """Background 1 all round a subject of 0 holding background-coloured holes of 4 and 3 px."""
    image = np.ones((12, 16), dtype=np.uint8)
    image[2:10, 2:14] = 0
    image[4:6, 4:6] = 1   # 4 px
    image[4, 9:12] = 1    # 3 px
    return image


@pytest.mark.parametrize(
    "enclosed_min, holes_removed", [(None, []), (4, [4]), (3, [4, 3]), (5, [])]
)
def test_contiguity_keeps_or_removes_enclosed_areas(enclosed_min, holes_removed):
    image = _subject_with_holes()
    candidate = image == 1
    ring = edge_samples(image.shape)
    got = background_mask(candidate, ring, None, enclosed_min)
    expected = candidate.copy()
    if 4 not in holes_removed:
        expected[4:6, 4:6] = False
    if 3 not in holes_removed:
        expected[4, 9:12] = False
    assert np.array_equal(got, expected)


def test_only_components_reaching_the_sampled_sides_count():
    candidate = np.zeros((6, 6), dtype=bool)
    candidate[0, :] = True       # touches the top
    candidate[5, 1:5] = True     # touches the bottom only
    ring = edge_samples(candidate.shape, None, ("top",))
    top_row = (np.arange(6) == 0)[:, None]
    assert np.array_equal(background_mask(candidate, ring), candidate & top_row)


def test_an_allowed_region_narrows_the_result():
    candidate = np.ones((8, 8), dtype=bool)
    candidate[3:5, 3:5] = False
    allowed = np.zeros((8, 8), dtype=bool)
    allowed[1:7, 1:7] = True
    allowed[1:7, 4] = False  # a wall splits the allowed area in two
    ring = edge_samples(allowed.shape, allowed)
    got = background_mask(candidate, ring, allowed)
    assert not got[~allowed].any()
    assert np.array_equal(got, candidate & allowed)


def test_invisible_pixels_extend_the_outside_without_teaching_their_colour():
    # A red subject over a transparent area whose hidden colour is that same red,
    # with one visible row of blue along the top.
    rgb = np.zeros((9, 9, 4), dtype=np.uint8)
    rgb[...] = (220, 0, 0, 0)
    rgb[0] = (0, 0, 230, 255)
    rgb[3:7, 3:7] = (220, 0, 0, 255)
    visible = rgb[..., 3] > 0
    ring = edge_samples(rgb.shape[:2])
    samples = ring_samples(rgb, ring, visible)
    assert samples.tolist() == [[0, 0, 230]]
    candidate = candidates_rgb(rgb, samples, 20, visible=visible)
    got = background_mask(candidate, ring)
    assert np.array_equal(got, ~visible | (np.arange(9) == 0)[:, None])
    assert not got[3:7, 3:7].any()

    # With every ring pixel invisible there are no samples and no background at all.
    rgb[0, :, 3] = 0
    visible = rgb[..., 3] > 0
    samples = ring_samples(rgb, ring, visible)
    assert samples.shape == (0, 3)
    candidate = candidates_rgb(rgb, samples, 20, visible=visible)
    assert not background_mask(candidate, ring, None, 1).any()


def _reports(fn):
    recorder = RecordingProgress()
    fn(recorder)
    return len(recorder.calls)


@pytest.mark.parametrize("name, call", [
    ("table", lambda rgb, s, p: background._candidates_table(rgb, s, 6, p)),
    ("direct", lambda rgb, s, p: background._candidates_direct(rgb, s, 6, p)),
    ("background", lambda rgb, s, p: background_mask(
        rgb[..., 0] > 100, edge_samples(rgb.shape[:2]), progress=p)),
])
def test_every_report_can_cancel(noisy, name, call):
    rgb, samples = noisy
    unique = background._unique_rows(samples)
    count = _reports(lambda p: call(rgb, unique, p))
    assert count > 2
    for n in (1, 2, count // 2, count):
        stopper = CancelAfter(n)
        with pytest.raises(Cancelled):
            call(rgb, unique, stopper)


def test_indexed_reports_and_can_cancel():
    palette = _indexed_palette()
    indices = np.zeros((4, 4), dtype=np.uint8)
    with pytest.raises(Cancelled):
        candidates_indexed(indices, [1], palette, 0, progress=CancelAfter(1))


@pytest.mark.parametrize("call", [
    lambda rgb, s: background._candidates_table(rgb, s, 6, NULL_PROGRESS),
    lambda rgb, s: background._candidates_direct(rgb, s, 6, NULL_PROGRESS),
    lambda rgb, s: background_mask(rgb[..., 0] > 100, edge_samples(rgb.shape[:2])),
    lambda rgb, s: candidates_indexed(rgb[..., 0], [1, 2], _indexed_palette(), 3),
])
def test_a_preview_token_stops_each_loop(noisy, call):
    rgb, samples = noisy
    token = CancelToken()
    token.cancel()
    with cancel_scope(token), pytest.raises(Cancelled):
        call(rgb, background._unique_rows(samples))
