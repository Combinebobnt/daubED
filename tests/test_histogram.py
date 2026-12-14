"""`core/histogram.py`: per-channel level counts, Qt-free.

The counts are asserted as literals against hand-built documents rather than
against a second `np.bincount`, since the decisions worth pinning here (the
indexed weighting, the transparent exclusion) are exactly the ones a
self-comparison cannot see.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import histogram
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.gradient_map import channel_position
from daubed.core.histogram import (
    LUMA_ROW,
    TONE_ROWS,
    channel_histograms,
    mapped_histogram,
    position_histogram,
    tone_histograms,
)
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection


def _indexed(entries, pixels, *, trns_length=0) -> Document:
    pixels = np.asarray(pixels, dtype=np.uint8)
    h, w = pixels.shape
    palette = Palette(entries=np.asarray(entries, dtype=np.uint8), trns_length=trns_length)
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=palette,
    )


def _rgba(pixels) -> Document:
    pixels = np.asarray(pixels, dtype=np.uint8)
    h, w = pixels.shape[:2]
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def test_the_shape_and_dtype_are_fixed():
    hist = channel_histograms(_rgba(np.zeros((2, 2, 4), dtype=np.uint8)))
    assert hist.shape == (3, 256)
    assert hist.dtype == np.int64


def test_an_indexed_histogram_weights_each_entry_by_its_pixel_count():
    """Unweighted, this would be a histogram of the palette: flat for any
    uniformly sized palette whatever the image contains, and wrong in the
    exact way a Doom PLAYPAL makes worst."""
    entries = [[10, 0, 0, 255], [200, 0, 0, 255]]
    # Index 0 used three times, index 1 once.
    doc = _indexed(entries, [[0, 0], [0, 1]])
    hist = channel_histograms(doc)
    assert hist[0][10] == 3
    assert hist[0][200] == 1
    assert hist[0].sum() == 4


def test_a_fully_transparent_palette_entry_is_not_counted():
    """The asymmetry is deliberate and stated in the module docstring: an
    adjustment does rewrite those RGB values, the plot just declines to show
    a spike at whatever junk the transparent entry holds."""
    entries = [[77, 0, 0, 255], [77, 0, 0, 0]]
    doc = _indexed(entries, [[0, 1], [1, 1]], trns_length=2)
    hist = channel_histograms(doc)
    # One opaque pixel at level 77, three transparent ones also at level 77.
    assert hist[0][77] == 1


def test_a_partially_transparent_palette_entry_is_still_counted():
    entries = [[90, 0, 0, 1]]
    doc = _indexed(entries, [[0, 0]], trns_length=1)
    assert channel_histograms(doc)[0][90] == 2


def test_a_truecolour_histogram_counts_each_channel_separately():
    pixels = np.zeros((1, 2, 4), dtype=np.uint8)
    pixels[0, 0] = (10, 20, 30, 255)
    pixels[0, 1] = (10, 40, 50, 255)
    hist = channel_histograms(_rgba(pixels))
    assert hist[0][10] == 2
    assert hist[1][20] == 1
    assert hist[1][40] == 1
    assert hist[2][30] == 1
    assert hist[2][50] == 1


def test_a_fully_transparent_truecolour_pixel_is_not_counted():
    pixels = np.zeros((1, 2, 4), dtype=np.uint8)
    pixels[0, 0] = (10, 10, 10, 255)
    pixels[0, 1] = (10, 10, 10, 0)
    hist = channel_histograms(_rgba(pixels))
    assert hist[0][10] == 1


def test_a_truecolour_histogram_narrows_to_the_selection():
    pixels = np.zeros((1, 4, 4), dtype=np.uint8)
    pixels[0, :, 3] = 255
    pixels[0, 0, 0] = 10
    pixels[0, 1, 0] = 10
    pixels[0, 2, 0] = 200
    pixels[0, 3, 0] = 200
    doc = _rgba(pixels)
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 1))
    hist = channel_histograms(doc)
    assert hist[0][10] == 2
    assert hist[0][200] == 0


def test_an_explicit_selection_argument_overrides_the_documents_own():
    pixels = np.zeros((1, 4, 4), dtype=np.uint8)
    pixels[0, :, 3] = 255
    pixels[0, 2, 0] = 200
    pixels[0, 3, 0] = 200
    doc = _rgba(pixels)
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 1))
    hist = channel_histograms(doc, selection=Selection.from_rect(Rect(2, 0, 2, 1)))
    assert hist[0][200] == 2


def test_a_feathered_selection_weights_each_count_by_its_coverage():
    """Ten reds at level 10 under coverage 128 count 10 * 128/255, rounded to
    5, not the 10 the 50% shape holds; ten at level 200 under coverage 64
    count 3, not 0. The transparent pixel stays excluded. Revert: count
    through `to_mask`."""
    pixels = np.zeros((3, 10, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    pixels[0, :, 0] = 10
    pixels[1, :, 0] = 200
    pixels[2, :, 0] = 50
    pixels[2, 0, 3] = 0
    coverage = np.full((3, 10), 255, dtype=np.uint8)
    coverage[0] = 128
    coverage[1] = 64
    doc = _rgba(pixels)
    doc.selection = Selection.from_coverage(Rect(0, 0, 10, 3), coverage)

    hist = channel_histograms(doc)
    assert hist.dtype == np.int64
    assert hist[0][10] == 5
    assert hist[0][200] == 3
    assert hist[0][50] == 9

    half = Selection.from_mask(Rect(0, 0, 10, 3), coverage >= 128)
    hard = channel_histograms(doc, selection=half)
    assert (hard[0][10], hard[0][200], hard[0][50]) == (10, 0, 9)


def test_an_indexed_document_ignores_a_selection():
    """A selection on an indexed document is refused before any adjustment
    runs, so the histogram has no mask to honour and does not invent one."""
    entries = [[10, 0, 0, 255], [200, 0, 0, 255]]
    doc = _indexed(entries, [[0, 1]])
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    hist = channel_histograms(doc)
    assert hist[0][10] == 1
    assert hist[0][200] == 1


# ----------------------------------------------------------------------
# tone_histograms: the same counts plus a luma row
# ----------------------------------------------------------------------


def test_the_luma_row_weights_the_channels_the_way_luminosity_mode_does():
    """Rec.601, as `palette_ops.luma_values` has it, rounded half up: pure
    red, green and blue land at 76, 150 and 29. A channel mean would put all
    three at 85. The first three rows are `channel_histograms`' own."""
    pixels = np.zeros((1, 5, 4), dtype=np.uint8)
    pixels[0, :, 3] = 255
    pixels[0, 0, :3] = (255, 0, 0)
    pixels[0, 1, :3] = (0, 255, 0)
    pixels[0, 2, :3] = (0, 0, 255)
    pixels[0, 3, :3] = (10, 20, 30)  # 18.15
    pixels[0, 4, :3] = (10, 20, 30)
    doc = _rgba(pixels)
    hist = tone_histograms(doc)
    assert hist.shape == (len(TONE_ROWS), 256)
    assert hist.dtype == np.int64
    luma = hist[LUMA_ROW]
    assert (luma[76], luma[150], luma[29], luma[18]) == (1, 1, 1, 2)
    assert luma[85] == 0
    assert luma.sum() == 5
    assert np.array_equal(hist[:3], channel_histograms(doc))


def test_the_luma_row_leaves_out_a_transparent_entry_wherever_its_index_is():
    """The transparent index is 5 here, not 0, so a count that skipped index
    0 rather than the entries with zero alpha would show the 200 spike. Each
    opaque entry still counts once per pixel using it."""
    entries = [
        [0, 255, 0, 255],  # luma 150
        [255, 0, 0, 255],  # luma 76
        [0, 0, 255, 255],  # luma 29
        [40, 40, 40, 255],
        [90, 90, 90, 255],
        [200, 200, 200, 0],
    ]
    doc = _indexed(entries, [[5, 5, 5, 0], [1, 1, 1, 2]], trns_length=6)
    luma = tone_histograms(doc)[LUMA_ROW]
    assert luma[200] == 0
    assert (luma[150], luma[76], luma[29]) == (1, 3, 1)
    assert luma.sum() == 5


def test_the_luma_row_weights_a_feathered_selection_by_its_coverage():
    """`_weighted_histograms`' weighting, on the luma row: ten pure reds
    under coverage 128 count 5 at luma 76 (not 10), ten under 64 count 3,
    and the transparent one stays out."""
    pixels = np.zeros((3, 10, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    pixels[0, :, :3] = (255, 0, 0)
    pixels[1, :, :3] = (0, 0, 255)
    pixels[2, :, :3] = (0, 255, 0)
    pixels[2, 0, 3] = 0
    coverage = np.full((3, 10), 255, dtype=np.uint8)
    coverage[0] = 128
    coverage[1] = 64
    doc = _rgba(pixels)
    doc.selection = Selection.from_coverage(Rect(0, 0, 10, 3), coverage)
    luma = tone_histograms(doc)[LUMA_ROW]
    assert (luma[76], luma[29], luma[150]) == (5, 3, 9)


def test_the_luma_row_is_the_same_however_the_samples_are_chunked(monkeypatch):
    """The luma pass runs in chunks to bound its float64 working set. A chunk
    whose weights slipped against its samples would move counts between
    levels, so a feathered selection at a chunk size that splits it unevenly
    must count what one pass does."""
    import daubed.core.histogram as histogram

    rng = np.random.default_rng(11)
    pixels = rng.integers(0, 256, size=(9, 13, 4), dtype=np.uint8)
    pixels[..., 3] = rng.choice([0, 255], size=(9, 13))
    coverage = rng.integers(0, 256, size=(9, 13), dtype=np.uint8)
    doc = _rgba(pixels)
    doc.selection = Selection.from_coverage(Rect(0, 0, 13, 9), coverage)
    whole = tone_histograms(doc)
    monkeypatch.setattr(histogram, "_LUMA_CHUNK", 7)
    assert np.array_equal(tone_histograms(doc), whole)
    doc.selection = None
    monkeypatch.setattr(histogram, "_LUMA_CHUNK", 1 << 20)
    unselected = tone_histograms(doc)
    monkeypatch.setattr(histogram, "_LUMA_CHUNK", 5)
    assert np.array_equal(tone_histograms(doc), unselected)


def test_mapped_histogram_moves_the_counts_to_where_the_lut_sends_them():
    hist = np.zeros(256, dtype=np.int64)
    hist[10] = 5
    hist[20] = 3
    lut = np.arange(256, dtype=np.uint8)
    lut[10] = 200
    lut[20] = 200
    out = mapped_histogram(hist, lut)
    assert out[200] == 8
    assert out[10] == 0
    assert out[20] == 0
    assert out.sum() == hist.sum()


def test_mapped_histogram_through_the_identity_changes_nothing():
    hist = np.zeros(256, dtype=np.int64)
    hist[128] = 7
    out = mapped_histogram(hist, np.arange(256, dtype=np.uint8))
    assert np.array_equal(out, hist)
    assert out.dtype == np.int64


# ----------------------------------------------------------------------
# position_histogram: the same samples along a caller's axis
# ----------------------------------------------------------------------

#: Channels whose positions take different code paths, `alpha` needing RGBA.
POSITION_CHANNELS = ("luma", "hue", "cyan", "alpha")


def _positions_of(channel):
    return lambda samples: channel_position(samples, channel)


def _one_position(rgba, channel) -> int:
    return int(channel_position(np.asarray([rgba], dtype=np.uint8), channel)[0])


def _random_rgba(seed, shape=(9, 13)):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(*shape, 4), dtype=np.uint8)
    pixels[..., 3] = rng.choice([0, 1, 128, 255], size=shape)
    return pixels


def _by_hand(pixels, channel, coverage=None) -> np.ndarray:
    """Each visible pixel counted one at a time, weighted by its coverage /
    255 when given, each level rounded at the end."""
    out = np.zeros(256, dtype=np.float64)
    for (y, x), alpha in np.ndenumerate(pixels[..., 3]):
        weight = 1.0 if coverage is None else coverage[y, x] / 255.0
        if alpha and weight:
            out[_one_position(pixels[y, x], channel)] += weight
    return np.rint(out).astype(np.int64)


@pytest.mark.parametrize("channel", POSITION_CHANNELS)
def test_a_position_histogram_counts_each_visible_pixel_once(channel):
    pixels = _random_rgba(21)
    hist = position_histogram(_rgba(pixels), _positions_of(channel))
    assert hist.shape == (256,) and hist.dtype == np.int64
    assert np.array_equal(hist, _by_hand(pixels, channel))


@pytest.mark.parametrize("channel", POSITION_CHANNELS)
def test_a_position_histogram_narrows_to_a_hard_selection(channel):
    pixels = _random_rgba(22)
    mask = np.random.default_rng(23).random((9, 13)) < 0.4
    doc = _rgba(pixels)
    doc.selection = Selection.from_mask(Rect(0, 0, 13, 9), mask)
    expected = _by_hand(pixels, channel, np.where(mask, 255, 0))
    assert np.array_equal(position_histogram(doc, _positions_of(channel)), expected)
    doc.selection = None
    explicit = position_histogram(
        doc, _positions_of(channel), selection=Selection.from_mask(Rect(0, 0, 13, 9), mask)
    )
    assert np.array_equal(explicit, expected)


@pytest.mark.parametrize("channel", POSITION_CHANNELS)
def test_a_position_histogram_weights_a_feathered_selection(channel):
    """Coverage / 255 per pixel, rounded per level. Reddens if the weights
    are dropped and the feathered selection counts as its hard shape."""
    pixels = _random_rgba(24)
    coverage = np.random.default_rng(25).integers(0, 256, size=(9, 13), dtype=np.uint8)
    coverage[0] = 0
    doc = _rgba(pixels)
    doc.selection = Selection.from_coverage(Rect(0, 0, 13, 9), coverage)
    expected = _by_hand(pixels, channel, coverage)
    assert np.array_equal(position_histogram(doc, _positions_of(channel)), expected)


@pytest.mark.parametrize("channel", POSITION_CHANNELS)
def test_an_indexed_position_histogram_counts_each_pixels_entry(channel):
    """The transparent index is 5, not 0, and its RGB lands where nothing
    else does, so leaving out index 0 instead of the zero-alpha entry shows
    as a count. A selection is ignored, as `channel_histograms` ignores it."""
    rng = np.random.default_rng(26)
    entries = rng.integers(0, 256, size=(8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[2, 3] = 40
    entries[5] = (255, 0, 255, 0)
    pixels = rng.integers(0, 8, size=(6, 7), dtype=np.uint8)
    pixels[0, :3] = 5
    doc = _indexed(entries, pixels, trns_length=8)
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    expected = np.zeros(256, dtype=np.int64)
    for index in pixels.flat:
        if entries[index, 3]:
            expected[_one_position(entries[index], channel)] += 1
    hist = position_histogram(doc, _positions_of(channel))
    assert np.array_equal(hist, expected)
    assert hist.sum() == np.count_nonzero(pixels != 5)


def test_a_position_histogram_of_nothing_is_empty():
    doc = _rgba(np.zeros((3, 3, 4), dtype=np.uint8))
    assert not position_histogram(doc, _positions_of("hue")).any()
    doc.selection = Selection.from_rect(Rect(0, 0, 0, 0))
    assert position_histogram(doc, _positions_of("hue")).shape == (256,)


# ----------------------------------------------------------------------
# position_histogram's limit: a plot's sample
# ----------------------------------------------------------------------

SELECTION_KINDS = ("none", "hard", "feathered")


def _selection_of(kind, shape):
    """A selection of about half of `shape`, in no rectangle, or None. Its
    feathered coverage is 0 or high, so `to_mask` is exactly what it selects."""
    h, w = shape
    if kind == "none":
        return None
    rng = np.random.default_rng(27)
    if kind == "hard":
        return Selection.from_mask(Rect(0, 0, w, h), rng.random(shape) < 0.5)
    coverage = rng.integers(200, 256, size=shape, dtype=np.uint8)
    coverage[rng.random(shape) < 0.5] = 0
    return Selection.from_coverage(Rect(0, 0, w, h), coverage)


def _spy(channel="red"):
    """A `positions_of` for `channel`, and the sample arrays it has been handed."""
    seen = []

    def positions_of(samples):
        seen.append(samples.copy())
        return channel_position(samples, channel)

    return positions_of, seen


@pytest.mark.parametrize("kind", SELECTION_KINDS)
def test_a_limit_at_or_above_the_visible_count_changes_nothing(kind):
    pixels = _random_rgba(28)
    selection = _selection_of(kind, pixels.shape[:2])
    positions_of, seen = _spy()
    exact = position_histogram(_rgba(pixels), positions_of, selection=selection)
    visible = len(seen[0])
    for limit in (visible, visible + 1):
        hist = position_histogram(_rgba(pixels), positions_of, selection=selection, limit=limit)
        assert np.array_equal(hist, exact)


def test_an_indexed_position_histogram_ignores_a_limit():
    entries = np.asarray([[i * 30, 0, 0, 255] for i in range(8)], dtype=np.uint8)
    pixels = np.random.default_rng(29).integers(0, 8, size=(6, 7), dtype=np.uint8)
    doc = _indexed(entries, pixels)
    exact = position_histogram(doc, _positions_of("red"))
    assert np.array_equal(position_histogram(doc, _positions_of("red"), limit=1), exact)


@pytest.mark.parametrize("kind", SELECTION_KINDS)
def test_a_limit_reads_exactly_that_many_samples(kind):
    pixels = _random_rgba(30)
    positions_of, seen = _spy()
    selection = _selection_of(kind, pixels.shape[:2])
    position_histogram(_rgba(pixels), positions_of, selection=selection, limit=5)
    assert [len(samples) for samples in seen] == [5]


@pytest.mark.parametrize("kind", SELECTION_KINDS)
def test_a_limit_never_reads_a_pixel_the_count_leaves_out(kind):
    """Everything left out holds red 255 and nothing counted does, so a pick
    taken before the filters shows as a sample."""
    shape = (40, 40)
    rng = np.random.default_rng(31)
    pixels = rng.integers(0, 200, size=(*shape, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    pixels[rng.random(shape) < 0.3] = (255, 0, 255, 0)
    selection = _selection_of(kind, shape)
    if selection is not None:
        pixels[~selection.to_mask(Size(*shape[::-1]))] = (255, 0, 255, 255)
    positions_of, seen = _spy()
    position_histogram(_rgba(pixels), positions_of, selection=selection, limit=200)
    assert len(seen[0]) == 200
    assert (seen[0][:, 0] != 255).all()


def test_the_picks_repeat_across_calls_and_channels():
    pixels = _random_rgba(32, shape=(30, 30))
    red, seen_red = _spy("red")
    hue, seen_hue = _spy("hue")
    for positions_of in (red, red, hue):
        position_histogram(_rgba(pixels), positions_of, limit=50)
    assert np.array_equal(seen_red[0], seen_red[1])
    assert np.array_equal(seen_red[0], seen_hue[0])


def test_a_stripe_does_not_alias_against_the_picks():
    """Every 13th column red, read at a limit of one pixel in 13, the case a
    stride of 13 lands on every time: one such drew the whole bar wrong."""
    pixels = np.zeros((780, 780, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    pixels[:, ::13, 0] = 255
    limit = 780 * 780 // 13
    hist = position_histogram(_rgba(pixels), _positions_of("red"), limit=limit)
    share, expected = hist[255] / limit, 1 / 13
    assert abs(share - expected) < 5 * np.sqrt(expected * (1 - expected) / limit)


@pytest.mark.parametrize("channel", ("red", "luma", "cyan", "saturation", "hue"))
def test_the_strips_limit_draws_within_two_pixels(channel):
    """Against the exact count, at the strip's 13 px bars and through the
    scale the bars are painted to."""
    from daubed.ui.histogram_view import bar_scale

    def drawn(counts):
        return np.rint(np.minimum(counts / bar_scale(counts), 1.0) * 13)

    pixels = np.random.default_rng(5).integers(0, 256, size=(1024, 1024, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    doc = _rgba(pixels)
    exact = position_histogram(doc, _positions_of(channel))
    sampled = position_histogram(doc, _positions_of(channel), limit=histogram.PLOT_SAMPLES)
    assert np.abs(drawn(sampled) - drawn(exact)).max() <= 2
