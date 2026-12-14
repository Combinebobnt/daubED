"""Bevel geometry, pixel conversion and window parity without a Qt dialog."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest

import daubed.ops.bevel as bevel_module
import daubed.ops.kernel as kernel_module
from daubed.core.document import Document
from daubed.core.flatten import flatten_indices, flatten_rgba
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import WindowPreview, preview_for, previewed_indices, previewed_window
from daubed.core.progress import Cancelled
from daubed.core.selection import Selection
from daubed.ops.bevel import BevelOperation
from daubed.ops.distance_field import distance_to_background
from daubed.ops.over_layers import apply_over_layers
from daubed.ops.provenance import apply_tagged
from daubed.render.composite_indexed import composite_indexed

GREY = (128, 128, 128, 255)
CARDINAL = {"width": 1, "angle": 0, "depth": 100}


def _doc(pixels, *, palette=None, selection=None, under=None):
    h, w = pixels.shape[:2]
    layers = [] if under is None else [Layer(pixels=under.copy(), name="Under")]
    layers.append(Layer(pixels=pixels.copy(), name="Bevel target"))
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8 if palette is None else PixelKind.INDEX8,
        layers=layers, active_index=len(layers) - 1, palette=palette, selection=selection,
    )


def _grey(w, h, *, alpha=255):
    pixels = np.full((h, w, 4), 128, dtype=np.uint8)
    pixels[..., 3] = alpha
    return pixels


def _preview(doc, values, rect=None):
    render = BevelOperation().preview_window(values, doc)
    assert render is not None
    return render(doc.rect if rect is None else rect)


def _apply(doc, values):
    return apply_tagged(BevelOperation(), doc, values)


def _nearest_squared(y, x, points):
    return min(((y - by)**2 + (x - bx)**2 for by, bx in points), default=math.inf)


def _reference(
    pixels, *, entries=None, coverage=None, source="silhouette", width=3,
    depth=75, angle=225, profile="flat", highlight_colour=(255, 255, 255, 255),
    shadow_colour=(0, 0, 0, 255), shadow_index=0, highlight_index=0,
):
    """Brute-force nearest centres and scalar shading, with no kernel or mask helpers."""
    h, w = pixels.shape[:2]
    alpha = pixels[..., 3] if entries is None else entries[pixels, 3]
    shape = alpha != 0
    if source == "selection" and coverage is not None:
        shape = shape & (coverage >= 128)
    holes = np.argwhere(~shape).tolist()

    @cache
    def height(y, x):
        if not (0 <= y < h and 0 <= x < w) or not shape[y, x]:
            return 0.0
        # On a rectangular canvas the nearest outside centre is directly across a side.
        outside = min(x + 1, w - x, y + 1, h - y)
        distance = math.sqrt(min(outside**2, _nearest_squared(y, x, holes)))
        return min(distance - 0.5, width)

    if angle % 90 == 0:
        lx, ly = ((1, 0), (0, 1), (-1, 0), (0, -1))[angle // 90]
    else:
        lx, ly = math.cos(math.radians(angle)), math.sin(math.radians(angle))

    if entries is not None:
        start = min(shadow_index, len(entries) - 1)
        end = min(highlight_index, len(entries) - 1)
        order = list(range(min(start, end), max(start, end) + 1))
        if end < start:
            order.reverse()

    out = pixels.copy()
    for y, x in np.argwhere(shape).tolist():
        amount = 255 if coverage is None else int(coverage[y, x])
        t = height(y, x) / width
        if amount == 0 or t >= 1:
            continue
        nx = height(y, x - 1) - height(y, x + 1)
        ny = height(y - 1, x) - height(y + 1, x)
        if nx == ny == 0:
            continue
        weight = {"flat": 1, "round": 1 - t, "ridge": 1 if t <= 0.5 else -1,
                  "pillow": 4 * t * (1 - t)}[profile]
        light = (nx * lx + ny * ly) / math.hypot(nx, ny) * weight * (depth / 100)
        if light == 0:
            continue
        if entries is None:
            tint = highlight_colour if light > 0 else shadow_colour
            for channel in range(3):
                before = int(pixels[y, x, channel])
                strength = abs(light) * (tint[3] / 255)
                candidate = math.floor(before + (tint[channel] - before) * strength + 0.5)
                # Equal alpha means the one coverage blend reduces to this integer RGB mix.
                out[y, x, channel] = (before * (255 - amount) + candidate * amount + 127) // 255
        else:
            index = int(pixels[y, x])
            ramp = [i for i in order if entries[i, 3] == entries[index, 3]]
            if index in ramp:
                step = math.floor(abs(light) * (len(ramp) - 1) + 0.5)
                rank = ramp.index(index) + (step if light > 0 else -step)
                out[y, x] = ramp[min(max(0, rank), len(ramp) - 1)]
    return out


@pytest.mark.parametrize("cap", [1, 2, 4])
def test_distance_transform_matches_brute_force_below_cutoff(cap):
    background = np.zeros((8, 11), dtype=bool)
    background[0, 2] = background[3, 4] = background[6, 1] = True
    centres = np.argwhere(background).tolist()
    exact = np.array([
        [math.sqrt(_nearest_squared(y, x, centres)) for x in range(background.shape[1])]
        for y in range(background.shape[0])
    ])
    got = distance_to_background(background, cap)
    in_reach = exact < cap + 0.5
    np.testing.assert_array_equal(got[in_reach], exact[in_reach])
    assert np.any(~in_reach)
    assert np.all((cap + 0.5 <= got[~in_reach]) & (got[~in_reach] <= cap + 1))
    np.testing.assert_array_equal(distance_to_background(np.zeros_like(background), cap), cap + 1)


def test_cardinal_light_reverses_at_outer_and_hole_edges():
    """Direction sign control: hole walls face into the hole, not away from it."""
    pixels = _grey(27, 21, alpha=0)
    pixels[2:19, 2:25] = GREY
    pixels[6:15, 10:17, 3] = 0
    for angle, row in ((0, [0, 128, 255, 128, 0, 128, 255]),
                       (180, [255, 128, 0, 128, 255, 128, 0])):
        values = {**CARDINAL, "angle": angle}
        got = _preview(_doc(pixels), values)
        np.testing.assert_array_equal(got[10, [2, 3, 9, 10, 17, 23, 24], 0], row)
        np.testing.assert_array_equal(got, _reference(pixels, **values))
    # Diagonal-only contact at the hole corner is still within the half-pixel band.
    assert _preview(_doc(pixels), CARDINAL)[15, 17, 0] == 37


def test_225_lights_the_top_and_left_of_a_solid_rectangle():
    pixels = _grey(19, 17, alpha=0)
    pixels[2:15, 3:16] = GREY
    values = {**CARDINAL, "angle": 225, "width": 3}
    got = _preview(_doc(pixels), values)
    np.testing.assert_array_equal(got[[2, 8, 14, 8], [9, 3, 9, 15], 0], [218, 218, 37, 37])
    np.testing.assert_array_equal(got[5:12, 6:13], pixels[5:12, 6:13])
    np.testing.assert_array_equal(got, _reference(pixels, **values))


@pytest.mark.parametrize("profile,expected", [
    ("flat", [255, 255, 255, 255, 128]),
    ("round", [239, 207, 176, 144, 128]),
    ("ridge", [255, 255, 0, 0, 128]),
    ("pillow", [184, 247, 247, 184, 128]),
])
def test_profiles_have_distinct_strengths_and_stop_at_the_fourth_pixel(profile, expected):
    pixels = _grey(25, 21, alpha=0)
    pixels[2:19, 3:22] = GREY
    values = {**CARDINAL, "width": 4, "profile": profile}
    got = _preview(_doc(pixels), values)
    np.testing.assert_array_equal(got[10, 21:16:-1, 0], expected)
    np.testing.assert_array_equal(got, _reference(pixels, **values))


def test_opaque_canvas_treats_clamped_samples_outside_as_background():
    """Absolute-validity control: no in-canvas transparent cell exists."""
    pixels = _grey(17, 13)
    doc = _doc(pixels)
    assert _apply(doc, CARDINAL)
    got = doc.layers[0].pixels
    np.testing.assert_array_equal(got[6, [0, 1, 15, 16], 0], [0, 128, 128, 255])
    np.testing.assert_array_equal(got, _reference(pixels, **CARDINAL))


def test_a_shape_ending_at_the_canvas_border_uses_both_true_edges():
    pixels = _grey(17, 15, alpha=0)
    pixels[3:13, 5:] = GREY
    got = _preview(_doc(pixels), {**CARDINAL, "source": "selection"})
    np.testing.assert_array_equal(got[7, [4, 5, 6, 15, 16], 0], [128, 0, 128, 128, 255])
    # With no selection both sources follow the same layer silhouette.
    np.testing.assert_array_equal(got, _reference(pixels, **CARDINAL))
    np.testing.assert_array_equal(got, _preview(_doc(pixels), CARDINAL))


@pytest.mark.parametrize("irregular", [False, True], ids=["rectangle", "notch"])
def test_selection_contour_is_not_the_silhouette_write_mask(irregular):
    pixels = _grey(23, 21)
    bounds = Rect(5, 4, 13, 13)
    mask = np.ones((bounds.h, bounds.w), dtype=bool)
    if irregular:
        mask[4:9, 7:] = False
    selection = Selection.from_mask(bounds, mask) if irregular else Selection.from_rect(bounds)
    coverage = np.zeros(pixels.shape[:2], dtype=np.uint8)
    coverage[bounds.slices()] = mask * 255
    doc = _doc(pixels, selection=selection)
    np.testing.assert_array_equal(_preview(doc, CARDINAL), pixels)

    values = {**CARDINAL, "source": "selection"}
    got = _preview(doc, values)
    np.testing.assert_array_equal(got[10, 4:6, 0], [128, 0])
    assert got[10, 11 if irregular else 17, 0] == 255
    np.testing.assert_array_equal(got[~coverage.astype(bool)], pixels[~coverage.astype(bool)])
    np.testing.assert_array_equal(got, _reference(pixels, coverage=coverage, **values))
    assert _apply(doc, values)
    np.testing.assert_array_equal(doc.layers[0].pixels, got)
    assert [item.description for item in doc.history.undo_items()] == ["Bevel"]
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)
    assert doc.selection is selection
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, got)
    assert doc.selection is selection


def test_silhouette_lights_from_a_layer_edge_beyond_the_selection():
    pixels = _grey(19, 17)
    pixels[:, 11:, 3] = 0
    bounds = Rect(4, 4, 6, 9)  # Last selected column 9, real background starts at 11.
    doc = _doc(pixels, selection=Selection.from_rect(bounds))
    coverage = np.zeros(pixels.shape[:2], dtype=np.uint8)
    coverage[bounds.slices()] = 255
    values = {**CARDINAL, "width": 2}
    got = _preview(doc, values)
    np.testing.assert_array_equal(got[8, 8:12, 0], [128, 255, 128, 128])
    np.testing.assert_array_equal(got, _reference(pixels, coverage=coverage, **values))


def test_selection_geometry_uses_128_not_nonzero_coverage():
    """50% contour control: if 127 enters the shape, the lit edge shifts a pixel."""
    pixels = _grey(19, 17, alpha=73)
    bounds = Rect(4, 3, 7, 11)
    coverage = np.zeros(pixels.shape[:2], dtype=np.uint8)
    coverage[bounds.slices()] = 255
    coverage[3:14, 4] = 127
    coverage[3:14, 5] = 128
    coverage[9, 5] = 255
    selection = Selection.from_coverage(bounds, coverage[bounds.slices()])
    doc = _doc(pixels, selection=selection)
    values = {**CARDINAL, "source": "selection", "angle": 180}
    got = _preview(doc, values)
    np.testing.assert_array_equal(got[8, 4:7, 0], [128, 192, 128])
    assert got[9, 5, 0] == 255  # Same edge, now with full write coverage.
    np.testing.assert_array_equal(got, _reference(pixels, coverage=coverage, **values))
    np.testing.assert_array_equal(got[..., 3], pixels[..., 3])
    assert _apply(doc, values)
    np.testing.assert_array_equal(doc.layers[0].pixels, got)


def test_selection_with_only_sub_half_coverage_has_no_bevel():
    pixels = _grey(19, 17)
    bounds = Rect(4, 3, 7, 11)
    sel = Selection.from_coverage(bounds, np.full((bounds.h, bounds.w), 127, dtype=np.uint8))
    doc = _doc(pixels, selection=sel)
    values = {**CARDINAL, "source": "selection"}
    np.testing.assert_array_equal(_preview(doc, values), pixels)
    assert not _apply(doc, values)
    assert doc.history.undo_items() == ()


def test_tint_strength_is_independent_of_layer_alpha_and_rounds_half_up():
    pixels = _grey(13, 11, alpha=0)
    pixels[2:9, 2:10] = (40, 101, 200, 73)
    pixels[6, 9] = (128, 128, 128, 1)
    values = {
        **CARDINAL, "depth": 75, "highlight_colour": (200, 22, 250, 128),
        "shadow_colour": (255, 0, 255, 0),
    }
    doc = _doc(pixels)
    assert _apply(doc, values)
    got = doc.layers[0].pixels
    np.testing.assert_array_equal(got[5, 9], [100, 71, 219, 73])
    np.testing.assert_array_equal(got[5, 2], pixels[5, 2])
    np.testing.assert_array_equal(got, _reference(pixels, **values))
    # The exact .5 tie below has even lower neighbour 164 (round-to-even is wrong).
    half = _preview(
        _doc(pixels), {**CARDINAL, "depth": 50, "highlight_colour": (255, 228, 255, 255)}
    )
    assert half[5, 9, 1] == 165  # (101 + 228) / 2 = 164.5


def test_thin_shape_and_hidden_rgb_survive_a_width_larger_than_the_component():
    pixels = np.empty((11, 13, 4), dtype=np.uint8)
    pixels[:] = (211, 78, 45, 0)
    pixels[5, 3:10] = [(128, 128, 128, a) for a in [1, 32, 93, 255, 127, 254, 5]]
    pixels[2, 7] = (128, 128, 128, 210)  # Isolated, with no outward direction.
    values = {**CARDINAL, "width": 32}
    got = _preview(_doc(pixels), values)
    np.testing.assert_array_equal(got[5, [3, 6, 9], 0], [0, 128, 255])
    np.testing.assert_array_equal(got[2, 7], pixels[2, 7])
    np.testing.assert_array_equal(got[pixels[..., 3] == 0], pixels[pixels[..., 3] == 0])
    np.testing.assert_array_equal(got, _reference(pixels, **values))


@pytest.mark.parametrize("case", ["one-pixel", "transparent", "zero-depth", "zero-area"])
def test_geometric_noops_leave_pixels_and_history_exact(case):
    pixels = _grey(1, 1) if case == "one-pixel" else _grey(9, 7)
    values = dict(CARDINAL)
    selection = None
    if case == "transparent":
        pixels[..., 3] = 0
    elif case == "zero-depth":
        values["depth"] = 0
    elif case == "zero-area":
        selection = Selection.from_rect(Rect(2, 2, 0, 0))
    doc = _doc(pixels, selection=selection)
    assert not _apply(doc, values)
    assert doc.history.undo_items() == ()
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)


def _palette():
    return Palette(np.array([
        [10, 20, 30, 255],  # 0 is visible and shares RGB with 2 and 5.
        [30, 20, 90, 96],
        [10, 20, 30, 255],
        [60, 70, 80, 160],  # No other entry shares this alpha.
        [120, 90, 50, 255],
        [10, 20, 30, 0],
        [180, 20, 90, 96],
        [170, 130, 110, 255],
        [240, 0, 80, 0],
        [220, 230, 240, 255],
    ], dtype=np.uint8), trns_length=10)


def _indexed_sprite():
    pixels = np.full((33, 17), 5, dtype=np.uint8)
    for y, index in enumerate([0, 2, 1, 6, 3, 7, 9]):
        pixels[2 + 4 * y:6 + 4 * y, 2:15] = index
    pixels[6:11, 7:10] = 5
    pixels[15:20, 7:10] = 8
    return pixels


def _rendered_alpha(doc):
    packed = np.empty((doc.size.h, doc.size.w), dtype=np.uint32)
    composite_indexed(doc.layers, doc.size, doc.palette, packed)
    return packed >> 24


def test_indexed_ramp_keeps_exact_alpha_and_skips_other_alpha_groups():
    """Equal-alpha control: the singleton at 3 cannot move, even on a lit edge."""
    palette, pixels = _palette(), _indexed_sprite()
    under = np.full_like(pixels, 5)
    under[:, :8] = 3  # Some holes reveal partial alpha below, others remain holes.
    doc = _doc(pixels, palette=palette, under=under)
    before_alpha = _rendered_alpha(doc)
    values = {**CARDINAL, "depth": 50, "shadow_index": 0, "highlight_index": 250}
    expected = _reference(pixels, entries=palette.entries, **values)
    np.testing.assert_array_equal(_preview(doc, values), expected)
    assert _apply(doc, values)
    got = doc.layers[1].pixels
    # Two opaque ranks, a same-alpha jump (1 to 6), and the singleton staying at 3.
    np.testing.assert_array_equal(got[[4, 8, 12, 16, 20, 24], 14], [4, 7, 6, 6, 3, 9])
    np.testing.assert_array_equal(got[[4, 8, 12, 16, 20, 24], 2], [0, 0, 1, 1, 3, 2])
    np.testing.assert_array_equal(got[8, [6, 7, 10]], [7, 5, 0])
    np.testing.assert_array_equal(got[16, [6, 7, 10]], [6, 8, 1])
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(palette.alphas[got], palette.alphas[pixels])
    np.testing.assert_array_equal(_rendered_alpha(doc), before_alpha)
    assert doc.palette is palette
    np.testing.assert_array_equal(doc.layers[0].pixels, under)


@pytest.mark.parametrize("shadow,highlight,depth,sample", [
    (0, 250, 25, [2, 4, 1]),  # One opaque step, not enough to move a partial-alpha index.
    (250, 0, 50, [0, 0, 1]),  # Clamp the shadow endpoint instead, without sorting direction.
])
def test_indexed_ramp_order_and_step_rounding(shadow, highlight, depth, sample):
    palette, pixels = _palette(), _indexed_sprite()
    doc = _doc(pixels, palette=palette)
    values = {**CARDINAL, "depth": depth, "shadow_index": shadow, "highlight_index": highlight}
    got = _preview(doc, values)
    np.testing.assert_array_equal(got[[4, 8, 12], 14], sample)
    if shadow > highlight:
        np.testing.assert_array_equal(got[[4, 8, 12], 2], [4, 7, 6])
    np.testing.assert_array_equal(got, _reference(pixels, entries=palette.entries, **values))


def test_outside_ramp_pixels_stay_visible_and_contribute_to_silhouette():
    palette = _palette()
    pixels = np.full((11, 13), 4, dtype=np.uint8)
    pixels[:, 10:] = 0  # Outside [2, 7], but alpha 255: no edge at column 9.
    doc = _doc(pixels, palette=palette)
    values = {**CARDINAL, "shadow_index": 2, "highlight_index": 7}
    got = _preview(doc, values)
    np.testing.assert_array_equal(got[5, [0, 9, 10, 12]], [2, 4, 0, 0])
    np.testing.assert_array_equal(got, _reference(pixels, entries=palette.entries, **values))


def test_out_of_palette_bytes_are_transparent_background_and_stay_unchanged():
    palette = _palette()
    pixels = np.full((11, 13), 4, dtype=np.uint8)
    pixels[2:9, 6] = 200  # Transparent in display, but the original byte is authoritative.
    doc = _doc(pixels, palette=palette)
    values = {**CARDINAL, "highlight_index": 250}
    alpha = _rendered_alpha(doc)
    assert alpha[5, 6] == 0
    expected = _preview(doc, values)
    np.testing.assert_array_equal(expected[5, 4:9], [4, 9, 200, 0, 4])
    assert _apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    np.testing.assert_array_equal(_rendered_alpha(doc), alpha)
    assert doc.palette is palette and doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)


@pytest.mark.parametrize("endpoints", [{}, {"shadow_index": 250, "highlight_index": 251}],
                         ids=["default", "both-clamp-to-last"])
def test_single_entry_indexed_ramp_is_a_noop(endpoints):
    pixels = _indexed_sprite()
    doc = _doc(pixels, palette=_palette())
    assert not _apply(doc, {**CARDINAL, **endpoints})
    assert doc.history.undo_items() == ()
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)


def test_one_pixel_preview_needs_the_width_plus_one_halo():
    """Halo control: Width alone misses the background four cells to the right."""
    pixels = _grey(21, 19)
    x, y = 11, 8
    pixels[y - 3, x, 3] = pixels[y, x + 4, 3] = 0
    values = {**CARDINAL, "width": 3}
    crop = Rect(x, y, 1, 1)
    expected = _reference(pixels, **values)[crop.slices()]
    # At p the height is 2.5, the last straight in-band level; nx is sqrt(10) - 3.
    np.testing.assert_array_equal(expected[0, 0], [142, 142, 142, 255])
    doc = _doc(pixels)
    np.testing.assert_array_equal(_preview(doc, values, crop), expected)
    assert _apply(doc, values)
    np.testing.assert_array_equal(doc.layers[0].pixels[crop.slices()], expected)


@pytest.mark.parametrize("indexed", [False, True], ids=["rgba", "indexed"])
def test_worker_counts_crops_and_sampled_preview_match_untiled_commit(monkeypatch, indexed):
    w, h = 319, 309
    palette = _palette() if indexed else None
    pixels = np.full((h, w), 4, dtype=np.uint8) if indexed else _grey(w, h, alpha=173)
    hole = np.s_[247:287, 244:274]
    if indexed:
        pixels[hole] = 8
    else:
        pixels[hole + (3,)] = 0

    bounds = Rect(0, 17, 307, 281)
    mask = np.ones((bounds.h, bounds.w), dtype=bool)
    mask[29:102, 249:] = False
    selection = Selection.from_mask(bounds, mask)
    values = {**CARDINAL, "width": 7, "profile": "ridge", "angle": 210,
              "source": "selection", "highlight_index": 9}
    crops = (Rect(0, 219, 29, 71), Rect(233, 223, 61, 69))

    with monkeypatch.context() as untiled:
        untiled.setattr(bevel_module, "TILE", 1024)
        doc = _doc(pixels, palette=palette, selection=selection)
        reference = _preview(doc, values)
        assert _apply(doc, values)
        np.testing.assert_array_equal(doc.layers[0].pixels, reference)
    assert np.any(reference[233, 0] != pixels[233, 0])  # True canvas edge.
    assert np.any(reference[263, 274] != pixels[263, 274])  # Hole edge past both tile boundaries.

    for workers in (1, 2):
        monkeypatch.setattr(kernel_module, "_default_workers", lambda w=workers: w)
        doc = _doc(pixels, palette=palette, selection=selection)
        render = BevelOperation().preview_window(values, doc)
        assert render is not None
        np.testing.assert_array_equal(render(doc.rect), reference)
        for crop in crops:
            np.testing.assert_array_equal(render(crop), reference[crop.slices()])
        np.testing.assert_array_equal(doc.layers[0].pixels, pixels)
        assert doc.history.undo_items() == ()
        assert _apply(doc, values)
        np.testing.assert_array_equal(doc.layers[0].pixels, reference)

    # A zoomed-out spatial preview must light the document grid before sampling it.
    doc = _doc(pixels, palette=palette, selection=selection)
    spec = preview_for(BevelOperation(), values, doc)
    assert isinstance(spec, WindowPreview) and not spec.pointwise
    crop = crops[1]
    assert np.any(reference[crop.slices()][::3, ::3] != pixels[crop.slices()][::3, ::3])
    if indexed:
        proxy, preview_palette = previewed_indices(doc, spec, crop, step=3)
        assert preview_palette is palette
        assert _apply(doc, values)
        applied = flatten_indices(doc.layers, doc.size, palette, crop)
    else:
        proxy = previewed_window(doc, spec, crop, step=3)
        assert _apply(doc, values)
        applied = flatten_rgba(doc.layers, doc.size, crop)
    np.testing.assert_array_equal(proxy, applied[::3, ::3])


@pytest.mark.parametrize("checkpoint", ["intermediate", "final"])
def test_cancel_at_a_tile_report_preserves_pixels_and_redo(monkeypatch, checkpoint):
    monkeypatch.setattr(bevel_module, "TILE", 6)
    doc = _doc(_grey(18, 18))
    before = doc.active_layer.pixels.copy()
    assert _apply(doc, CARDINAL) and doc.history.undo(doc)
    redo = doc.history.redo_items()

    class Reporter:
        def report(self, done, total, note=""):
            assert total > 1
            if done == (1 if checkpoint == "intermediate" else total):
                raise Cancelled

    with pytest.raises(Cancelled):
        BevelOperation().apply(doc, CARDINAL, Reporter())
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert not doc.history.undo_items() and doc.history.redo_items() == redo


@pytest.mark.parametrize("checkpoint", ["before", "second", "finish"])
def test_two_layer_bevel_rollback_and_one_step_undo(checkpoint):
    before = _grey(12, 12, alpha=192)
    under = before.copy()
    under[4:8, 4:8, 3] = 0
    selection = Selection.from_rect(Rect(3, 3, 7, 7))
    doc = _doc(before, under=under, selection=selection)
    values = {**CARDINAL, "source": "selection"}
    op = BevelOperation()
    assert _apply(doc, values) and doc.history.undo(doc)
    redo = doc.history.redo_items()
    original_uid = doc.active_layer.uid
    sources = (under, before)

    class Reporter:
        def report(self, done, total, note=""):
            if checkpoint == "before" and (done, note) == (0, "Layer 1 of 2"):
                raise Cancelled
            if checkpoint == "second" and (done, total, note) == (2, 2, "Layer 2 of 2"):
                assert not np.array_equal(doc.layers[0].pixels, under)
                raise Cancelled

    def apply():
        return apply_over_layers(op, doc, [0, 1], values, progress=Reporter(),
                                 describe=lambda count: f"Bevel ({count} layers)")

    if checkpoint != "finish":
        with pytest.raises(Cancelled):
            apply()
        assert not doc.history.undo_items()
        assert doc.history.redo_items() == (redo if checkpoint == "before" else ())
    else:
        spec = preview_for(op, values, doc, layers=[0, 1])
        expected = tuple(part.render(doc.rect) for part in spec.parts)
        assert apply().changed == 2
        assert [item.description for item in doc.history.undo_items()] == ["Bevel (2 layers)"]
        for layer, got, source in zip(doc.layers, expected, sources, strict=True):
            assert not np.array_equal(got, source)
            np.testing.assert_array_equal(layer.pixels, got)
        assert doc.history.undo(doc)
    for layer, source in zip(doc.layers, sources, strict=True):
        np.testing.assert_array_equal(layer.pixels, source)
    assert doc.active_layer.uid == original_uid and doc.selection is selection
