"""Layer tests.

Mostly about identity and change tracking rather than pixels. `uid` and
`revision` replace the display cache the layer schema originally carried, and
`render/` will key its Qt buffers off exactly that pair, so "a no-op set does
not bump revision" and "clone_content keeps the uid, duplicate does not" are
load-bearing, not incidental.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.geometry import Rect, Size
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette


def _indexed(h=4, w=6, seed=0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(h, w), dtype=np.uint8)


def _rgba(h=4, w=6, seed=0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, 4), dtype=np.uint8)


def test_kind_is_derived_from_array_rank():
    assert Layer(pixels=_indexed()).kind is PixelKind.INDEX8
    assert Layer(pixels=_rgba()).kind is PixelKind.RGBA8


def test_size_reports_width_by_height_not_array_order():
    layer = Layer(pixels=_indexed(h=7, w=3))
    assert layer.size == Size(3, 7)


def test_uid_is_unique_and_stable_across_mutation():
    a = Layer(pixels=_indexed())
    b = Layer(pixels=_indexed())
    assert a.uid != b.uid

    before = a.uid
    a.set_name("renamed")
    a.set_opacity(0.25)
    a.touch()
    assert a.uid == before


def test_uid_is_monotonic():
    first = Layer(pixels=_indexed()).uid
    second = Layer(pixels=_indexed()).uid
    assert second > first


@pytest.mark.parametrize(
    "field,value",
    [
        ("name", "new name"),
        ("visible", False),
        ("locked", True),
        ("opacity", 0.5),
        ("blend_mode", BlendMode.MULTIPLY),
        ("frame", FrameInfo(delay_ms=50)),
    ],
)
def test_each_mutator_bumps_revision_exactly_once(field, value):
    layer = Layer(pixels=_indexed())
    start = layer.revision
    assert layer.set_field(field, value) is True
    assert layer.revision == start + 1
    assert getattr(layer, field) == value


@pytest.mark.parametrize(
    "field,value",
    [
        ("name", "Layer"),
        ("visible", True),
        ("locked", False),
        ("opacity", 1.0),
        ("blend_mode", BlendMode.NORMAL),
        ("frame", None),
    ],
)
def test_a_no_op_set_does_not_bump_revision(field, value):
    """A revision bump invalidates a cached Qt buffer downstream, so setting a
    field to what it already holds must be free."""
    layer = Layer(pixels=_indexed())
    start = layer.revision
    assert layer.set_field(field, value) is False
    assert layer.revision == start


def test_named_setters_delegate_to_set_field():
    layer = Layer(pixels=_indexed())
    assert layer.set_visible(False) is True
    assert layer.visible is False
    assert layer.set_visible(False) is False
    assert layer.set_locked(True) is True
    assert layer.set_opacity(0.5) is True
    assert layer.set_blend_mode(BlendMode.SCREEN) is True
    assert layer.set_name("x") is True
    assert layer.revision == 5


def test_touch_bumps_revision_and_accepts_an_ignored_rect():
    layer = Layer(pixels=_indexed())
    layer.pixels[0, 0] = 99
    layer.touch()
    assert layer.revision == 1
    # rect is accepted now so partial invalidation lands later without a
    # signature change at every call site.
    layer.touch(Rect(0, 0, 1, 1))
    assert layer.revision == 2


def test_an_equal_frame_delay_is_a_no_op():
    """`FrameInfo` is replaced whole, so a no-op has to compare by value: a new
    object carrying the same delay must not bump the revision."""
    layer = Layer(pixels=_indexed(), frame=FrameInfo(delay_ms=80))
    start = layer.revision
    assert layer.set_field("frame", FrameInfo(delay_ms=80)) is False
    assert layer.revision == start


def test_set_field_refuses_a_bare_delay_for_frame():
    """A plain int would be stored as-is, and every codec reads `.delay_ms`."""
    layer = Layer(pixels=_indexed())
    with pytest.raises(TypeError, match="FrameInfo or None"):
        layer.set_field("frame", 100)
    assert layer.frame is None


def test_set_field_rejects_an_unknown_field():
    layer = Layer(pixels=_indexed())
    with pytest.raises(KeyError, match="not a settable scalar field"):
        layer.set_field("pixels", _indexed())


def test_clone_content_keeps_the_uid_and_deep_copies_the_pixels():
    layer = Layer(pixels=_indexed(seed=1), name="Base", opacity=0.5)
    layer.set_visible(False)
    clone = layer.clone_content()

    assert clone.uid == layer.uid
    assert clone.revision == layer.revision
    assert clone.name == "Base"
    assert clone.opacity == 0.5
    assert clone.visible is False
    assert np.array_equal(clone.pixels, layer.pixels)
    assert clone.pixels is not layer.pixels

    clone.pixels[0, 0] ^= 0xFF
    assert not np.array_equal(clone.pixels, layer.pixels)


def test_duplicate_allocates_a_new_uid_and_resets_revision():
    layer = Layer(pixels=_indexed(seed=2), name="Base")
    layer.set_opacity(0.25)
    copy = layer.duplicate()

    assert copy.uid != layer.uid
    assert copy.revision == 0
    assert copy.name == "Base copy"
    assert copy.opacity == 0.25
    assert np.array_equal(copy.pixels, layer.pixels)
    assert copy.pixels is not layer.pixels


def test_duplicate_accepts_an_explicit_name():
    layer = Layer(pixels=_indexed(), name="Base")
    assert layer.duplicate("Chosen").name == "Chosen"


def test_is_plain_normal_gates_the_flatten_short_circuit():
    layer = Layer(pixels=_indexed())
    assert layer.is_plain_normal

    layer.set_opacity(0.99)
    assert not layer.is_plain_normal
    layer.set_opacity(1.0)
    layer.set_blend_mode(BlendMode.MULTIPLY)
    assert not layer.is_plain_normal
    layer.set_blend_mode(BlendMode.NORMAL)
    layer.set_visible(False)
    assert not layer.is_plain_normal


def test_layers_compare_by_identity_not_by_content():
    pixels = _indexed(seed=3)
    a = Layer(pixels=pixels.copy(), name="same")
    b = Layer(pixels=pixels.copy(), name="same")
    assert a != b
    assert a == a
    assert len({a, b}) == 2


def test_invalid_pixel_buffers_are_rejected():
    with pytest.raises(TypeError, match="uint8"):
        Layer(pixels=np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(TypeError, match="numpy array"):
        Layer(pixels=[[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="shape"):
        Layer(pixels=np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        Layer(pixels=np.zeros((4,), dtype=np.uint8))


def test_invalid_scalars_are_rejected_at_construction_and_on_set():
    with pytest.raises(ValueError, match="opacity"):
        Layer(pixels=_indexed(), opacity=1.5)
    with pytest.raises(TypeError, match="BlendMode"):
        Layer(pixels=_indexed(), blend_mode="normal")

    layer = Layer(pixels=_indexed())
    with pytest.raises(ValueError, match="opacity"):
        layer.set_opacity(-0.1)
    with pytest.raises(TypeError, match="BlendMode"):
        layer.set_blend_mode("multiply")


def test_blend_mode_enum_declares_normal_plus_eleven():
    assert BlendMode.NORMAL.value == "normal"
    assert len(BlendMode) == 12


# ----------------------------------------------------------------------
# is_invisible: what may spare the compositor a structural recomposite
# ----------------------------------------------------------------------


def _palette_transparent_at(*indices: int) -> Palette:
    entries = np.full((8, 4), 200, dtype=np.uint8)
    entries[:, 3] = 255
    for index in indices:
        entries[index, 3] = 0
    return Palette(entries=entries, trns_length=8)


def test_a_blank_hidden_or_zero_opacity_rgba_layer_is_invisible():
    blank = np.zeros((4, 6, 4), dtype=np.uint8)
    blank[..., :3] = 90  # colour under zero alpha still covers nothing
    assert Layer(pixels=blank).is_invisible()
    assert Layer(pixels=_rgba(), visible=False).is_invisible()
    assert Layer(pixels=_rgba(), opacity=0.0).is_invisible()


def test_one_covered_pixel_makes_an_rgba_layer_visible():
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[3, 5, 3] = 1
    assert not Layer(pixels=pixels).is_invisible()


def test_an_indexed_layer_is_invisible_only_if_every_index_is_transparent():
    """Transparent index 5, and a second one at 2, so neither the zero fill
    nor the single-index fast path is accidentally right. Opacity does not
    count: indexed stacks ignore it."""
    palette = _palette_transparent_at(5, 2)
    uniform = np.full((4, 6), 5, dtype=np.uint8)
    assert Layer(pixels=uniform).is_invisible(palette)
    mixed = uniform.copy()
    mixed[0, 0] = 2
    assert Layer(pixels=mixed).is_invisible(palette)
    mixed[3, 5] = 0
    assert not Layer(pixels=mixed).is_invisible(palette)
    assert not Layer(pixels=np.zeros((4, 6), np.uint8)).is_invisible(palette)
    assert not Layer(pixels=mixed, opacity=0.0).is_invisible(palette)
    assert Layer(pixels=mixed, visible=False).is_invisible(palette)
