"""Document tests.

`validate()` gets one test per invariant rather than one test that trips
several, because it is called on both sides of every file operation and a
message that names the wrong problem is worse than no check. The layer-stack
operations are checked for `active_index` fix-up as carefully as for the
reordering itself: an index left pointing at the wrong layer is the kind of
defect that only shows up as the user editing something they weren't looking
at.

`INVALIDATED_BY["colour type change"]` is pinned here because no corpus round
trip can catch its absence: sBIT's payload length depends on colour type, and
a round trip never changes a file's colour type.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import (
    INVALIDATED_BY,
    Document,
    SourceInfo,
    blank_document,
    blank_fill_index,
    choose_color_type,
    edits_invalidating,
    save_flatten,
)
from daubed.core.flatten import flatten_indices, flatten_rgba
from daubed.core.geometry import Rect, Size
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette
from tests.ops_fixtures import adversarial_palette


def _palette(n=8, transparent=(0,)):
    rng = np.random.default_rng(5)
    rgb = bytes(rng.integers(0, 256, size=n * 3, dtype=np.uint8))
    alphas = [255] * n
    for i in transparent:
        alphas[i] = 0
    return Palette.from_rgb_bytes(rgb, bytes(alphas))


def _indexed_doc(h=4, w=4, layers=1, n=8, seed=0) -> Document:
    rng = np.random.default_rng(seed)
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(
                pixels=rng.integers(0, n, size=(h, w), dtype=np.uint8),
                name=f"L{i}",
            )
            for i in range(layers)
        ],
        palette=_palette(n=n),
    )


def _rgba_doc(h=4, w=4, layers=1, seed=0) -> Document:
    rng = np.random.default_rng(seed)
    return Document(
        size=Size(w, h),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(
                pixels=rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8),
                name=f"L{i}",
            )
            for i in range(layers)
        ],
    )


# ----------------------------------------------------------------------
# validate()
# ----------------------------------------------------------------------


def test_a_well_formed_document_validates():
    _indexed_doc().validate()
    _rgba_doc().validate()


def test_blank_document_is_a_valid_all_transparent_truecolour_document():
    doc = blank_document(Size(8, 6))
    doc.validate()  # does not raise
    assert doc.kind is PixelKind.RGBA8
    assert doc.palette is None
    assert len(doc.layers) == 1
    assert doc.layers[0].pixels.shape == (6, 8, 4)
    assert not doc.layers[0].pixels.any()
    assert doc.history.is_clean


def test_blank_document_can_fill_an_opaque_white_background_instead():
    doc = blank_document(Size(8, 6), white_background=True)
    doc.validate()  # does not raise
    pixels = doc.layers[0].pixels
    assert (pixels == [255, 255, 255, 255]).all()


def _two_whites_palette() -> Palette:
    """A partial-alpha white at a lower index than the opaque one, which is
    what makes "matched all four channels" and "matched the closest RGB"
    different answers: both sit at distance 0, so an RGB-only search takes
    the lower index and hands back an entry whose alpha is wrong. A
    near-white cannot discriminate here, since an exact white at distance 0
    wins a nearest search too."""
    entries = np.array(
        [
            [10, 20, 30, 255],
            [40, 50, 60, 255],
            [255, 255, 255, 128],  # 2: partial-alpha white
            [0, 0, 0, 0],  # 3: transparent
            [70, 80, 90, 255],
            [255, 255, 255, 255],  # 5: exact white
            [130, 140, 150, 255],
            [190, 200, 210, 255],
        ],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=4)


def test_blank_document_indexed_fills_with_the_transparent_index():
    """`adversarial_palette` puts its transparent entry at 4, not 0, so a
    blank layer left as `np.zeros` is a visible opaque colour rather than an
    accidentally-correct hole."""
    palette = adversarial_palette()
    doc = blank_document(Size(8, 6), palette=palette)
    doc.validate()  # does not raise
    assert doc.kind is PixelKind.INDEX8
    assert doc.palette is palette
    assert doc.layers[0].pixels.shape == (6, 8)
    assert (doc.layers[0].pixels == palette.transparent_index).all()
    assert doc.warnings == []


def test_blank_document_indexed_white_background_uses_the_exact_white_entry():
    palette = _two_whites_palette()
    doc = blank_document(Size(4, 3), white_background=True, palette=palette)
    doc.validate()  # does not raise
    assert (doc.layers[0].pixels == 5).all()
    assert doc.warnings == []


def test_blank_document_indexed_narrows_save_bit_depth_to_the_palette():
    """Four entries with the fill below 4 is the only shape that discriminates:
    `depth_for` gates on the entry count as well as the index, so a realistic
    256-entry palette yields 8 whatever the fill is."""
    entries = np.array(
        [
            [10, 20, 30, 255],
            [40, 50, 60, 255],
            [0, 0, 0, 0],  # 2: transparent
            [70, 80, 90, 255],
        ],
        dtype=np.uint8,
    )
    doc = blank_document(Size(5, 5), palette=Palette(entries=entries, trns_length=3))
    doc.validate()  # does not raise
    assert doc.save_bit_depth == 2


def test_blank_fill_index_falls_back_to_the_transparent_index_and_says_so():
    index, warning = blank_fill_index(adversarial_palette(), True)
    assert index == 4
    assert "no white entry" in warning


def test_blank_fill_index_warns_that_an_opaque_palette_cannot_take_layers():
    entries = np.array([[10, 20, 30, 255], [40, 50, 60, 255]], dtype=np.uint8)
    palette = Palette(entries=entries, trns_length=None)
    index, warning = blank_fill_index(palette, False)
    assert index == 0
    assert "new layers cannot be added" in warning
    doc = blank_document(Size(3, 2), palette=palette)
    assert doc.can_add_blank_layer() is False
    assert doc.warnings == [warning]


def test_validate_rejects_an_empty_layer_stack():
    doc = _indexed_doc()
    doc.layers = []
    with pytest.raises(ValueError, match="no layers"):
        doc.validate()


def test_validate_rejects_an_out_of_range_active_index():
    doc = _indexed_doc(layers=2)
    doc.active_index = 5
    with pytest.raises(ValueError, match="active_index"):
        doc.validate()


def test_validate_rejects_a_layer_of_the_wrong_size():
    doc = _indexed_doc(h=4, w=4)
    doc.layers.append(Layer(pixels=np.zeros((8, 8), dtype=np.uint8)))
    with pytest.raises(ValueError, match="document is 4x4"):
        doc.validate()


def test_validate_rejects_a_layer_of_the_wrong_kind():
    doc = _indexed_doc(h=4, w=4)
    doc.layers.append(Layer(pixels=np.zeros((4, 4, 4), dtype=np.uint8)))
    with pytest.raises(ValueError, match="uniform per document"):
        doc.validate()


def test_validate_requires_a_palette_for_an_indexed_document():
    doc = _indexed_doc()
    doc.palette = None
    with pytest.raises(ValueError, match="must have a palette"):
        doc.validate()


def test_validate_rejects_a_palette_on_a_truecolour_document():
    doc = _rgba_doc()
    doc.palette = _palette()
    with pytest.raises(ValueError, match="must not carry a palette"):
        doc.validate()


def test_validate_rejects_opacity_or_blend_on_an_indexed_layer():
    doc = _indexed_doc()
    doc.layers[0].opacity = 0.5
    with pytest.raises(ValueError, match="indexed documents do not blend"):
        doc.validate()

    doc.layers[0].opacity = 1.0
    doc.layers[0].blend_mode = BlendMode.MULTIPLY
    with pytest.raises(ValueError, match="indexed documents do not blend"):
        doc.validate()


def test_validate_rejects_a_save_bit_depth_too_small_for_the_content():
    doc = _indexed_doc(n=8)
    doc.save_bit_depth = 2  # indices go up to 7, and the palette has 8 entries
    with pytest.raises(ValueError, match="cannot represent"):
        doc.validate()


def test_validate_rejects_a_non_8_bit_truecolour_document():
    doc = _rgba_doc()
    doc.save_bit_depth = 4
    with pytest.raises(ValueError, match="must be 8"):
        doc.validate()


# ----------------------------------------------------------------------
# Bit depth
# ----------------------------------------------------------------------


def test_required_bit_depth_accounts_for_both_index_range_and_palette_length():
    doc = _indexed_doc(n=8)
    # 8 palette entries, indices 0..7 -> 3 bits is not a PNG depth, so 4.
    assert doc.required_bit_depth() == 4

    # A big palette forces 8 even when every index in use is small: the PNG
    # spec caps PLTE at 2**depth entries.
    doc.palette = _palette(n=200)
    assert doc.required_bit_depth() == 8


def test_required_bit_depth_for_a_truecolour_document_is_always_8():
    assert _rgba_doc().required_bit_depth() == 8


def test_sync_save_bit_depth_promotes_warns_and_never_narrows():
    doc = _indexed_doc(n=8)
    doc.save_bit_depth = 4
    doc.validate()

    # Paint an index that no longer fits in 4 bits.
    doc.palette = _palette(n=200)
    doc.layers[0].pixels[0, 0] = 199
    doc.layers[0].touch()

    message = doc.sync_save_bit_depth()
    assert message is not None
    assert doc.save_bit_depth == 8
    assert "sBIT" in message  # the promotion invalidates it
    assert any("promoted" in w for w in doc.warnings)
    doc.validate()

    # Idempotent, and never narrows back down.
    assert doc.sync_save_bit_depth() is None
    assert doc.save_bit_depth == 8


def test_sync_save_bit_depth_does_not_narrow_a_4bit_file_that_could_be_smaller():
    doc = _indexed_doc(n=2)
    doc.save_bit_depth = 4
    assert doc.required_bit_depth() == 1
    assert doc.sync_save_bit_depth() is None
    assert doc.save_bit_depth == 4


# ----------------------------------------------------------------------
# INVALIDATED_BY
# ----------------------------------------------------------------------


def test_colour_type_change_invalidates_sbit_hist_and_bkgd():
    """The entry the first chunk survey missed. sBIT is 3 bytes on indexed and 4
    on RGBA, so passing it verbatim across a colour type promotion writes a
    malformed PNG, and no corpus round trip can catch that, since it never
    changes a file's colour type."""
    assert set(INVALIDATED_BY["colour type change"]) == {"sBIT", "hIST", "bKGD"}


def test_edits_invalidating_is_the_inverse_view():
    assert "colour type change" in edits_invalidating("sBIT")
    assert "bit depth change" in edits_invalidating("sBIT")
    assert "greyscale depth change" in edits_invalidating("bKGD")
    assert edits_invalidating("pHYs") == ("resize",)
    assert edits_invalidating("tEXt") == ()


# ----------------------------------------------------------------------
# Layer stack operations
# ----------------------------------------------------------------------


def test_add_layer_defaults_to_above_the_active_layer_and_makes_it_active():
    doc = _indexed_doc(layers=3)
    doc.active_index = 0
    new = Layer(pixels=np.zeros((4, 4), dtype=np.uint8), name="new")
    before = doc.revision

    index = doc.add_layer(new)
    assert index == 1
    assert doc.layers[1] is new
    assert doc.active_index == 1
    assert doc.revision == before + 1
    doc.validate()


def test_add_layer_rejects_a_mismatched_size_or_kind():
    doc = _indexed_doc(h=4, w=4)
    with pytest.raises(ValueError, match="document is 4x4"):
        doc.add_layer(Layer(pixels=np.zeros((8, 8), dtype=np.uint8)))
    with pytest.raises(ValueError, match="document is index8"):
        doc.add_layer(Layer(pixels=np.zeros((4, 4, 4), dtype=np.uint8)))


def test_remove_layer_fixes_up_active_index_from_above():
    doc = _indexed_doc(layers=4)
    doc.active_index = 3
    doc.remove_layer(1)
    assert len(doc.layers) == 3
    assert doc.active_index == 2  # followed the same layer down
    doc.validate()


def test_remove_layer_clamps_active_index_when_the_top_layer_goes():
    doc = _indexed_doc(layers=3)
    doc.active_index = 2
    doc.remove_layer(2)
    assert doc.active_index == 1
    doc.validate()


def test_the_last_layer_cannot_be_removed():
    doc = _indexed_doc(layers=1)
    with pytest.raises(ValueError, match="only layer"):
        doc.remove_layer(0)


def test_move_layer_reorders_and_keeps_the_moved_layer_active():
    doc = _indexed_doc(layers=4)
    moved = doc.layers[0]
    doc.move_layer(0, 2)
    assert doc.layers[2] is moved
    assert doc.active_index == 2
    assert [layer.name for layer in doc.layers] == ["L1", "L2", "L0", "L3"]
    doc.validate()


def test_move_layer_to_its_own_slot_is_a_no_op():
    doc = _indexed_doc(layers=3)
    before = doc.revision
    doc.move_layer(1, 1)
    assert doc.revision == before


def test_duplicate_layer_inserts_a_new_uid_above_the_original():
    doc = _indexed_doc(layers=2)
    original = doc.layers[0]
    index = doc.duplicate_layer(0)

    assert index == 1
    assert doc.active_index == 1
    assert doc.layers[1].uid != original.uid
    assert np.array_equal(doc.layers[1].pixels, original.pixels)
    assert doc.layers[1].pixels is not original.pixels
    doc.validate()


def test_merge_down_on_an_indexed_pair_equals_flattening_those_two():
    doc = _indexed_doc(layers=3, seed=9)
    pair = [doc.layers[0], doc.layers[1]]
    assert doc.palette is not None
    expected = flatten_indices(pair, doc.size, doc.palette)

    merged = doc.merge_down(1)
    assert len(doc.layers) == 2
    assert np.array_equal(merged.pixels, expected)
    assert doc.layers[0] is merged
    assert doc.active_index == 0
    doc.validate()


def test_merge_down_keeps_the_lower_layers_name_and_leaves_the_result_plain():
    doc = _rgba_doc(layers=2, seed=10)
    doc.layers[0].set_name("Background")
    doc.layers[1].set_opacity(0.5)

    merged = doc.merge_down(1)
    assert merged.name == "Background"
    assert merged.opacity == 1.0
    assert merged.blend_mode is BlendMode.NORMAL
    assert merged.visible is True
    doc.validate()


def test_merge_down_bakes_in_a_hidden_top_layer_as_nothing():
    doc = _indexed_doc(layers=2, seed=11)
    bottom_before = doc.layers[0].pixels.copy()
    doc.layers[1].set_visible(False)
    merged = doc.merge_down(1)
    assert np.array_equal(merged.pixels, bottom_before)


def test_merge_down_refuses_on_the_bottom_layer():
    doc = _indexed_doc(layers=2)
    with pytest.raises(ValueError, match="nothing to merge down"):
        doc.merge_down(0)


# ----------------------------------------------------------------------
# Blank layers
# ----------------------------------------------------------------------


def test_a_blank_truecolour_layer_is_transparent_black():
    doc = _rgba_doc(layers=1, seed=30)
    layer = doc.blank_layer()
    assert layer.kind is PixelKind.RGBA8
    assert layer.size == doc.size
    assert (layer.pixels == 0).all()
    assert doc.can_add_blank_layer() is True


@pytest.mark.parametrize("transparent", [0, 3, 7])
def test_a_blank_indexed_layer_is_filled_with_the_transparent_index(transparent):
    """**Not zero.** The two coincide in plenty of palettes and differ in
    plenty of others, and where they differ a zero fill paints index 0 over the
    whole document, silently, because such a layer composites, validates and
    saves perfectly well. Parametrised past 0 for exactly that reason: a
    fixture whose transparent index is 0 cannot tell the two apart.
    """
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[transparent, 3] = 0
    doc = Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.full((3, 4), 2, dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=8),
    )
    before = save_flatten(doc)

    layer = doc.blank_layer()
    assert (layer.pixels == transparent).all()

    doc.add_layer(layer)
    doc.validate()
    # The point of the fill: an empty layer changes nothing on screen.
    assert np.array_equal(save_flatten(doc), before)


def test_a_blank_indexed_layer_is_refused_without_a_transparent_index():
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    doc = Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.full((3, 4), 2, dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=None),
    )
    assert doc.can_add_blank_layer() is False
    with pytest.raises(ValueError, match="no transparent index"):
        doc.blank_layer()


def test_blank_layers_are_named_so_two_rows_can_be_told_apart():
    doc = _rgba_doc(layers=1, seed=31)
    doc.add_layer(doc.blank_layer())
    doc.add_layer(doc.blank_layer())
    names = [layer.name for layer in doc.layers]
    assert len(names) == len(set(names))


# ----------------------------------------------------------------------
# Merge down and blend modes: the associativity guard
# ----------------------------------------------------------------------


def test_merge_down_allows_a_non_normal_pair_at_the_bottom_of_the_stack():
    """`index == 1` means the lower layer *is* the bottom, so the isolated
    pair is the true partial composite and the merge is exact even with a
    blend mode involved."""
    doc = _rgba_doc(layers=3, seed=20)
    doc.layers[1].set_blend_mode(BlendMode.MULTIPLY)
    expected = flatten_rgba([doc.layers[0], doc.layers[1]], doc.size)

    merged = doc.merge_down(1)
    assert np.array_equal(merged.pixels, expected)
    assert len(doc.layers) == 2
    doc.validate()


def test_merge_down_allows_a_normal_pair_anywhere_in_the_stack():
    """Source-over is associative, so a Normal pair collapses exactly wherever
    it sits. The guard must not refuse the case it was always able to do."""
    doc = _rgba_doc(layers=4, seed=21)
    doc.layers[0].set_blend_mode(BlendMode.SCREEN)  # beneath the pair, untouched
    expected = flatten_rgba([doc.layers[1], doc.layers[2]], doc.size)

    merged = doc.merge_down(2)
    assert np.array_equal(merged.pixels, expected)
    doc.validate()


@pytest.mark.parametrize("which", [0, 1], ids=["lower", "upper"])
def test_merge_down_refuses_a_non_normal_pair_with_layers_beneath_it(which):
    """Either side of the pair is enough. A non-Normal *upper* layer would
    blend against the lower alone instead of the real backdrop; a non-Normal
    *lower* layer would lose its relationship to everything under it.

    The whole point of this guard is that the failure it prevents is silent:
    the merge succeeds, validates and saves, and the picture is simply
    different from the one that was on screen.
    """
    doc = _rgba_doc(layers=4, seed=22)
    doc.layers[1 + which].set_blend_mode(BlendMode.OVERLAY)
    with pytest.raises(ValueError, match="not associative"):
        doc.merge_down(2)
    assert len(doc.layers) == 4  # and nothing was destroyed on the way out


def test_merge_down_refusal_is_none_wherever_the_merge_is_exact():
    """A plain pair anywhere, and a non-Normal pair resting on the bottom."""
    doc = _rgba_doc(layers=4, seed=24)
    assert doc.merge_down_refusal(1) is None
    assert doc.merge_down_refusal(3) is None

    doc.layers[1].set_blend_mode(BlendMode.MULTIPLY)
    assert doc.merge_down_refusal(1) is None


def test_merge_down_refusal_names_the_bottom_layer():
    doc = _indexed_doc(layers=2)
    assert (
        doc.merge_down_refusal(0) == "the bottom layer has nothing to merge down into"
    )


@pytest.mark.parametrize("which", [0, 1], ids=["lower", "upper"])
def test_merge_down_refusal_names_a_non_normal_pair_with_layers_beneath_it(which):
    doc = _rgba_doc(layers=4, seed=25)
    doc.layers[1 + which].set_blend_mode(BlendMode.OVERLAY)
    reason = doc.merge_down_refusal(2)
    assert reason is not None
    assert reason.startswith("cannot merge layer 2 down: a blend mode other than")
    assert "blend modes are not associative" in reason


@pytest.mark.parametrize("index", [0, 2], ids=["bottom", "blend"])
def test_merge_down_raises_exactly_what_the_refusal_query_returns(index):
    """One wording, asked two ways: a caller that checks first shows the same
    sentence the merge itself would have raised."""
    doc = _rgba_doc(layers=4, seed=26)
    doc.layers[2].set_blend_mode(BlendMode.OVERLAY)
    reason = doc.merge_down_refusal(index)
    assert reason

    with pytest.raises(ValueError) as raised:
        doc.merge_down(index)
    assert str(raised.value) == reason


def test_merge_down_refusal_is_a_query_and_changes_nothing():
    doc = _rgba_doc(layers=3, seed=27)
    doc.layers[2].set_blend_mode(BlendMode.OVERLAY)
    before = doc.revision
    assert doc.merge_down_refusal(2)
    assert doc.merge_down_refusal(1) is None
    assert doc.revision == before
    assert len(doc.layers) == 3


def test_the_refused_merge_would_genuinely_have_changed_the_picture():
    """The positive control for the guard. Without it, the refusal above could
    be protecting against nothing. This pins that the isolated pair really
    does composite to something other than the true stack.
    """
    doc = _rgba_doc(layers=3, seed=23)
    doc.layers[2].set_blend_mode(BlendMode.OVERLAY)

    truth = save_flatten(doc)
    isolated_pair = flatten_rgba([doc.layers[1], doc.layers[2]], doc.size)
    naive = Layer(pixels=isolated_pair)
    after_a_bad_merge = flatten_rgba([doc.layers[0], naive], doc.size)
    assert not np.array_equal(truth, after_a_bad_merge)


def test_set_layer_field_bumps_the_document_revision_only_on_a_real_change():
    doc = _indexed_doc(layers=2)
    before = doc.revision
    assert doc.set_layer_field(0, "visible", False) is True
    assert doc.revision == before + 1
    assert doc.set_layer_field(0, "visible", False) is False
    assert doc.revision == before + 1


def test_layer_operations_reject_an_out_of_range_index():
    doc = _indexed_doc(layers=2)
    for call in (
        lambda: doc.remove_layer(9),
        lambda: doc.duplicate_layer(9),
        lambda: doc.merge_down(9),
        lambda: doc.merge_down_refusal(9),
        lambda: doc.move_layer(9, 0),
        lambda: doc.set_layer_field(9, "visible", False),
    ):
        with pytest.raises(IndexError, match="outside"):
            call()


def test_layer_index_by_uid():
    doc = _indexed_doc(layers=3)
    assert doc.layer_index_by_uid(doc.layers[2].uid) == 2
    assert doc.layer_index_by_uid(-1) is None


# ----------------------------------------------------------------------
# save_flatten and choose_color_type
# ----------------------------------------------------------------------


def test_save_flatten_dispatches_on_kind_and_matches_core_flatten():
    doc = _indexed_doc(layers=2, seed=12)
    assert doc.palette is not None
    assert np.array_equal(
        save_flatten(doc), flatten_indices(doc.layers, doc.size, doc.palette)
    )

    rgba = _rgba_doc(layers=1, seed=13)
    # Single plain layer: the short-circuit means byte identity.
    assert save_flatten(rgba).tobytes() == rgba.layers[0].pixels.tobytes()


def test_save_flatten_accepts_a_rect():
    doc = _indexed_doc(h=8, w=8, layers=2, seed=14)
    rect = Rect(1, 2, 4, 3)
    assert save_flatten(doc, rect).shape == (3, 4)


def test_save_flatten_refuses_an_indexed_document_with_no_palette():
    doc = _indexed_doc()
    doc.palette = None
    with pytest.raises(ValueError, match="must have a palette"):
        save_flatten(doc)


def test_choose_color_type_indexed_is_always_3():
    doc = _indexed_doc()
    assert choose_color_type(doc, save_flatten(doc)) == 3


def test_choose_color_type_keeps_an_untouched_rgb_file_at_rgb():
    doc = _rgba_doc()
    doc.layers[0].pixels[:, :, 3] = 255
    doc.source = SourceInfo(color_type=2, bit_depth=8)
    assert choose_color_type(doc, save_flatten(doc)) == 2


def test_choose_color_type_promotes_rgb_to_rgba_once_alpha_is_painted():
    doc = _rgba_doc()
    doc.layers[0].pixels[:, :, 3] = 255
    doc.source = SourceInfo(color_type=2, bit_depth=8)
    doc.layers[0].pixels[0, 0, 3] = 128
    doc.layers[0].touch()
    assert choose_color_type(doc, save_flatten(doc)) == 6


def test_choose_color_type_never_narrows_an_rgba_file_that_happens_to_be_opaque():
    """Narrowing would be the same unrequested rewrite as widening, just in
    the other direction, and it would break the corpus gate outright."""
    doc = _rgba_doc()
    doc.layers[0].pixels[:, :, 3] = 255
    doc.source = SourceInfo(color_type=6, bit_depth=8)
    assert choose_color_type(doc, save_flatten(doc)) == 6


def test_choose_color_type_with_no_provenance_picks_the_narrowest_that_fits():
    doc = _rgba_doc()
    doc.layers[0].pixels[:, :, 3] = 255
    assert doc.source is None
    assert choose_color_type(doc, save_flatten(doc)) == 2

    doc.layers[0].pixels[1, 1, 3] = 0
    doc.layers[0].touch()
    assert choose_color_type(doc, save_flatten(doc)) == 6


def _grey_doc(source_type: int) -> Document:
    """Opaque, all-grey content with a greyscale source, as import builds it."""
    doc = _rgba_doc()
    pixels = doc.layers[0].pixels
    pixels[:, :, 1] = pixels[:, :, 0]
    pixels[:, :, 2] = pixels[:, :, 0]
    pixels[:, :, 3] = 255
    doc.source = SourceInfo(color_type=source_type, bit_depth=8)
    return doc


def _paint(doc: Document, rgba) -> None:
    doc.layers[0].pixels[0, 0] = rgba
    doc.layers[0].touch()


@pytest.mark.parametrize(
    "source_type,painted,expected",
    [
        (0, None, 0),
        (0, (90, 90, 90, 128), 4),
        (4, None, 4),  # never narrows away the alpha channel it arrived with
        (0, (200, 10, 10, 255), 2),
        (4, (200, 10, 10, 255), 6),  # not 2: that would narrow the alpha away
    ],
)
def test_choose_color_type_keeps_a_grey_source_grey_while_it_is(
    source_type, painted, expected
):
    doc = _grey_doc(source_type)
    if painted is not None:
        _paint(doc, painted)
    assert choose_color_type(doc, save_flatten(doc)) == expected


def test_choose_color_type_ignores_the_colour_of_an_invisible_pixel_but_not_its_alpha():
    """A fully transparent pixel's RGB is leftover the user cannot see, so it
    must not flip the file to truecolour; its alpha still needs type 4."""
    doc = _grey_doc(0)
    _paint(doc, (200, 10, 10, 0))
    assert choose_color_type(doc, save_flatten(doc)) == 4
