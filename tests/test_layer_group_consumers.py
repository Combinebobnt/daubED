"""Whole-stack consumers of the layer tree, checked against explicit pixels."""

from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from daubed.core import image_stats
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.io import avif_doc, jpeg_doc, ora_doc, png_codec, png_doc, webp_doc

LIGHT = (248, 248, 248, 255)
DARK = (32, 32, 32, 255)


def _under_hidden_group(kind=PixelKind.RGBA8):
    """Only the bottom layer shows; the top's own eye and its parent's are on."""
    outer = LayerGroup(next_uid(), "Hidden", visible=False)
    inner = LayerGroup(next_uid(), "Inside", parent=outer.uid)
    if kind is PixelKind.INDEX8:
        palette = Palette(np.array([LIGHT, DARK, (0, 0, 0, 0)], dtype=np.uint8))
        bottom, top = (np.full((8, 8), i, dtype=np.uint8) for i in (0, 1))
    else:
        palette = None
        bottom, top = (
            np.broadcast_to(np.array(colour, dtype=np.uint8), (8, 8, 4)).copy()
            for colour in (LIGHT, DARK)
        )
    return Document(
        size=Size(8, 8), kind=kind, palette=palette,
        layers=[Layer(bottom, "Backdrop"), Layer(top, "Top", group_uid=inner.uid)],
        layer_groups=(outer, inner),
    )


@pytest.mark.parametrize("source_pixel,visible,saved_type,saved_pixel,warning", [
    pytest.param((80, 30, 160), True, 6, (80, 30, 160, 128),
                 png_doc.RGB_GAINS_ALPHA_WARNING, id="rgb-faded"),
    pytest.param((80, 30, 160), False, 6, (0, 0, 0, 0),
                 png_doc.RGB_GAINS_ALPHA_WARNING, id="rgb-all-hidden"),
    pytest.param(80, True, 4, (80, 128), png_doc.GREY_GAINS_ALPHA_WARNING, id="grey-faded"),
    pytest.param(80, False, 4, (0, 0), png_doc.GREY_GAINS_ALPHA_WARNING, id="grey-all-hidden"),
])
def test_png_warns_then_writes_grouped_alpha(
    tmp_path, monkeypatch, source_pixel, visible, saved_type, saved_pixel, warning
):
    source = tmp_path / "opaque.png"
    Image.fromarray(np.array([[source_pixel]], dtype=np.uint8)).save(source)
    doc = png_doc.load(source)
    # Over transparency a half-opacity group yields round(255 / 2) = 128.
    # For the hidden case, leave opacity at 1 to test visibility independently.
    outer = LayerGroup(next_uid(), "Outer", visible=visible, opacity=0.5 if visible else 1.0)
    inner = LayerGroup(next_uid(), "Inner", parent=outer.uid)
    doc.layer_groups = (outer, inner)
    doc.layers[0].set_group(inner.uid)

    with monkeypatch.context() as patch:
        patch.setattr(png_doc, "save_flatten", lambda *_: pytest.fail("losses flattened"))
        assert png_doc.losses(doc) == (warning,)

    target = tmp_path / "grouped.png"
    png_doc.save(doc, target)
    decoded = png_codec.decode(target.read_bytes())
    assert decoded.color_type == saved_type
    assert tuple(decoded.pixels[0, 0]) == saved_pixel


def test_png_ignores_alpha_and_opacity_in_a_hidden_branch(tmp_path):
    path = tmp_path / "opaque.png"
    Image.fromarray(np.array([[(80, 30, 160)]], dtype=np.uint8)).save(path)
    doc = png_doc.load(path)
    outer = LayerGroup(next_uid(), "Hidden", visible=False)
    inner = LayerGroup(next_uid(), "Faded", opacity=0.5, parent=outer.uid)
    doc.layer_groups = (outer, inner)
    doc.layers.append(Layer(np.zeros((1, 1, 4), dtype=np.uint8), "Soft", group_uid=inner.uid))
    doc.validate()

    assert png_doc.losses(doc) == ()


@pytest.mark.parametrize("kind", [PixelKind.RGBA8, PixelKind.INDEX8])
def test_ora_merged_image_and_thumbnail_respect_hidden_groups(tmp_path, kind):
    path = tmp_path / "grouped.ora"
    ora_doc.save(_under_hidden_group(kind), path)
    with ZipFile(path) as archive:
        for name in (ora_doc.MERGED_MEMBER, ora_doc.THUMBNAIL_MEMBER):
            pixels = png_codec.decode(archive.read(name)).pixels
            assert np.all(pixels == LIGHT), name


@pytest.mark.parametrize("extension,codec,options,tolerance", [
    ("avif", avif_doc, {}, 4),
    ("jpg", jpeg_doc, {}, 4),
    ("webp", webp_doc, {"animated": False}, 0),
])
def test_static_indexed_export_keeps_hidden_ancestors_hidden(
    tmp_path, extension, codec, options, tolerance
):
    path = tmp_path / f"grouped.{extension}"
    codec.save(_under_hidden_group(PixelKind.INDEX8), path, **options)
    pixels = codec.load(path).layers[0].pixels
    assert np.abs(pixels[..., :3].astype(int) - LIGHT[:3]).max() <= tolerance
    assert np.all(pixels[..., 3] == 255)


def test_statistics_estimate_and_banded_sampling_of_a_grouped_stack(monkeypatch):
    doc = _under_hidden_group()
    selection = Selection.from_rect(Rect(1, 1, 3, 4))
    assert image_stats.cost_units(doc, selection=selection) == 12
    assert image_stats.cost_units(doc, selection=selection, frame=1) == 12

    monkeypatch.setattr(image_stats, "BAND_PIXELS", 3)
    composite = image_stats.compute(doc, selection=selection)
    assert composite.visible == 12
    assert composite.mean_rgba == LIGHT
    assert image_stats.compute(doc, selection=selection, frame=1).mean_rgba == DARK


def test_statistics_dialog_uses_single_layer_rate_for_one_effectively_visible_layer(qapp):
    from PyQt5.QtWidgets import QWidget

    from daubed.ui.image_stats_dialog import ImageStatsDialog

    window = QWidget()
    window.document = _under_hidden_group()
    window.canvas = SimpleNamespace(frame_view_enabled=False)
    dialog = ImageStatsDialog(window)
    try:
        dialog.rates.update({("truecolour", "single"): 0.001, ("truecolour", "stack"): 1.0})
        dialog.show()
        dialog._auto_refresh()

        assert not dialog.is_stale
        assert dialog.header.text() == "Whole image, 64 visible pixels"
        assert dialog.cells[("red", "mean")].text() == "248.0"
        assert dialog.copy_button.isEnabled()
    finally:
        dialog.close()
        window.deleteLater()
