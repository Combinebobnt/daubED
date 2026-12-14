"""`document_from_dds`/`load`: the codec's decoded `DdsImage` bridged onto a
`Document`, and the one-way `WRITABLE = False` contract that comes with it.

`dds_codec.decode` is exercised at length in `tests/test_dds_codec.py`; this
file is about what happens to the result once it becomes a `Document`, not
about the byte-level parsing.
"""

from __future__ import annotations

from daubed.core.document import choose_color_type, save_flatten
from daubed.core.layer import PixelKind
from daubed.io import dds_doc
from daubed.io.dds_doc import load
from tests.dds_fixtures import (
    DDPF_PALETTEINDEXED8,
    bc1_block,
    dds,
    mip_chain,
    palette_rgba,
)


def test_writable_is_false_and_the_write_contract_is_entirely_absent():
    """The other half of `tests/test_formats.py`'s contract-walk control: this
    is the concrete codec that must not stub `save`/`losses` to keep the old
    contract green."""
    assert dds_doc.WRITABLE is False
    assert not hasattr(dds_doc, "save")
    assert not hasattr(dds_doc, "losses")
    assert dds_doc.EXTENSION == ".dds"
    assert dds_doc.FORMAT_NAME


def test_cannot_write_names_the_format_for_a_user_not_a_type():
    """`formats.save_any`/`losses_for` surface this string verbatim as the
    failed-save message, so it has to read like one, not like an exception
    repr."""
    assert "DDS" in dds_doc.CANNOT_WRITE
    assert "does not write" in dds_doc.CANNOT_WRITE


def test_a_truecolour_dds_loads_as_rgba8_with_no_source_provenance(tmp_path):
    path = tmp_path / "texture.dds"
    path.write_bytes(dds())

    doc = load(path)

    assert doc.kind is PixelKind.RGBA8
    assert doc.source is None
    assert len(doc.layers) == 1
    assert doc.layers[0].name == "Background"


def test_a_palettised_dds_loads_indexed_with_indices_and_alpha_intact(tmp_path):
    """The requantisation this project refuses everywhere: a loader that
    flattened a `DDPF_PALETTEINDEXED8` surface to RGBA instead of keeping
    indices would pass every codec-level test in `test_dds_codec.py` (those
    check `DdsImage` directly) and only fail here, at the `Document` bridge."""
    indices = bytes(range(16))
    path = tmp_path / "sprite.dds"
    path.write_bytes(
        dds(
            pf_flags=DDPF_PALETTEINDEXED8,
            bit_count=8,
            masks=(0, 0, 0, 0),
            palette=palette_rgba(5),
            body=indices,
        )
    )

    doc = load(path)

    assert doc.kind is PixelKind.INDEX8
    assert doc.layers[0].pixels.tobytes() == indices
    assert doc.palette is not None
    assert doc.palette.entries[5][3] == 0  # the transparent entry, not index 0
    assert doc.save_bit_depth == 8


def test_dds_warnings_reach_the_document(tmp_path):
    """`decode`'s warnings (mip count, widened depth, block compression, and
    so on) are the whole reason this format is worth a manual sanity check
    rather than a corpus leg; they have to actually arrive on the document a
    user opened, not stay stranded on the intermediate `DdsImage`."""
    path = tmp_path / "mipped.dds"
    path.write_bytes(dds(width=8, height=8, mip_count=4, body=mip_chain(8)))

    doc = load(path)

    assert any("mip" in w for w in doc.warnings)


def test_a_dds_opened_through_the_window_shows_its_warning_on_the_status_bar(
    window, tmp_path
):
    """One step further than the document: the warning has to reach the user,
    which only the window's open path does."""
    path = tmp_path / "mipped.dds"
    path.write_bytes(dds(width=8, height=8, mip_count=4, body=mip_chain(8)))

    assert window.load_path(path, report_errors=False) is True

    assert window.document.kind is PixelKind.RGBA8
    assert "mip" in window.document.warnings[-1]
    assert window.status_message == window.document.warnings[-1]


def test_ctrl_s_on_a_dds_offers_only_writable_formats_and_leaves_the_dds_alone(
    window, tmp_path, monkeypatch, save_refusal_prompt
):
    """The real key through Qt's shortcut dispatch, then the dialog accepted
    as offered: the first filter is what Qt preselects, and the typed-in
    `.dds` name must come out as a file this program can write."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication, QMessageBox

    from daubed.io import formats
    from daubed.ui import main_window

    texture = tmp_path / "texture.dds"
    texture.write_bytes(dds())
    original = texture.read_bytes()
    assert window.load_path(texture) is True

    asked = []
    boxes = []

    def save_dialog(_parent, _caption, start, filters, *args, **kwargs):
        asked.append((start, filters, args[0] if args else None))
        return start, filters.split(";;")[0]

    # Recorded rather than raised: a raise inside a Qt slot aborts the process.
    def box(_parent, title, *args, **kwargs):
        boxes.append(title)
        return QMessageBox.Cancel

    monkeypatch.setattr(main_window, "ask_save_image_path", save_dialog)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(box))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(box))

    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_S, Qt.ControlModifier)

    assert boxes == [] and save_refusal_prompt.asked == []
    assert len(asked) == 1
    start, filters, initial = asked[0]
    assert start == str(texture)
    assert "*.dds" not in filters
    # A read-only format has no row of its own, so the dialog opens on the native one.
    assert initial == filters.split(";;")[0]
    written = list(tmp_path.glob("texture.dds.*"))
    assert len(written) == 1
    assert formats.is_writable(written[0])
    assert texture.read_bytes() == original


def test_an_opaque_compressed_dds_still_exports_to_png_as_rgb_not_rgba(tmp_path):
    """**The case that settles `source=None` rather than merely supporting
    it.** Pinning a DXT5/BC-family surface to PNG colour type 6 would pin the
    document there forever, since `choose_color_type`'s `source_type == 6`
    branch never narrows: an opaque DXT1 texture would then export as RGBA on
    every later PNG save for content that carries no alpha at all."""
    path = tmp_path / "opaque.dds"
    path.write_bytes(
        dds(
            pf_flags=0x4,  # DDPF_FOURCC
            fourcc=b"DXT1",
            bit_count=0,
            masks=(0, 0, 0, 0),
            body=bc1_block(colour_0=0xF800, colour_1=0x001F),
        )
    )

    doc = load(path)

    assert choose_color_type(doc, save_flatten(doc)) == 2
