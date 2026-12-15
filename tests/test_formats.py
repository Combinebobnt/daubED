"""Extension -> codec dispatch, and the filter strings the dialogs are built
from.

Qt-free on purpose, which is the whole reason the table lives in `io/` rather
than in the window: what the program can read and write is a fact about the
codecs, and a filter naming a format they do not handle is a lie about what
works. Tested headless so that stays checkable without a widget.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import (
    apng_doc,
    art_doc,
    avif_doc,
    bmp_doc,
    cur_doc,
    daub_doc,
    flat_doc,
    formats,
    gif_doc,
    ico_doc,
    jpeg_doc,
    miptex_doc,
    ora_doc,
    pcx_doc,
    picture_doc,
    png_doc,
    spr_doc,
    tga_doc,
    tiff_doc,
    webp_doc,
)
from daubed.io.formats import UnknownFormatError
from daubed.io.refusal import SaveRefusal
from tests import past_end_fixtures as pef
from tests import timing_fixtures as tf


def a_document(layers: int = 2) -> Document:
    return Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=np.zeros((3, 4, 4), dtype=np.uint8), name=f"Layer {n}")
            for n in range(layers)
        ],
    )


@pytest.mark.parametrize(
    "name,module",
    [
        ("a.png", png_doc),
        ("a.daub", daub_doc),
        ("a.ora", ora_doc),
        ("a.bmp", bmp_doc),
        ("a.tga", tga_doc),
        ("a.pcx", pcx_doc),
        ("a.tif", tiff_doc),
        ("a.tiff", tiff_doc),
        ("a.ico", ico_doc),
        ("a.cur", cur_doc),
        ("a.apng", apng_doc),
        ("a.gif", gif_doc),
        ("a.jpg", jpeg_doc),
        ("a.jpeg", jpeg_doc),
        ("a.webp", webp_doc),
        ("a.avif", avif_doc),
        ("a.lmp", picture_doc),
        ("a.flat", flat_doc),
        ("a.mip", miptex_doc),
        ("a.spr", spr_doc),
        ("a.art", art_doc),
        ("A.PNG", png_doc),
        ("A.DAUB", daub_doc),
        ("A.ORA", ora_doc),
        ("A.BMP", bmp_doc),
        ("A.TGA", tga_doc),
        ("A.PCX", pcx_doc),
        ("A.TIF", tiff_doc),
        ("A.TIFF", tiff_doc),
        ("A.ICO", ico_doc),
        ("A.CUR", cur_doc),
        ("A.APNG", apng_doc),
        ("A.GIF", gif_doc),
        ("A.JPG", jpeg_doc),
        ("A.JPEG", jpeg_doc),
        ("A.WEBP", webp_doc),
        ("A.AVIF", avif_doc),
        ("A.LMP", picture_doc),
        ("A.FLAT", flat_doc),
        ("A.MIP", miptex_doc),
        ("A.SPR", spr_doc),
        ("A.ART", art_doc),
    ],
)
def test_the_extension_picks_the_codec_case_insensitively(name, module):
    assert formats.codec_for(name) is module


def test_an_unknown_extension_is_refused_rather_than_defaulting_to_png():
    """A silent default is how a document ends up saved in a format its name
    does not claim, and the user finds out when something else fails to open
    it."""
    # A deliberately non-image extension, so adding a format never turns this
    # test's own example into a format the program handles.
    with pytest.raises(UnknownFormatError, match="not a format daubED handles"):
        formats.codec_for("sprite.txt")


def test_a_name_with_no_extension_at_all_is_refused():
    with pytest.raises(UnknownFormatError):
        formats.codec_for("sprite")


def test_save_any_and_load_any_agree_on_every_format(tmp_path):
    for name in (
        "sprite.png",
        "sprite.daub",
        "sprite.ora",
        "sprite.bmp",
        "sprite.tga",
        "sprite.pcx",
        "sprite.tif",
        "sprite.tiff",
        "sprite.apng",
        "sprite.jpg",
        "sprite.webp",
        "sprite.avif",
    ):
        formats.save_any(a_document(), tmp_path / name)
        assert formats.load_any(tmp_path / name) is not None


def an_indexed_document(size: Size = Size(8, 8)) -> Document:
    """The simplest document both `picture_doc` and `flat_doc` can write:
    indexed, fully opaque, at a size that is also a valid flat side."""
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[:, :3] = np.arange(16, dtype=np.uint8)[:, None]
    entries[:, 3] = 255
    palette = Palette(entries=entries, trns_length=None)
    pixels = np.zeros((size.h, size.w), dtype=np.uint8)
    return Document(
        size=size,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
        save_bit_depth=8,
    )


def test_save_any_and_load_any_agree_on_the_doom_lump_formats(tmp_path):
    """Separate from `test_save_any_and_load_any_agree_on_every_format`
    above: both Doom lump formats refuse a truecolour document by design
    unless it is armed to save back into a palette it came from, so
    `a_document()`'s plain RGBA8 fixture cannot join that test's tuple without
    failing for the correct reason. An indexed, fully opaque document at a
    size valid for both a picture and a flat is the simplest case both
    formats can actually write."""
    doc = an_indexed_document()
    for name in ("sprite.lmp", "sprite.flat"):
        formats.save_any(doc, tmp_path / name)
        assert formats.load_any(tmp_path / name) is not None


def test_save_any_and_load_any_agree_on_quake_miptex(tmp_path):
    """Kept apart from the Doom lump test above: a MIPTEX texture needs both
    sides a multiple of 16, which that test's 8x8 document is not."""
    doc = an_indexed_document(Size(16, 32))
    formats.save_any(doc, tmp_path / "sprite.mip")
    assert formats.load_any(tmp_path / "sprite.mip") is not None


def test_save_any_on_a_read_only_format_raises_by_name_not_by_accident(tmp_path):
    """The counterpart to the round trip above: a read-only target must fail
    with a sentence the user can act on, not with `AttributeError: module
    'dds_doc' has no attribute 'save'` from a dispatch that assumed every
    codec writes."""
    with pytest.raises(formats.ReadOnlyFormatError):
        formats.save_any(a_document(), tmp_path / "sprite.dds")


def test_losses_for_on_a_read_only_format_also_raises():
    """`losses_for` dispatches to the same writing codec `save_any` does, so
    it has to fail the same way rather than crash on a missing `losses`."""
    with pytest.raises(formats.ReadOnlyFormatError):
        formats.losses_for(a_document(), "sprite.dds")


def test_refusal_for_fails_on_an_unwritable_target_the_way_losses_for_does():
    with pytest.raises(formats.ReadOnlyFormatError):
        formats.refusal_for(a_document(), "sprite.dds")
    with pytest.raises(formats.UnknownFormatError):
        formats.refusal_for(a_document(), "sprite.xyz")


def test_a_quake_sprite_target_is_read_only_in_every_save_entry_point(tmp_path):
    with pytest.raises(formats.ReadOnlyFormatError, match=spr_doc.CANNOT_WRITE):
        formats.save_any(a_document(), tmp_path / "x.spr")
    with pytest.raises(formats.ReadOnlyFormatError):
        formats.losses_for(a_document(), "x.spr")
    with pytest.raises(formats.ReadOnlyFormatError):
        formats.refusal_for(a_document(), "x.spr")
    assert "*.spr" not in formats.save_filter_string()
    assert "*.spr" in formats.filter_string()
    assert not (tmp_path / "x.spr").exists()


def test_a_build_tile_file_target_is_read_only_in_every_save_entry_point(tmp_path):
    with pytest.raises(formats.ReadOnlyFormatError, match=art_doc.CANNOT_WRITE):
        formats.save_any(a_document(), tmp_path / "x.art")
    with pytest.raises(formats.ReadOnlyFormatError):
        formats.losses_for(a_document(), "x.art")
    with pytest.raises(formats.ReadOnlyFormatError):
        formats.refusal_for(a_document(), "x.art")
    assert "*.art" not in formats.save_filter_string()
    assert "*.art" in formats.filter_string()
    assert not (tmp_path / "x.art").exists()


def test_refusal_for_asks_the_codec_that_will_actually_write_the_file():
    document = a_document(layers=1)
    assert formats.refusal_for(document, "a.png") is None
    assert formats.refusal_for(document, "a.lmp") == picture_doc.TRUECOLOUR_REFUSED


def test_read_only_format_error_is_an_unknown_format_error():
    """`main_window._confirm_save_losses`'s existing
    `except formats.UnknownFormatError` has to keep catching this: both mean
    "`save_any` cannot write here", and both want the save path's own
    handling rather than being treated as a cancelled save."""
    assert issubclass(formats.ReadOnlyFormatError, formats.UnknownFormatError)


def test_only_the_native_format_keeps_a_layer_stack(tmp_path):
    """The fact the flatten warning exists to state: PNG flattens by
    definition, and the format that does not is the point of having one."""
    formats.save_any(a_document(layers=3), tmp_path / "flat.png")
    formats.save_any(a_document(layers=3), tmp_path / "stacked.daub")

    assert len(formats.load_any(tmp_path / "flat.png").layers) == 1
    assert len(formats.load_any(tmp_path / "stacked.daub").layers) == 3


def test_is_native_names_this_programs_own_format_only():
    """Narrower than "keeps the layer stack" since OpenRaster exists: what
    this answers is whether the file keeps everything a document carries, not
    just its layers."""
    assert formats.is_native("a.daub")
    assert not formats.is_native("a.ora")
    assert not formats.is_native("a.png")
    assert not formats.is_native("a")


def test_is_writable_names_every_format_this_program_can_save():
    """`save_any`'s guard and `main_window`'s Save/Save As diversion both ask
    this one question, the same reason `is_native` exists rather than an
    inline extension compare. False for an extension no codec claims too, not
    only for a read-only one."""
    assert formats.is_writable("a.png")
    assert formats.is_writable("a.daub")
    assert not formats.is_writable("a.dds")
    assert formats.is_writable("a.ico")
    assert formats.is_writable("a.cur")
    assert not formats.is_writable("a.txt")
    assert not formats.is_writable("a")


def test_keeps_layers_names_every_format_that_does_not_flatten():
    """What the save warning has to ask. Answering it with `is_native` told
    the user an OpenRaster image "cannot hold a layer stack", which is the
    same false statement the animated formats used to get."""
    assert formats.keeps_layers("a.daub")
    assert formats.keeps_layers("a.ora")
    assert not formats.keeps_layers("a.png")
    assert not formats.keeps_layers("a.gif")
    assert not formats.keeps_layers("a")


def test_is_animated_names_formats_that_reinterpret_the_layer_stack():
    assert formats.is_animated("a.apng")
    assert formats.is_animated("a.gif")
    assert not formats.is_animated("a.png")
    assert not formats.is_animated("a.daub")
    assert not formats.is_animated("a.ora")
    assert not formats.is_animated("a.bmp")
    assert not formats.is_animated("a.jpg")
    assert not formats.is_animated("a.tif")
    assert not formats.is_animated("a.webp")
    assert not formats.is_animated("a.avif")
    assert not formats.is_animated("a")


#: Every codec, writable or not.
CONTRACT = ("load", "FORMAT_NAME", "WRITABLE")
#: Only a writable codec provides these. A read-only codec must NOT have them:
#: a `losses` that always returned `()` would be the duck-typing hole this
#: contract exists to close, inverted, claiming a lossless save for a format
#: with no save at all.
WRITE_CONTRACT = ("save", "losses", "refusal")


def test_every_codec_implements_the_whole_contract():
    """**Mandatory, never optional.** Duck-typing an optional `losses` hook
    lets a codec that simply never implemented one claim losslessness by
    omission, the exact opposite of what the seam exists for, and invisible
    because nothing errors."""
    for module in sorted(set(formats.CODECS.values()), key=lambda m: m.__name__):
        for member in CONTRACT:
            assert hasattr(module, member), f"{module.__name__} has no {member}"
        assert isinstance(module.FORMAT_NAME, str) and module.FORMAT_NAME
        assert isinstance(module.WRITABLE, bool)
        if module.WRITABLE:
            for member in WRITE_CONTRACT:
                assert hasattr(module, member), f"{module.__name__} has no {member}"
            result = module.losses(a_document(layers=1))
            assert isinstance(result, tuple)
            assert all(isinstance(sentence, str) for sentence in result)
            reason = module.refusal(a_document(layers=1))
            assert reason is None or (isinstance(reason, str) and reason)
        else:
            for member in WRITE_CONTRACT:
                assert not hasattr(module, member), (
                    f"{module.__name__} is read-only but has {member}: a stub "
                    f"would let it keep the write contract by pretending"
                )


def test_every_still_format_names_the_frame_delay_a_save_drops():
    """Walks `CODECS` rather than listing formats, so a new still codec that
    forgets `png_doc.still_timing_loss` fails here. A still format is one that
    writes and neither animates nor keeps layers. WebP saves this document
    animated by default and keeps the delay, so it is asked about its still
    save, the one its dialog's unticked box gives.

    Revert: drop the `still_timing_loss` append from `picture_doc._write_plan`.
    The Doom picture lump then comes back silent.
    """
    doc = tf.timing_doc(delay=70, indexed=True)
    walked = set()
    for extension, module in formats.CODECS.items():
        path = Path(f"a{extension}")
        if not module.WRITABLE or formats.is_animated(path) or formats.keeps_layers(path):
            continue
        options = {"animated": False} if hasattr(module, "saves_animated") else {}
        assert formats.refusal_for(doc, path) is None, extension
        drops = formats.losses_for(doc, path, **options)
        assert drops.count(png_doc.ANIMATION_DATA_LOST) == 1, extension
        walked.add(module)
    assert {bmp_doc, picture_doc, flat_doc, miptex_doc, png_doc, webp_doc} <= walked


def test_a_formats_dialog_label_comes_from_the_codecs_own_name():
    """One place a format states its name. A hand-written label is a second
    one, and the two drift, which is how the flatten warning came to say
    "PNG cannot hold a layer stack" whatever format was being saved."""
    for label, extensions in formats.FORMATS:
        assert label == f"{formats.CODECS[extensions[0]].FORMAT_NAME}s"


def test_losses_for_asks_the_codec_that_will_actually_write_the_file():
    document = a_document(layers=1)
    assert formats.losses_for(document, "a.png") == ()
    assert formats.losses_for(document, "a.daub") == ()
    assert formats.format_name_for("a.bmp") == bmp_doc.FORMAT_NAME


def _four_bit_sprite() -> Document:
    """16 entries saved at 4 bits, transparent at 5 rather than 0."""
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(16) * 16
    entries[:, 3] = 255
    entries[5, 3] = 0
    pixels = np.full((3, 4), 5, dtype=np.uint8)
    pixels[0, 0] = 15
    document = Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Sprite")],
        palette=Palette(entries=entries, trns_length=6),
        save_bit_depth=4,
    )
    document.validate()
    return document


def test_losses_after_attaching_a_longer_palette_describe_the_new_depth():
    """A 32-entry palette on a 4-bit sprite used to leave the depth at 4
    until the save: TIFF's losses raised on a palette its 4-bit colour map
    cannot hold, and TGA's described widening a depth the image had left."""
    document = _four_bit_sprite()
    longer = np.zeros((32, 4), dtype=np.uint8)
    longer[:, 2] = np.arange(32)
    longer[:, 3] = 255
    longer[5, 3] = 0
    commands.set_palette(
        document, Palette(entries=longer, trns_length=6), description="Load Palette"
    )

    formats.losses_for(document, "x.tif")
    assert not any("4-bit" in sentence for sentence in formats.losses_for(document, "x.tga"))
    assert not any("4-bit" in sentence for sentence in formats.losses_for(document, "x.pcx"))


def test_save_any_with_no_options_still_saves_a_format_with_no_options(tmp_path):
    """The seam PNG (and every codec besides JPEG and WebP) never touches:
    `save_any(doc, path)` with no options must keep calling a plain
    `save(doc, path)`, since PNG's own `save` accepts no kwargs at all.
    Forwarding `quality` unconditionally would raise `TypeError` on this PNG
    target."""
    formats.save_any(a_document(layers=1), tmp_path / "a.png")


def test_save_any_quality_reaches_the_jpeg_codec(tmp_path):
    """Discriminating control: if `save_any` ever stopped forwarding
    `quality`, both files would come out at the codec's own default size and
    this would fail rather than pass for the wrong reason."""
    low = tmp_path / "low.jpg"
    high = tmp_path / "high.jpg"
    formats.save_any(a_document(layers=1), low, quality=1)
    formats.save_any(a_document(layers=1), high, quality=100)
    assert high.stat().st_size > low.stat().st_size


def test_save_any_lossless_and_quality_reach_the_webp_codec(tmp_path):
    """Same discriminating shape as JPEG's: a lossy save at quality 1 should
    come out smaller than a lossless one of the same document.

    Noise, not `a_document`'s flat fill: verified against Pillow that a flat
    image inverts this comparison, since lossy WebP's fixed block overhead
    outweighs a trivial image's near-zero lossless cost.
    """
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (3, 4, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    doc = Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Background")],
    )
    lossless = tmp_path / "lossless.webp"
    lossy = tmp_path / "lossy.webp"
    formats.save_any(doc, lossless, lossless=True)
    formats.save_any(doc, lossy, lossless=False, quality=1)
    assert lossless.stat().st_size > lossy.stat().st_size


def test_every_filter_names_a_format_the_codecs_actually_handle():
    """The property worth pinning rather than the exact string: a filter
    offering an extension nothing can open is a promise the program cannot
    keep."""
    for _label, extensions in formats.FORMATS:
        for extension in extensions:
            assert extension in formats.CODECS


def test_the_open_filter_offers_a_combined_entry_and_an_escape_hatch():
    text = formats.filter_string()
    assert text.startswith("All supported images (")
    assert "*.daub" in text and "*.png" in text
    assert text.endswith("All files (*)")


def test_the_save_filter_offers_no_combined_entry():
    """Saving asks which format to write, and a combined entry would not
    answer that."""
    text = formats.save_filter_string()
    assert "All supported" not in text
    assert "All files" not in text
    assert text.startswith(daub_doc.FORMAT_NAME)


def test_a_typed_name_with_no_extension_takes_the_chosen_filters_own():
    """Driven with the exact strings the Save As dialog is handed, not with
    labels made up here: a test that passes its own input can't notice the
    real filter and the matcher drifting apart.

    Written as a loop over `FORMATS` rather than by unpacking the filter into
    named halves: the unpacking version raised `ValueError` the moment a third
    format existed, which is a test that breaks on the change it should be
    covering.
    """
    filters = formats.save_filter_string().split(";;")
    assert len(filters) == len(formats.WRITABLE_FORMATS)

    for (_label, extensions), selected in zip(formats.WRITABLE_FORMATS, filters):
        assert formats.ensure_extension("sprite", selected) == Path(
            f"sprite{extensions[0]}"
        )


def test_a_typed_dds_extension_falls_through_rather_than_being_honoured():
    """Read-only formats stay out of `ensure_extension`'s early return: a typed
    `.dds` is the one case where leaving the name alone would produce a path
    nothing can write, so it falls through and gets the chosen filter's own
    extension appended, the same `sprite.v2` -> `sprite.v2.daub` shape this
    function already has for a suffix it does not recognise at all."""
    native = formats.save_filter_string().split(";;")[0]
    assert formats.ensure_extension("texture.dds", native) == Path(
        "texture.dds.daub"
    )


def test_save_filter_never_offers_a_read_only_format():
    """The one-line statement of the whole seam: DDS is openable but not
    saveable, so it must be absent from the save dialog's own filter string
    while still present in the open dialog's."""
    assert "*.dds" not in formats.save_filter_string()
    assert "*.dds" in formats.filter_string()


def test_save_as_opens_on_the_row_of_every_writable_extension():
    entries = formats.save_filter_string().split(";;")
    wrong = []
    for _label, exts in formats.WRITABLE_FORMATS:
        for ext in exts:
            entry = formats.save_filter_for(f"image{ext}")
            tokens = entry.rsplit("(", 1)[-1].rstrip(")").split()
            if entry not in entries or f"*{ext}" not in tokens:
                wrong.append((ext, entry))
    assert wrong == []


def test_save_as_opens_on_the_native_row_without_a_writable_path():
    native = formats.save_filter_string().split(";;")[0]
    for path in (None, "untitled", "texture.dds", "drawing.svg"):
        assert formats.save_filter_for(path) == native, path


def test_save_as_preselection_matches_case_and_alternate_extensions():
    entries = formats.save_filter_string().split(";;")
    png = next(e for e in entries if "*.png)" in e)
    tiff = next(e for e in entries if "*.tiff" in e)
    jpeg = next(e for e in entries if "*.jpeg" in e)
    assert formats.save_filter_for("imp.png") == png
    assert formats.save_filter_for("IMP.PNG") == png
    assert formats.save_filter_for("wall.TIFF") == tiff
    assert formats.save_filter_for("a.jpeg") == jpeg


def test_an_unrecognisable_filter_still_produces_a_saveable_name():
    """Nothing guarantees a Qt dialog echoes the filter string back verbatim.
    If the match ever stops working, the save must still write a file the
    program can reopen, not a name with no extension, which `codec_for`
    refuses and the window reports as a failed save the user did not cause."""
    result = formats.ensure_extension("sprite", "something Qt made up")

    assert formats.extension_of(result) in formats.CODECS
    assert formats.codec_for(result) is daub_doc


def test_a_typed_extension_is_left_alone_because_it_is_the_user_being_explicit():
    native = formats.save_filter_string().split(";;")[0]
    assert formats.ensure_extension("sprite.png", native) == Path("sprite.png")


def test_an_unrecognised_typed_suffix_is_kept_rather_than_replaced():
    """`with_suffix` would turn "sprite.v2" into "sprite.daub" and lose the
    part the user typed. Only ever adds."""
    native = formats.save_filter_string().split(";;")[0]
    assert formats.ensure_extension("sprite.v2", native) == Path("sprite.v2.daub")


def test_the_tiff_row_owns_both_of_its_extensions_in_one_row():
    """The one `FORMATS` row where one extension (`*.tif`) is a substring of
    another (`*.tiff`). `ensure_extension` holds because each row's filter
    string only ever contains its own tokens; split into two rows, row order
    would silently decide it, which is what this pins."""
    tiff_rows = [row for row in formats.FORMATS if ".tif" in row[1]]
    assert len(tiff_rows) == 1 and tiff_rows[0][1] == (".tif", ".tiff")
    assert formats.codec_for("a.tif") is formats.codec_for("a.tiff") is tiff_doc
    assert formats.ensure_extension("sprite.tiff", "anything") == Path("sprite.tiff")


def test_every_declared_load_option_is_a_keyword_its_codec_load_accepts():
    """`LOAD_OPTIONS` is what the window reads to decide what to pass, so a
    name there that `load` does not accept is a TypeError on every open."""
    import inspect

    declaring = []
    for module in sorted(set(formats.CODECS.values()), key=lambda m: m.__name__):
        names = getattr(module, "LOAD_OPTIONS", ())
        params = inspect.signature(module.load).parameters
        for name in names:
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, name
        if names:
            declaring.append(module.__name__)
    assert declaring == ["daubed.io.art_doc", "daubed.io.picture_doc", "daubed.io.svg_doc"]


def test_every_codec_reading_its_target_takes_it_as_a_keyword(tmp_path):
    """`losses_for` passes `target=` to exactly these, so a declaring codec
    whose `losses` lacks the keyword is a TypeError on every save. Written
    out, since the set reading the destination file is a decision."""
    import inspect

    nowhere = tmp_path / "nowhere"
    declaring = set()
    for module in set(formats.CODECS.values()):
        if not getattr(module, "LOSSES_READ_TARGET", False):
            continue
        declaring.add(module.__name__)
        param = inspect.signature(module.losses).parameters["target"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY, module.__name__
        result = module.losses(a_document(layers=1), target=nowhere)
        assert isinstance(result, tuple) and all(isinstance(s, str) for s in result)
    assert declaring == {"daubed.io.ico_doc", "daubed.io.cur_doc", "daubed.io.tiff_doc"}


def test_load_any_passes_options_only_when_given(tmp_path, monkeypatch):
    from daubed.io import picture_doc

    received = []
    monkeypatch.setattr(
        picture_doc, "load", lambda path, **kwargs: received.append(kwargs)
    )

    formats.load_any(tmp_path / "a.lmp")
    formats.load_any(tmp_path / "a.lmp", transparent_index=9)

    assert received == [{}, {"transparent_index": 9}]


# ----------------------------------------------------------------------
# An index past the end of a short palette, through every writer
# ----------------------------------------------------------------------

#: One extension per writing codec, the first it claims in table order.
_WRITERS = list({m: e for e, m in reversed(formats.CODECS.items()) if m.WRITABLE}.values())
_WRITERS.sort(key=list(formats.CODECS).index)
assert _WRITERS, "no writable codec to sweep"

#: Formats that reload such a pixel as truecolour (0, 0, 0, 0), and the one
#: whose lossy pixels are not compared at all. Every other one keeps the index.
_RELOAD_TRUECOLOUR = {".ora", ".webp", ".avif"}
_PIXELS_EXEMPT = {".jpg"}
#: Writers that refuse such a document rather than save it; none today.
_REFUSES_PAST_END: set[str] = set()


@pytest.mark.parametrize("armed", [False, True], ids=["indexed", "armed"])
@pytest.mark.parametrize("extension", _WRITERS)
def test_every_writer_saves_an_index_past_a_short_palette_or_refuses_it(
    extension, armed, tmp_path
):
    """Paint tools cannot make such a pixel, so only a malformed file brings
    one, and every writer must either refuse by name or save it, never crash.
    64x64 so the flat and MIPTEX writers take it, and index 180 over 100
    entries so GIF's padding to 128 cannot hide it. Armed means opened as
    truecolour with save-back on, which restores the index on save.

    Revert: size GIF's table from `len(palette)` alone, or read
    `palette.alphas[indices]` in `picture_doc._write_plan`. Those rows fail.
    """
    size = Size(64, 64)
    doc = pef.past_end_doc(100, 180, transparent=None, size=size, armed=armed)
    past = pef.past_end_pixels(100, 180, size) == 180
    path = tmp_path / f"a{extension}"

    refused = formats.refusal_for(doc, path) is not None
    if not refused:
        try:
            formats.save_any(doc, path)
        except SaveRefusal:
            refused = True
    assert refused == (extension in _REFUSES_PAST_END)
    if refused:
        return
    reloaded = formats.load_any(path)

    if extension in _PIXELS_EXEMPT:
        return
    flat = save_flatten(reloaded)
    # The native format keeps an armed document as the truecolour one it is,
    # with the index still remembered for the save back.
    if armed and extension == daub_doc.EXTENSION:
        assert reloaded.kind is PixelKind.RGBA8
        assert not flat[past].any()
        (remembered,) = reloaded.former_indices.values()
        assert (remembered[past] == 180).all()
    elif extension in _RELOAD_TRUECOLOUR:
        assert reloaded.kind is PixelKind.RGBA8
        assert not flat[past].any()
    elif extension == picture_doc.EXTENSION:
        assert not reloaded.palette.opaque_lut[flat[past]].any()
    else:
        assert reloaded.kind is PixelKind.INDEX8
        assert (flat[past] == 180).all()
