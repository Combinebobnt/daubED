"""The corpus gates: round-trip every file in the generated corpus
(`tools/make_corpus.py`) through the codec, through the editable document
model, through the layered native format, and through BMP, TGA, TIFF, APNG,
GIF and the Doom lump formats over the subset each of those can represent.

This is the primary correctness signal, not a nicety (see AGENTS.md's
"Testing"). The corpus is built in memory once per process, so every leg runs
on every machine and none of them skips. `tests/test_make_corpus.py` checks
the corpus itself: its tags agree with the bytes, every shape a leg depends
on is present often enough, and nothing it deliberately holds out has crept
back in.

**What a generated corpus cannot prove.** Every file comes from the
generator (through its own hand writer, Pillow's encoder or Qt's), so none
was written by another project's tools. The Doom real-lump leg
(`tests/test_doom_real_lumps.py`, over a Freedoom IWAD) is the check against
files real tools wrote.

**What the document-model gate does not prove.** Every corpus document is
single-layer, so it takes the flatten short-circuit and comes back verbatim.
Occlusion, multiple transparent indices and partial-alpha handling are
invisible here and are covered by fixtures in tests/test_flatten.py instead.
A green run means fidelity survives the document model, not that compositing
is correct.

Each leg measured under a minute when the generated corpus
landed, so all of them keep the ordinary 300-second ceiling.
"""

from __future__ import annotations

import functools
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from daubed.core.color_profile import (
    COLOR_CHUNK_TYPES,
    PROFILE_LOST,
    is_srgb_equivalent,
)
from daubed.io import bmp_doc, png_chunks, png_codec, png_doc
from tools.corpus_roundtrip import check_one
from tools.make_corpus import corpus_files

_LEGS = ("bmp", "tga", "tiff", "apng", "gif", "lump", "native")


@dataclass
class _Run:
    total: int = 0
    failures: list = field(default_factory=list)
    #: Names of the files the codec reported a repaired CRC for.
    crc_repaired: set = field(default_factory=set)
    #: Files inside each leg's subset. One counter per leg rather than one
    #: shared one: a floor fed by another leg's subset would still read as
    #: green while covering nothing of its own.
    covered: dict = field(default_factory=dict)
    #: Names of the files the conversion leg's fallback renumbered.
    renumbered: set = field(default_factory=set)


def _tagged(tag: str) -> set[str]:
    return {f.name for f in corpus_files() if f.has(tag)}


def _run_corpus(
    via_document: bool = False,
    *,
    scratch_for: tuple[str, ...] = (),
    via_convert: bool = False,
    via_geometry: bool = False,
    via_sort: bool = False,
) -> _Run:
    """Run check_one over the whole corpus. `scratch_for` names the legs
    (from `_LEGS`) that write a file and so need a scratch directory."""
    run = _Run()
    with tempfile.TemporaryDirectory(prefix="daubed-corpus-gate-") as scratch:
        dirs = {f"via_{leg}": Path(scratch) for leg in scratch_for}
        for file in corpus_files():
            run.total += 1
            result = check_one(
                file.name,
                file.data,
                via_document=via_document,
                via_convert=via_convert,
                via_geometry=via_geometry,
                via_sort=via_sort,
                **dirs,
            )
            if not result["ok"]:
                run.failures.append((file.name, result["error"]))
            if result.get("crc_repaired"):
                run.crc_repaired.add(file.name)
            for leg in scratch_for:
                if not result.get(f"{leg}_skipped"):
                    run.covered[leg] = run.covered.get(leg, 0) + 1
            if via_convert and not result.get("convert_skipped"):
                run.covered["convert"] = run.covered.get("convert", 0) + 1
                if result.get("convert_renumbered"):
                    run.renumbered.add(file.name)
            if via_sort and not result.get("sort_skipped"):
                run.covered["sort"] = run.covered.get("sort", 0) + 1
    assert run.total > 0, "the generated corpus is empty"
    return run


def _assert_exactly_the_bad_crc_files_repaired(run: _Run) -> None:
    """Exactly the files written with a corrupt `grAb` CRC are repaired, and
    nothing else is silently folded in. The floor stops a generator change
    that drops them from turning this into an empty-equals-empty pass."""
    tagged = _tagged("grab-bad-crc")
    assert len(tagged) >= 2
    assert run.crc_repaired == tagged, (
        f"repaired but not tagged: {sorted(run.crc_repaired - tagged)}; "
        f"tagged but not repaired: {sorted(tagged - run.crc_repaired)}"
    )


def test_corpus_round_trip():
    run = _run_corpus()
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed round-trip: {run.failures[:10]}"
    )
    _assert_exactly_the_bad_crc_files_repaired(run)


def test_corpus_round_trip_via_document():
    """The document-model gate: the same fidelity guarantee, but through
    PNG -> PngImage -> Document -> PngImage -> PNG.

    Identical assertions to the codec gate above, deliberately. The whole
    point of the document model is that putting an editable document in the middle costs
    nothing in fidelity, so anything less than the same numbers is a
    regression, not a different standard.
    """
    run = _run_corpus(via_document=True)
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed the document round-trip: "
        f"{run.failures[:10]}"
    )
    _assert_exactly_the_bad_crc_files_repaired(run)


def test_corpus_round_trip_via_native():
    """PNG -> Document -> layered `.daub` -> Document -> PNG over the whole
    corpus, writing a real archive per file so the container and the atomic
    write are exercised. No subset: a single-layer document has nothing the
    native format cannot hold, so there is no coverage count to pin. That the
    leg compares at all is proven by the iCCP rewrite control below, which it
    must catch as `native:colour`."""
    run = _run_corpus(scratch_for=("native",))
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed the native round-trip: "
        f"{run.failures[:10]}"
    )


def _assert_floor(run: _Run, leg: str, floor: int) -> None:
    covered = run.covered.get(leg, 0)
    assert covered >= floor, (
        f"only {covered} of {run.total} files were inside the {leg} subset; "
        "the filter has narrowed to the point where this gate proves little"
    )


def test_corpus_round_trip_via_bmp():
    """PNG -> Document -> BMP -> Document, over the subset BMP can represent.

    **The subset is split by document kind, not by opacity.** The filter that
    looks obvious ("BMP cannot do transparency, so skip anything that has
    any") would gut this leg: indexed sprites are predominantly non-opaque
    because they carry a transparent index, so filtering on opacity would leave
    the run covering only the 24-bit truecolour minority. Indexed files are
    compared on indices, palette RGB and bit depth, with palette alpha excluded
    the same way grAb and the ancillary chunks are, because BMP has no slot for
    any of them.
    """
    run = _run_corpus(scratch_for=("bmp",))
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed the BMP round-trip: {run.failures[:10]}"
    )
    # A floor rather than a count: it catches a subset filter that quietly
    # stops covering most of the corpus, which would otherwise read as a green
    # run over almost nothing.
    _assert_floor(run, "bmp", run.total // 2)


def test_corpus_round_trip_via_tiff():
    """PNG -> Document -> TIFF -> Document, over the subset TIFF can represent.

    **Wider than BMP's subset**, and the reason is a format one: TIFF declares
    alpha with `ExtraSamples`, so truecolour files with transparency take part
    and are compared on the whole flattened RGBA. Indexed files are compared
    on indices, palette RGB (over the original length, since a `ColorMap` is
    padded to its mandated size) and bit depth, with palette alpha, grAb and
    the ancillary chunks excluded because TIFF has no slot for any of them.
    """
    run = _run_corpus(scratch_for=("tiff",))
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed the TIFF round-trip: {run.failures[:10]}"
    )
    # The only files outside it are 2-bit ones, so this floor is tight on
    # purpose: it catches a subset filter that narrows, which would read as a
    # green run over less.
    _assert_floor(run, "tiff", run.total * 95 // 100)


def test_corpus_round_trip_via_lump():
    """PNG -> Document -> .lmp and/or .flat -> Document, over the subset a
    Doom lump can represent.

    **Not filtered on opacity**, the same reason BMP's own leg is not: most
    indexed corpus files carry a transparent index, and here a single one is
    fine, since it becomes a structural gap and comes back. Only two or more
    transparent indices are excluded, since they would all collapse onto the
    same gap. A picture-shaped save is tried for any indexed file within
    `doom_codec.MAX_DIMENSION`; a flat-shaped save only for the handful of
    files at an exact flat size, so most files exercise the picture half only.
    """
    run = _run_corpus(scratch_for=("lump",))
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed the lump round-trip: {run.failures[:10]}"
    )
    # The indexed files, minus those with partial alpha or more than one
    # transparent index. A floor for the same reason BMP's is one.
    _assert_floor(run, "lump", run.total // 2)


def test_corpus_round_trip_via_tga():
    """PNG -> Document -> TGA -> Document, over the subset TGA can represent.

    **A different subset from BMP's, in both directions**, which is what makes
    this a second gate rather than a slower copy of that one. TGA's 32-bit
    truecolour carries a real alpha channel, so this leg keeps every truecolour
    file BMP's has to drop; its colour-mapped mode is 8-bit only, so the
    sub-8-bit indexed files BMP keeps are outside this one. Indexed files are
    compared on indices, colour map and depth, with palette alpha excluded the
    same way grAb and the ancillary chunks are, because the 24-bit colour map
    this program writes has no slot for it.
    """
    run = _run_corpus(scratch_for=("tga",))
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed the TGA round-trip: {run.failures[:10]}"
    )
    # The files outside it are the sub-8-bit indexed ones. A floor rather than
    # their count, for the same reason BMP's is one.
    _assert_floor(run, "tga", run.total * 9 // 10)


def test_corpus_round_trip_via_apng():
    """PNG -> Document -> 1-frame APNG -> Document -> PNG, over the whole
    corpus: the entire still-PNG fidelity bar (pixels, bit depth, PLTE,
    tRNS, grAb, the ancillary chunk set and order) applied to the new
    animated-PNG chunk plumbing.

    **Nothing is expected to sit outside this leg's subset**, unlike BMP,
    convert or sort: every corpus document is single-layer, and a
    single-layer document is exactly the case `apng_doc`'s save path is
    built to answer identically to a still PNG save. A coverage figure
    below the full corpus means the single-frame decision has quietly
    started to diverge from `png_doc`'s for some file, which is the
    regression this floor exists to catch.
    """
    run = _run_corpus(scratch_for=("apng",))
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed the APNG round-trip: {run.failures[:10]}"
    )
    assert run.covered.get("apng", 0) == run.total, (
        f"only {run.covered.get('apng', 0)} of {run.total} files were inside the APNG "
        "leg's subset; something is now diverging from a still PNG save"
    )


def test_corpus_round_trip_via_gif():
    """PNG -> Document -> GIF -> Document, over the subset GIF can
    represent: indexed, at most one fully-transparent index, no partial
    alpha.

    **The subset is narrower than BMP's for a real format reason, not a
    choice**: a GIF frame's Graphic Control Extension names exactly one
    transparent index, so a palette with two, or with real partial alpha,
    sits outside what GIF can represent at all, the same way BMP's own leg
    excludes what a 24-bit BMP cannot hold. Truecolour files are excluded for
    the same reason BMP's indexed-vs-truecolour split exists: GIF has no way to
    invent a palette for a document that never had one.
    """
    run = _run_corpus(scratch_for=("gif",))
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed the GIF round-trip: {run.failures[:10]}"
    )
    # The indexed files minus those with more than one transparent index or
    # real partial alpha. A floor for the same reason BMP's is one.
    _assert_floor(run, "gif", run.total // 2)


def test_corpus_round_trip_via_convert():
    """PNG -> Document -> truecolour -> indexed, checking the renumbering
    warning against what the indices actually did.

    **Two legs now.** The default path remembers each layer's pre-conversion
    indices, so an unedited round trip is *bit-exact* and anything else is a
    defect: that is an assertion, not a statistic. The second leg clears the
    memory and re-runs, which restores the old first-match behaviour so its
    property stays measurable rather than going dark.

    **That second leg's assertion is agreement, not a count**: every file
    whose indices moved warned, and every file that warned had its indices
    move.

    Worth its own leg because it is a *different path* from the save-back
    one the writeback tests already cover: this is the manual Convert to
    Truecolour then Convert to Indexed pair, with no flatten step in the
    middle to normalise a transparent shadowed index, so its figure can
    legitimately differ from the save path's.

    When the remembered indices landed every indexed file came back
    bit-exact, and with the memory cleared the files that renumbered were
    exactly the files that warned. Asked from colour after the conversion
    instead (which is what this once did), far more files warned than moved.
    """
    run = _run_corpus(via_convert=True)
    assert not run.failures, (
        f"{len(run.failures)} corpus files disagreed with their renumbering "
        f"warning: {run.failures[:10]}"
    )
    # The indexed files, which is the whole subset that can renumber at all.
    _assert_floor(run, "convert", run.total // 3)
    # A run where nothing renumbers agrees with a warning that never fires, so
    # agreement alone can pass over an inert corpus. This pins *which* files
    # renumber in the fallback sub-leg: the generator tags a file `renumbers`
    # when a pixel sits on an entry that is not the first of its identical-RGBA
    # group, or on an index past a short PLTE's end that (0, 0, 0, 0) does not
    # land back on. Those are the two ways the fallback can move an index.
    tagged = _tagged("renumbers")
    assert tagged, "no corpus file is built to renumber, so this leg tests nothing"
    assert run.renumbered == tagged, (
        f"renumbered but not tagged: {sorted(run.renumbered - tagged)}; "
        f"tagged but not renumbered: {sorted(tagged - run.renumbered)}"
    )


def test_corpus_round_trip_via_geometry():
    """Every geometry op run through its own inverse, in memory, over the
    corpus: `flip_h`, `flip_v`, `rot90` four times and `rot180` twice must
    each land back on the exact pixels, size, offset and selection they
    started from, with `validate()` passing at every intermediate step, and
    crop-to-the-full-rect and scale-to-the-current-size must each be the
    no-op the preparers say they are.

    **Offsets are included rather than excepted.** The corpus carries `grAb`
    offsets of both signs, inside and outside the image, on images of every
    size class, which is a stronger control for the flip/rotate offset
    convention than one fixture proving the formula does what it was written
    to do.

    Every corpus document loads with `selection=None`, which would leave the
    "and selection" half of that claim untested; the harness installs one
    (alternating a bare rectangle and a non-rectangular mask across the
    corpus) before running the involutions, so both of `Selection`'s
    representations get exercised over many image sizes.
    """
    run = _run_corpus(via_geometry=True)
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed a geometry involution: "
        f"{run.failures[:10]}"
    )


def test_corpus_round_trip_via_sort():
    """PNG -> Document -> sort the palette by hue -> save -> reload.

    Hue only, not all three modes: the property under test is the reorder
    machinery, which is mode-independent, and one mode over every indexed file
    in the corpus is already the strongest statement available.

    **The picture is compared resolved through the palette, not as indices.**
    A real sort is defined to change every index, so an indices comparison
    would assert the exact opposite of the guarantee. What must survive is
    what a reader sees, before and after a save/reload, plus the palette bytes
    and the bit depth.

    Truecolour files are filtered out inside the harness and counted as a
    named subset reason, never `pytest.skip`-ed: this suite's skip count is an
    invariant, and a per-file skip is how it drifts for reasons nobody can
    reconstruct later. An already-hue-ordered palette is its own named reason
    for the same treatment, since the reorder refuses an identity order.
    """
    run = _run_corpus(via_sort=True)
    assert not run.failures, (
        f"{len(run.failures)} corpus files failed the palette-sort round-trip: "
        f"{run.failures[:10]}"
    )
    # A floor rather than a count, the same shape as the BMP and conversion
    # legs: a filter that has narrowed to almost nothing would otherwise read
    # as a green run.
    _assert_floor(run, "sort", run.total // 4)


#: The colour-tag shapes the checks below read, found by content so no file is
#: named here: whether the file has an `iCCP`, then a test on its decoded
#: profile.
_TAG_SHAPES = {
    "display-p3": (True, lambda p: p.description == "Display P3"),
    "srgb-iccp-gama-chrm": (
        True,
        lambda p: p.description == "sRGB IEC61966-2.1"
        and p.gamma is not None
        and p.chrm is not None,
    ),
    "srgb-gama": (False, lambda p: p.srgb_intent is not None and p.gamma == 45455),
}


@functools.lru_cache(maxsize=None)
def _corpus_file_tagged(shape: str) -> bytes:
    """The first corpus PNG, in corpus order, whose colour tags have `shape`."""
    has_iccp, wanted = _TAG_SHAPES[shape]
    for file in corpus_files():
        if (b"iCCP" in file.data) is not has_iccp:
            continue
        profile = png_doc.document_from_png(png_codec.decode(file.data)).color_profile
        if profile is not None and wanted(profile):
            return file.data
    raise AssertionError(f"no corpus file has the {shape} colour tags")


def _corpus_iccp_files() -> list[tuple[str, bytes]]:
    return [
        (f.name, f.data)
        for f in corpus_files()
        if b"iCCP" in f.data and any(c.type == "iCCP" for c in png_chunks.read_chunks(f.data))
    ]


#: Not "ICC Profile": some corpus files already carry that name, as real files
#: often do, so a rewrite under it would leave them unchanged and the control
#: would prove less.
_FIXED_NAME = b"Rewritten"


@pytest.mark.parametrize(
    "shape, equivalent",
    [
        ("display-p3", False),
        # An sRGB iCCP beside a gAMA and a cHRM: the iCCP decides.
        ("srgb-iccp-gama-chrm", True),
    ],
)
def test_the_corpus_iccp_files_classify_by_transform(shape, equivalent):
    """The same profile check the colour-profile tests make on single
    fixtures, made on a file read through the whole corpus path."""
    doc = png_doc.document_from_png(png_codec.decode(_corpus_file_tagged(shape)))
    assert is_srgb_equivalent(doc.color_profile) is equivalent


def test_the_iccp_files_are_exactly_the_iccp_tagged_ones():
    """The rewrite control below runs over these files, so a generator
    change that dropped them would leave it proving nothing."""
    names = {name for name, _data in _corpus_iccp_files()}
    assert len(names) >= 10, f"only {len(names)} corpus files carry an iCCP"
    assert names == _tagged("iccp")


def test_an_iccp_rewritten_on_save_fails_the_corpus_colour_check(monkeypatch):
    """The positive control for the colour comparison over the corpus files.

    A save that rewrites every `iCCP` under one fixed name keeps each chunk's
    type, slot and order, so every check comparing only chunk names stays
    green; the colour comparison is what has to catch it, on the document,
    native and APNG legs alike. The unpatched save passes these same files
    in the corpus legs above.
    """
    real = png_doc._apply_color_profile

    def rewriting(slots, profile, parsed, *, greyscale):
        updated, dropped = real(slots, profile, parsed, greyscale=greyscale)
        return [
            ("iCCP", _FIXED_NAME + s[1][s[1].index(b"\x00") :])
            if not isinstance(s, str) and s[0] == "iCCP"
            else s
            for s in updated
        ], dropped

    files = _corpus_iccp_files()
    assert len(files) >= 10, f"only {len(files)} corpus files carry an iCCP"
    monkeypatch.setattr(png_doc, "_apply_color_profile", rewriting)
    with tempfile.TemporaryDirectory() as scratch:
        for name, data in files:
            result = check_one(
                name, data, via_document=True, via_native=Path(scratch),
                via_apng=Path(scratch),
            )
            mismatches = set(result["mismatches"])
            assert {"doc:colour", "native:colour", "apng:colour"} <= mismatches, name
            assert not {m for m in mismatches if "ancillary" in m}, name


_POST_IDAT_LEGS = {"post_idat_order", "doc:post_idat_order", "native:post_idat_order",
                   "apng:post_idat_order"}


def _after_idat_files() -> list[tuple[str, bytes]]:
    files = [(f.name, f.data) for f in corpus_files() if f.has("after-idat")]
    assert len(files) >= 5, f"only {len(files)} corpus files carry a chunk after IDAT"
    return files


def _post_idat_mismatches(name: str, data: bytes) -> set[str]:
    with tempfile.TemporaryDirectory() as scratch:
        result = check_one(
            name, data, via_document=True, via_native=Path(scratch), via_apng=Path(scratch)
        )
    assert result["ok"] or result["mismatches"], (name, result["error"])
    return set(result["mismatches"])


def test_chunks_moved_ahead_of_idat_fail_every_post_idat_check(monkeypatch):
    """Positive control: a decoder that forgets where the image data sat
    writes the chunks back ahead of it, on every leg."""
    real = png_codec.decode

    def forgetting(data):
        img = real(data)
        img.chunk_order = [t for t in img.chunk_order if t != png_codec.IDAT_MARKER]
        return img

    files = _after_idat_files()
    monkeypatch.setattr(png_codec, "decode", forgetting)
    for name, data in files:
        assert _POST_IDAT_LEGS <= _post_idat_mismatches(name, data), name


def test_chunks_dropped_after_idat_fail_only_the_post_idat_check(monkeypatch):
    """Positive control for what only the new check sees: a save that drops
    every chunk after the image data leaves the set and order before it alone,
    so no ancillary check fires."""
    real = png_doc._save_consequences

    def dropping(*args, **kwargs):
        order, ancillary = real(*args, **kwargs)
        if png_codec.IDAT_MARKER not in order:
            return order, ancillary
        cut = order.index(png_codec.IDAT_MARKER)
        kept = sum(1 for t in order[:cut] if t not in ("PLTE", "tRNS"))
        return order[:cut], ancillary[:kept]

    files = _after_idat_files()
    monkeypatch.setattr(png_doc, "_save_consequences", dropping)
    for name, data in files:
        mismatches = _post_idat_mismatches(name, data)
        assert _POST_IDAT_LEGS - {"post_idat_order"} <= mismatches, name
        assert not {m for m in mismatches if "ancillary" in m}, name


@pytest.mark.parametrize(
    "shape, lost",
    [
        # sRGB + gAMA 45455, the commonest tagging: nothing visible is lost.
        ("srgb-gama", None),
        # An sRGB iCCP beside gAMA and cHRM: still nothing.
        ("srgb-iccp-gama-chrm", None),
        ("display-p3", PROFILE_LOST.format(description="Display P3")),
    ],
)
def test_a_corpus_files_profile_is_named_by_bmp_only_when_not_srgb(shape, lost):
    doc = png_doc.document_from_png(png_codec.decode(_corpus_file_tagged(shape)))
    drops = bmp_doc.losses(doc)
    assert not [d for d in drops if any(t in d for t in COLOR_CHUNK_TYPES if t != "sRGB")]
    assert [d for d in drops if d.startswith("this image is tagged")] == (
        [] if lost is None else [lost]
    )
