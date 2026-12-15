"""Contract tests for the generated corpus, `tools/make_corpus.py`.

The corpus legs are only as good as the files they run over, so these check
the generator itself: it never builds on `daubed`, it is deterministic across
processes, every structural tag agrees with what the round-trip harness and
the raw bytes say about the file, every shape the legs depend on is present
in enough copies, and nothing it deliberately holds out has crept back in.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from daubed.io import doom_codec, png_chunks, png_codec
from tools import make_corpus
from tools.corpus_roundtrip import check_one

ROOT = Path(__file__).resolve().parent.parent

#: Each tag the corpus legs, the colour checks and the sheet test rely on, with
#: how many files must carry it. Five unless a reason says otherwise.
REQUIRED_TAGS = {
    **{t: 5 for t in (
        # Colour type and reported depth.
        "ct3-d8", "ct3-d4", "ct3-d2", "ct3-d1", "ct6-d8", "ct2-d8", "ct4-d8",
        "ct0-d8", "ct0-d4", "ct0-d2", "ct0-d1", "16-bit", "interlaced", "normalized",
        # Palette and tRNS shapes.
        "plte-full", "plte-short", "plte-16", "trns-full", "trns-len1", "trns-short",
        "trns-partial", "trns-two-zero", "alpha-partial",
        # grAb.
        "grab", "grab-negative",
        # Ancillary chunks.
        "chunk-pHYs", "chunk-gAMA", "chunk-sRGB", "chunk-tIME", "chunk-bKGD", "chunk-tEXt",
        "chunk-sBIT", "chunk-eXIf", "chunk-iCCP", "chunk-cHRM", "chunk-zTXt", "chunk-iTXt",
        "chunk-hIST", "chunk-sPLT", f"chunk-{make_corpus.PRIVATE_CHUNK}",
        # Sizes and layout.
        "size-16", "size-64", "size-128", "size-256", "size-1024", "row-padding",
        "extensionless", "one-pixel", "flat", "renumbers",
        # How the bytes were written.
        *(f"filter-{m}" for m in make_corpus.FILTER_MODES),
        "idat-one", "idat-many", "idat-tiny", "idat-empty",
    )},
    **{"zlib-{}-{}-{}".format(*c): 3 for c in make_corpus.ZLIB_CHOICES},
    # Chunk orders real files carry, once each is enough to exercise the order.
    "grab-before-plte": 5,
    "grab-after-trns": 5,
    "grab-between-plte-trns": 5,
    "grab-after-plte": 1,
    "order-time-phys-gama-plte": 1,
    "order-phys-iccp-chrm": 1,
    # An index past a short PLTE's end: every leg's own treatment of it runs
    # over these, so dropping the row would leave each leg green.
    "index-past-plte": 8,
    # The CRC-repair pin's floor is 2; four gives it headroom.
    "grab-bad-crc": 4,
    # The post-IDAT positive controls' floor.
    "after-idat": 5,
    "size-huge": 2,
    "past-lump-limit": 1,
    # The iCCP pin's floor.
    "iccp": 10,
    # The colour-tag checks need one of each; three keeps both iCCP names.
    "iccp-p3": 3,
    "iccp-srgb-gama-chrm": 3,
    "srgb-gama": 3,
    # test_sheet.py collects 12 sprites sharing one palette.
    "sheet-family": 12,
    "writer-pillow": 30,
    "writer-qt": 30,
}

#: Tags derived from the file and checked against it, as opposed to the shape
#: and family labels a test selects by.
_STRUCTURAL = re.compile(
    r"^(ct\d-d\d+|plte-.+|trns-.+|grab(-.+)?|chunk-.+|iccp|normalized|16-bit|interlaced"
    r"|size-.+|row-padding|extensionless|alpha-partial|after-idat)$"
)

#: A Doom-family sprite lump name: four characters, a frame, a rotation, and
#: optionally a mirrored frame and rotation.
_SPRITE_NAME = re.compile(r"^[a-z0-9_]{4}[a-z\[\]\\^][0-9a-g]([a-z\[\]\\^][0-9a-g])?$", re.I)

_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_FILTER_KINDS = {"none": 0, "sub": 1, "up": 2, "average": 3, "paeth": 4}


def _hand_written() -> tuple[make_corpus.CorpusFile, ...]:
    return tuple(f for f in make_corpus.corpus_files() + make_corpus.hard_cases() if f.expect)


# ----------------------------------------------------------------------
# Independence and determinism
# ----------------------------------------------------------------------


def _local_imports(path: Path) -> tuple[set[str], set[Path]]:
    """(every module name `path` imports, the repo files those resolve to)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ".".join(path.relative_to(ROOT).parent.parts)
                module = f"{base}.{node.module}" if node.module else base
            else:
                module = node.module or ""
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    files = set()
    for name in names:
        candidate = ROOT.joinpath(*name.split("."))
        for found in (candidate.with_suffix(".py"), candidate / "__init__.py"):
            if found.is_file():
                files.add(found)
    return names, files


def test_the_generator_never_imports_daubed():
    """A corpus written by the codec under test would prove only that the
    codec agrees with itself, so nothing the generator loads, directly or
    through a repo module it imports, may come from `daubed`."""
    start = ROOT / "tools" / "make_corpus.py"
    pending, seen = [start], set()
    offenders = []
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        names, files = _local_imports(path)
        offenders += [
            f"{path.relative_to(ROOT)}: {n}" for n in sorted(names)
            if n == "daubed" or n.startswith("daubed.")
        ]
        pending += sorted(f for f in files if (ROOT / "daubed") not in f.parents)
    assert {ROOT / "tests" / "png_fixtures.py", ROOT / "tests" / "icc_fixture.py"} <= seen
    assert not offenders, offenders


_DIGEST_SCRIPT = """
import hashlib, sys
sys.path.insert(0, sys.argv[1])
from tools import make_corpus
for group in (make_corpus.corpus_files(), make_corpus.hard_cases(), make_corpus.held_out_files()):
    for f in group:
        print(f.name, hashlib.sha256(f.data).hexdigest(), " ".join(f.tags))
"""


@pytest.mark.timeout(600)
def test_two_processes_with_different_hash_seeds_generate_the_same_bytes():
    """Each xdist worker has its own hash seed, so a same-process repeat could
    not see set or dict-of-set iteration leaking into names, order or bytes.
    Order matters too: tests that take the first matching file depend on it."""
    procs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed, QT_QPA_PLATFORM="offscreen")
        procs.append(subprocess.Popen(
            [sys.executable, "-c", _DIGEST_SCRIPT, str(ROOT)],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        ))
    outputs = []
    for proc in procs:
        out, err = proc.communicate(timeout=540)
        assert proc.returncode == 0, err
        outputs.append(out.splitlines())
    first, second = outputs
    assert len(first) > 2000
    differing = [a.split()[0] for a, b in zip(first, second) if a != b]
    assert len(first) == len(second) and not differing, differing[:10]


def test_corpus_files_is_one_cached_immutable_tuple():
    files = make_corpus.corpus_files()
    assert isinstance(files, tuple)
    assert make_corpus.corpus_files() is files
    with pytest.raises(AttributeError):
        files[0].name = "changed"


# ----------------------------------------------------------------------
# Tags agree with the bytes
# ----------------------------------------------------------------------


def _size_class(longest: int) -> str:
    for limit in (16, 64, 128, 256, 1024):
        if longest <= limit:
            return str(limit)
    return "huge"


def _observed_tags(file, report, chunks, image) -> set[str]:
    """The structural tags this file should carry, from what check_one
    reports, the raw chunks and the decoded pixels, never from the spec."""
    w, h, depth, raw_ct, _c, _f, interlace = struct.unpack(">IIBBBBB", chunks[0].data[:13])
    tags = {f"ct{report['color_type']}-d{report['bit_depth']}", f"size-{_size_class(max(w, h))}"}
    if report["normalized"]:
        tags |= {"normalized", "interlaced" if interlace else "16-bit"}
    if (w * _CHANNELS[raw_ct] * depth) % 8:
        tags.add("row-padding")
    if "/" in file.name and not file.name.endswith(".png"):
        tags.add("extensionless")

    n = report["palette_len"]
    if n is not None:
        tags.add("plte-full" if n == 256 else "plte-short")
        if n <= 16:
            tags.add("plte-16")
    trns = next((c.data for c in chunks if c.type == "tRNS"), None)
    if raw_ct == 3 and trns is not None:
        alphas = np.frombuffer(trns, dtype=np.uint8)
        tags.add(
            "trns-len1" if len(alphas) == 1 else "trns-full" if len(alphas) == n else "trns-short"
        )
        if int((alphas == 0).sum()) == 2:
            tags.add("trns-two-zero")
        if np.any((alphas > 0) & (alphas < 255)):
            tags.add("trns-partial")

    order = report["ancillary_order"]
    tags |= {f"chunk-{t}" for t in order if t not in ("PLTE", "tRNS")}
    if "iCCP" in order:
        tags.add("iccp")
    if "grAb" in order:
        tags.add("grab")
        if report["grab"] is not None and min(report["grab"]) < 0:
            tags.add("grab-negative")
        if report["crc_repaired"]:
            tags.add("grab-bad-crc")
        if "PLTE" in order:
            g, p = order.index("grAb"), order.index("PLTE")
            t = order.index("tRNS") if "tRNS" in order else p
            if g < p:
                tags.add("grab-before-plte")
            elif g > t:
                tags.add("grab-after-trns" if "tRNS" in order else "grab-after-plte")
            else:
                tags.add("grab-between-plte-trns")
    # Any chunk but IDAT or IEND after the first IDAT; not any non-IEND chunk,
    # which would count the second IDAT of every split file.
    types = [c.type for c in chunks]
    if any(t not in ("IDAT", "IEND") for t in types[types.index("IDAT") :]):
        tags.add("after-idat")
    if report["color_type"] in (4, 6):
        alpha = image.pixels[..., -1]
        if np.any((alpha > 0) & (alpha < 255)):
            tags.add("alpha-partial")
    return tags


def _writing_mismatches(file, chunks) -> list[str]:
    """How the bytes were written: a fixed filter tag means every row uses
    that filter, and an IDAT tag describes the IDAT chunks actually present."""
    found = []
    idats = [c.data for c in chunks if c.type == "IDAT"]
    if file.has("idat-one") and len(idats) != 1:
        found.append(f"idat-one but {len(idats)} IDAT chunks")
    if file.has("idat-empty") and all(idats):
        found.append("idat-empty but no empty IDAT")
    if file.has("idat-many") and not (2 <= len(idats) <= 7 and all(idats)):
        found.append(f"idat-many but IDAT sizes {[len(d) for d in idats]}")
    if file.has("idat-tiny") and not (len(idats) >= 2 and max(map(len, idats)) <= 16):
        found.append(f"idat-tiny but IDAT sizes {[len(d) for d in idats]}")
    kind = next((_FILTER_KINDS[t[7:]] for t in file.tags
                 if t.startswith("filter-") and t[7:] in _FILTER_KINDS), None)
    if kind is not None:
        w, h, depth, ct = struct.unpack(">IIBB", chunks[0].data[:10])
        stride = (w * _CHANNELS[ct] * depth + 7) // 8
        stream = zlib.decompress(b"".join(idats))
        used = set(stream[:: stride + 1][:h])
        if used != {kind}:
            found.append(f"filter kind {kind} tagged, rows use {sorted(used)}")
    return found


_SHARDS = 8


@pytest.mark.parametrize("shard", range(_SHARDS))
def test_every_hand_written_file_matches_its_expect_and_tags(shard):
    """`expect` and the structural tags come from the spec a file was written
    from; check_one, the raw chunks and the decoder say what the file is. A
    disagreement means a tag the legs select by would be a lie."""
    problems = []
    for file in _hand_written()[shard::_SHARDS]:
        report = check_one(file.name, file.data)
        assert report["ok"], (file.name, report["error"])
        for key, want in file.expect:
            got = bool(report[key]) if key == "crc_repaired" else report[key]
            if got != want:
                problems.append(f"{file.name}: {key} expected {want!r}, reported {got!r}")
        chunks = png_chunks.read_chunks(file.data)
        image = png_codec.decode(file.data)
        claimed = {t for t in file.tags if _STRUCTURAL.match(t)}
        observed = _observed_tags(file, report, chunks, image)
        if claimed != observed:
            problems.append(
                f"{file.name}: tagged only {sorted(claimed - observed)}, "
                f"untagged {sorted(observed - claimed)}"
            )
        problems += [f"{file.name}: {p}" for p in _writing_mismatches(file, chunks)]
    assert not problems, problems[:20]


def test_only_hand_written_files_carry_expect():
    """The Pillow and Qt writers choose bit depth and extra chunks themselves
    and may choose differently in another build, so their files pin nothing
    beyond the writer, the intended kind and the size."""
    for file in make_corpus.corpus_files():
        writers = [t for t in file.tags if t.startswith("writer-")]
        assert len(writers) == 1, file.name
        assert bool(file.expect) == (writers[0] == "writer-hand"), file.name


# ----------------------------------------------------------------------
# Coverage, names and HELD_OUT
# ----------------------------------------------------------------------


def test_every_required_shape_is_present_often_enough():
    counts: dict[str, int] = {}
    for file in make_corpus.corpus_files():
        for tag in file.tags:
            counts[tag] = counts.get(tag, 0) + 1
    short = {t: (counts.get(t, 0), need) for t, need in REQUIRED_TAGS.items()
             if counts.get(t, 0) < need}
    assert not short, short


def test_the_flat_leg_sees_an_index_past_the_end_of_a_short_palette():
    """A flat has no transparency, so it writes such an index verbatim; only
    flat-sized files reach that half of the lump leg."""
    tagged = [f for f in make_corpus.corpus_files()
              if f.has("index-past-plte") and f.has("flat")]
    assert len(tagged) >= 2
    for file in tagged:
        img = png_codec.decode(file.data)
        assert doom_codec.flat_size_for(img.width * img.height) == (img.width, img.height)


def test_past_lump_limit_files_are_past_the_lump_codecs_limit():
    """The tag is a claim about doom_codec, so it is checked against its
    constant: raising the limit must not leave the tag quietly false."""
    tagged = [f for f in make_corpus.corpus_files() if f.has("past-lump-limit")]
    assert tagged
    for file in tagged:
        img = png_codec.decode(file.data)
        assert max(img.width, img.height) > doom_codec.MAX_DIMENSION, file.name


def test_the_sheet_family_comes_first_and_shares_one_palette():
    """test_sheet.py takes the first 12 same-palette sprites in corpus order."""
    files = make_corpus.corpus_files()
    family = [f for f in files if f.has("sheet-family")]
    assert files[: len(family)] == tuple(family)
    palettes = {png_codec.decode(f.data).palette for f in family}
    assert len(palettes) == 1


def test_no_held_out_shape_is_in_the_corpus():
    leaked = [(f.name, h.shape) for f in make_corpus.corpus_files()
              for h in make_corpus.HELD_OUT if h.matches(f)]
    assert not leaked, leaked[:10]


def test_every_held_out_shape_has_an_example_it_matches():
    """Otherwise the absence check above could pass on a predicate that
    matches nothing."""
    examples = make_corpus.held_out_files()
    for held in make_corpus.HELD_OUT:
        assert any(held.matches(f) for f in examples), held.shape


def test_names_are_unique_and_never_a_sprite_name():
    files = make_corpus.corpus_files() + make_corpus.hard_cases() + make_corpus.held_out_files()
    names = [f.name for f in files]
    assert len(names) == len(set(names))
    stems = [Path(n).name.split(".")[0] for n in names]
    sprite_like = [n for n, stem in zip(names, stems) if _SPRITE_NAME.match(stem)]
    assert not sprite_like, sprite_like


def test_the_sprite_name_check_can_match():
    for stem in ("TROOA1", "trooa1", "SHOTA0", "BOSSA2A8", "PLAYN0"):
        assert _SPRITE_NAME.match(stem), stem


# ----------------------------------------------------------------------
# Hard cases
# ----------------------------------------------------------------------


def _hard_shapes(file) -> set[str]:
    """Which hard-case rows this file covers, read from the decoded file."""
    image = png_codec.decode(file.data)
    shapes = set()
    if image.color_type == 2:
        shapes.add("truecolour-rgb")
    if file.has("grab-bad-crc"):
        shapes.add("bad-crc-truecolour" if image.color_type != 3 else
                   "bad-crc-negative-indexed" if min(image.grab) < 0 else "bad-crc-indexed")
    if min(image.pixels.shape[:2]) >= make_corpus.LARGE_SIDE:
        shapes.add("large")
    if image.color_type != 3:
        return shapes
    rgb = np.frombuffer(image.palette, dtype=np.uint8).reshape(-1, 3)
    alpha = np.full(len(rgb), 255, dtype=np.uint8)
    if image.trns:
        alpha[: len(image.trns)] = np.frombuffer(image.trns, dtype=np.uint8)[: len(rgb)]
    zero = np.flatnonzero(alpha == 0)
    opaque = rgb[alpha == 255]
    if len(zero) >= 2:
        shapes.add("two-transparent")
    if np.any((alpha > 0) & (alpha < 255)):
        shapes.add("partial-ramp")
    if image.bit_depth == 4 and len(rgb) == 15:
        shapes.add("depth4-fifteen")
    if len(rgb) < 256:
        shapes.add("plte-short")
    if not len(zero):
        shapes.add("no-transparent-index")
    opaque_keys = [c.tobytes() for c in opaque]
    if any(rgb[z].tobytes() in opaque_keys for z in zero):
        shapes.add("transparent-duplicates-opaque")
    if len(set(opaque_keys)) < len(opaque_keys):
        shapes.add("duplicate-opaque")
    return shapes


def test_hard_cases_cover_every_awkward_shape():
    cases = make_corpus.hard_cases()
    assert len(cases) >= 10
    assert sum(png_codec.decode(f.data).color_type == 3 for f in cases) >= 8
    counts: dict[str, int] = {}
    for file in cases:
        for shape in _hard_shapes(file):
            counts[shape] = counts.get(shape, 0) + 1
    need = {
        "two-transparent": 2, "partial-ramp": 2, "bad-crc-negative-indexed": 2,
        "bad-crc-truecolour": 1, "depth4-fifteen": 1, "plte-short": 1, "truecolour-rgb": 1,
        "no-transparent-index": 1, "transparent-duplicates-opaque": 1,
        "duplicate-opaque": 1, "large": 1,
    }
    short = {s: (counts.get(s, 0), n) for s, n in need.items() if counts.get(s, 0) < n}
    assert not short, short


def test_the_cli_writes_the_hard_cases_as_a_tree(tmp_path):
    assert make_corpus.main(["--hard-cases", "--out", str(tmp_path)]) == 0
    for file in make_corpus.hard_cases():
        assert (tmp_path / file.name).read_bytes() == file.data
    digests = {hashlib.sha256(f.data).hexdigest() for f in make_corpus.hard_cases()}
    assert len(digests) == len(make_corpus.hard_cases())
