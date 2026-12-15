# Codecs: format tiers and the codec contract

`AGENTS.md` holds the rules; this doc holds the reasons behind them. Read it before adding a
codec or a corpus leg.

## Format tiers

The primary correctness signal is the round-trip corpus test: load and re-save every PNG in a
large corpus and assert pixels, bit depth, `PLTE`, `tRNS`, `grAb` and the ancillary chunk
set survive. The corpus is generated (`tools/make_corpus.py`) so every run has it: a deterministic
script writes a couple of thousand files covering the shapes real sprite sets carry, through its
own hand-built chunks and filters, through Pillow's encoder and through Qt's (libpng), so the
legs read more than one writer's habits. It cannot stand in for a file another project's tools
wrote; the real-lump leg over a Freedoom IWAD covers that for lumps.

**Not every format earns that full corpus round-trip bar.** PNG and the native `.daub` format
are load-edit-save-repeatedly targets for this project's actual users, so they get the full
corpus-round-trip discipline. A format that is realistically an import-once or export-once door
(JPEG, WebP's lossy mode, PCX, ICO, DDS, or an engine-native format from outside Doom's own
lineage) does not need to survive a round trip at all: a handful of synthetic fixtures plus a
manual sanity check is enough, and the save UI has to be honest that the format is one-way rather
than silently claim a fidelity guarantee no corpus backs up.

**BMP, TGA and TIFF sit between the full-round-trip tier and the import/export tier**, so they
are named here rather than left to be inferred from either list. Their pixels are lossless
(indices, palette RGB and bit depth all survive), but none of the three can hold `grAb`, so none
meets the full round-trip bar however well its codec works. Each gets a corpus leg over the
subset it can represent, run by `tools/corpus_roundtrip.py` under its own flag and gated in
`tests/test_png_corpus.py`, plus fixtures for everything outside that subset. TIFF's `ColorMap`
is mandated to hold exactly 2^bits entries, so its leg compares the palette over the original
length only, and a TIFF's own extra tests put its bytes in front of libtiff through ImageMagick
where that is installed (defined only there, never skipped, to keep the skip count fixed).

**The subsets are not the same one**, which is why they are separate legs rather than one run
twice: TGA's 32-bit truecolour carries a real alpha channel that a 24-bit BMP has to drop, while
TGA's colour-mapped mode is 8-bit only, so the sub-8-bit indexed files BMP keeps sit outside
TGA's leg instead. TIFF declares its alpha and writes 1, 4 and 8-bit indexed, so it covers both.

**Doom's own lump formats sit in the same middle tier as BMP, TGA and TIFF, for a format reason
rather than a codec limitation.** A lump stores no palette at all, so a palette and any sub-8-bit
depth are outside the format by construction, not merely dropped by this codec; a picture's
sprite offsets, though, are native to its own header and do survive. `.lmp` and `.flat` each get
a corpus leg over the subset they can represent (indexed images, with no more than one
transparent palette index), run by `tools/corpus_roundtrip.py --via-lump` and gated in
`tests/test_png_corpus.py`, plus fixtures for everything outside that subset.

## The generated corpus

**Adding a shape** is a generator entry in `tools/make_corpus.py` plus its tags. Every
hand-written file carries the facts its writer intended, and `tests/test_make_corpus.py` checks
them against what the round-trip harness reports for the bytes, so a tag cannot drift from the
file. Add the tag to that test's required list with a minimum count. Files from the Pillow and Qt
slices carry only tags their writer cannot change between builds (the writer, the intended kind,
the size), since bit depth and extra chunks are those libraries' choice.

**A shape the legs cannot hold goes in `HELD_OUT`**, with a one-sentence reason: a design loss
(colour-key `tRNS` on greyscale or RGB, which the document model drops with a warning; extra chunks
on a file that takes the Pillow fallback) or a defect not yet fixed. The contract test keeps every
`HELD_OUT` shape out of the corpus, and `--held-out` writes examples to reproduce with. A leg that
has a subset reason (BMP, TGA, TIFF, GIF, lump, conversion, sort) excludes a shape it cannot
represent there instead; the codec, document, native and APNG legs have no subset.

**Manifest pins, not counts.** `tests/test_png_corpus.py` compares the files the codec reports as
CRC-repaired or renumbered against the matching tagged sets, each with a non-empty floor, so a
generator change cannot turn an exact-set pin into an empty-equals-empty pass. The `iCCP` files get
a floor of their own because the colour check's positive control runs over them.

**Deterministic without a byte hash.** Compressed bytes depend on the zlib, Pillow and Qt builds,
so nothing pins a digest. Randomness comes only from `numpy.random.PCG64`'s raw stream, seeded per
file from its name, and no set iteration decides order or content; a test runs the generator under
two hash seeds in two processes and requires identical output.

## An index past the end of a short palette

A malformed indexed file can hold a pixel whose index is at or past the end of its `PLTE`. Paint
tools cannot make one, so it only ever arrives in a file. **The document keeps that index verbatim
and displays it as transparent**: the palette's LUTs are padded to 256 entries, and nothing remaps
the pixel into range, which would be the requantisation this program refuses everywhere else.
What each writer does with it, opened indexed or opened as truecolour with save-back on (where the
remembered index brings it back):

- **PNG, `.daub`, APNG, TIFF, PCX, ICO and CUR** keep the index. TIFF, PCX, ICO and CUR pad their
  colour table with opaque black; ICO and CUR reload the entry the pixel uses as `(0, 0, 0, 0)`,
  so it stays transparent.
- **BMP and TGA** keep the index and pad the colour table with opaque black up to the highest
  index written, which is exactly what their readers pad a short table to, so the file reloads
  with the same palette and without the reader's short-table warning. Black because the
  document's colour for such an index is `(0, 0, 0, 0)`; opaque because these tables carry no
  alpha.
- **GIF** keeps the index and sizes its colour table to cover the highest index in any frame,
  padded with opaque black, rather than refusing an index past the power-of-two table its
  palette would otherwise round up to.
- **A Doom picture lump** writes the pixel as a post gap, like any transparent pixel, so it
  reloads as the gap index. A **flat** and a **Quake MIPTEX** have no transparency and write the
  index verbatim, as they do a transparent in-range index.
- **WebP, AVIF and OpenRaster** store colour, so the pixel reloads as truecolour `(0, 0, 0, 0)`.
  JPEG has no alpha and writes it as a colour.
- **Converting to indexed with no remembered index** puts the pixel, `(0, 0, 0, 0)` in
  truecolour, on the first entry holding exactly that colour, else the lowest transparent entry,
  else a transparent entry appended at the palette's end (so an index equal to the old length
  stays put). The renumbering warning counts it when that is not its own index, but opening a
  file as truecolour does not announce it, since the save back restores it exactly.

No writer names "will turn opaque black" as a save-time loss: `losses` answers without a pixel
scan, the shape only comes from a malformed file, and Pillow already shows such a pixel as opaque
black, in the PNG it came from as much as in a BMP. The generated corpus carries the shape in
every leg.

## The codec contract

**Why the writer methods are all-or-nothing.** A writing codec implements `save`, `losses(doc)`
and `refusal(doc)`, and a read-only codec implements none of them. An optional `losses` hook lets
a codec that never implemented one claim losslessness by omission, and a stubbed `save`/`losses`
on a read-only codec is the same hole from the other side, both the opposite of what the seam is
for.

**Why `LOSSES_READ_TARGET` exists** (ICO, CUR and TIFF). A multi-size icon's other images, or a
multi-page TIFF's other pages, live only in the file on disk once the document has been saved
elsewhere, so a save back over it would otherwise destroy them with nothing said. That is the
only reason such a codec's `losses` may read the existing file's header.

**Why `refusal` is separate from `losses`: the two want opposite UI.** A loss is something the
user may accept with Save; a refusal (the one sentence saying this document cannot be written in
this format at all) has no Save to offer, and a window handed it as one more entry in a list of
losses cannot tell the two apart. A refusal raised from `save` as a `SaveRefusal` subclass is
shown in the same OK-only box.

**Reading without ever writing is a real, supported shape, not a stub state.** DDS is the first
format here that only ever leaves through another format's save; its `CANNOT_WRITE` sentence is
what `formats.save_any`/`losses_for` surface verbatim when something asks for a target it cannot
write.
