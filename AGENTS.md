# AGENTS.md

General-purpose image editor with first-class indexed (palette) images,
PyQt5 + numpy. Start with `README.md` for what this is and `docs/DESIGN.md`
for why. The roadmap and backlog live in the private `maintainer/` repo, not
here.

## Hard rules

- **`core/` and `io/` must never import PyQt5.** This is a test, not a
  guideline: it keeps the whole fidelity suite runnable headless, and it stops
  Qt types leaking into the document model.
- **Indices are authoritative in indexed documents.** Never store RGBA and
  quantise back on save. Doom's palette has duplicate colours, *and the index
  sprites usually keep transparent (247) repeats its black*, so requantisation can punch holes
  in an image by colour proximity alone.
- **Never write into a `.wad` or `.pk3`.** The WAD the real-lump tests read
  is read-only input. Extract a copy to `/tmp` if a test ever
  needs writable files.
- **Saving is atomic**: write a temp file in the destination directory,
  `fsync`, then `os.replace`. A crash mid-save must never truncate the user's
  existing file. This program exists partly because saving was unreliable
  elsewhere. Treat a save-path regression as a release blocker.
- **Anything Qt paints into must be Qt-allocated**, then wrapped with numpy
  once via `bits()`/`setsize()`/`frombuffer()`/`reshape()`. A QImage
  constructed over a numpy buffer is safe only while Qt merely *reads* it;
  Qt detaches and copies on the first write, after which the two views
  silently disagree. Never call `bits()` twice on the same image.
- **No GPU backend without new measurements.** CPU-only is a deliberate
  decision backed by measurement, not an unfinished task.
- **Every edit to a document goes through `core/history/commands.py`**, never
  through `Document`'s mutators directly. `Document` is the model and stays
  unaware of undo: a model that recorded its own history could not be used to
  *replay* history without recording the replay. A UI call site that reaches
  past the commands is an edit the user cannot take back, and the test suite
  discovers `Document`'s mutating methods from its source and requires each to
  have a recorded command, so adding a mutator without one fails the run.
- **A tool that writes pixels must `touch()` the layer and then invalidate
  with `accounts_for=` that layer**, in that order. The compositor records the
  revision it is handed; acknowledging before the touch names a revision the
  layer has already moved past, and the fallback is a silent full
  recomposite, which reads as "the narrow rect does not work" rather than as
  an error. Acknowledging the *wrong* layer is worse: it shows stale pixels
  the user has no way to detect. `render/compositor.py` carries the reasoning.
- **A tool's in-progress state reaches the display through a `ToolContext`
  callback, never by the canvas reading the tool.** A rubber band mid-drag is
  not document state, so it must not be written into the document: that is an
  unrecorded edit, and one per mouse-move at that. The other direction is no
  better: a canvas that reached into the tool for its private state would make
  every tool untestable without a widget, which is the whole reason `tools/` is
  Qt-free. Add a callback to `ToolContext` and let the window install it.
- **Ask a tool whether it is live; never infer it from whether a stroke is in
  progress.** The two look interchangeable and are opposites at the moment
  that matters: the view clears its stroking flag *before* the release
  handler runs, so the state where a tool is holding uncommitted content after
  a drag is exactly the state where "a stroke is in progress" is false. A
  commit path guarded on the stroke flag therefore returns early at the one
  moment there is content to lose, silently and with no history item able to
  bring it back. `Tool.is_live` answers the real question (*is there
  something outstanding that a commit would land*), so it is a property a
  tool overrides, not a capability flag set once. Focus loss cancels an
  ordinary stroke and leaves alone a live tool, or an empty typing
  placement (`Tool.is_awaiting_input`, which is not a kind of live: there is
  nothing to land); Escape cancels any of the three, from the canvas or from
  any control in the main window that declines the key, except that typed
  text takes two (the first only stops typing and keeps it,
  `Tool.stop_typing`), and only the canvas's own Escape also deselects.
- **A shortcut is declared in `ui/command_registry.py`, never inline.** Every
  command the program has is a row there, and `_add_action` reads the default
  from it, so an action created with a literal key is one the keybind editor
  cannot see, cannot list and cannot change, and the failure is invisible
  because the key itself works fine. Two enabled actions sharing a sequence is
  worse still: Qt activates *neither*, with no error anywhere, which is why the
  editor refuses a clash rather than storing it. (Not to be confused with
  `core/history/commands.py` above: that is the undo tier, this is the key
  table.)
- **A tool option's default is its schema `default`; the store holds only the
  diff.** Same arrangement as the key bindings, for the same reason: a config
  holding every value pins today's numbers for anyone who has run the program
  once, so a later build changing a default never reaches them and it reads as
  the release notes being wrong. Pruning belongs beside the schemas
  (`tools/defaults.py`) and is called by the writer, never by the settings
  setter: the storage layer has no business knowing what a default is.

  **And "does this tool own this option" is a different question from "is this
  option declared".** `tools/defaults.py`'s `owned_options` is the only test
  that answers the first, and using the second in its place is a silent bug
  with a live example: the selection tools' combine mode is in
  `options_schema()`, reports as built and answers through `option()`, so
  `find_option` returns it, but `SelectionToolBase` keeps it *out* of the
  instance dict because it is one value shared by four tools. A guard phrased
  against the schema therefore lets a per-tool key write the shared class
  attribute, and one tool's stored setting silently decides what all four get.
  Measured: with that guard on `find_option`, a stored
  `{"select": {"combine": "subtract"}}` puts every selection tool on Subtract.
  The ownership test is needed on the **read** path as much as the write one.

- **A new full-width horizontal row is a new chrome band.** Name it in
  `tools/chrome_density.py`'s `_band_widgets` and add it to `MEASURED_BANDS`,
  then re-run the measurement. The harness cross-checks the geometry Qt reports
  against where ink actually lands, so an unnamed band's ink belongs to no band
  at all and is reported as "ink at rows X..Y belongs to no band" - which reads
  like a rendering defect rather than like a harness nobody updated.

  **A dock is not a band, and adding one to `MEASURED_BANDS` is wrong.** The
  tool measures a stack of horizontal strips across the window's full width and
  reports each one's height; a dock is a vertical column beside the canvas, so
  it has no height in that stack to report. No dock has ever been listed there.
  What docks do constrain is the window's *minimum* size, since a column of
  them stacked together is what pushes it past the size the window opens at,
  and `tests/test_main_window.py` pins that it still fits. That test is the
  check a new dock needs, not this one.

## Testing

The round-trip corpus test is the primary correctness signal, not a nicety:
load and re-save every PNG in a large corpus (generated, below) and assert pixels, bit
depth, `PLTE`, `tRNS`, `grAb` and the ancillary chunk set survive. Acceptance
is *semantic* identity, never a checksum: zlib settings legitimately differ.

**Format tiers.** PNG and `.daub` get the full corpus round trip above. BMP,
TGA, TIFF, `.lmp` and `.flat` are the middle tier (BMP, TGA and TIFF cannot
hold `grAb`; a lump holds no palette), so each gets a corpus leg over the subset it can represent
(`tools/corpus_roundtrip.py`, gated in `tests/test_png_corpus.py`) plus
fixtures for the rest. A TIFF test that hands its bytes to libtiff through
ImageMagick is defined only where ImageMagick is installed, never skipped, to
keep the skip count fixed. Import/export doors (JPEG, lossy WebP, PCX, ICO,
DDS, engine formats outside Doom's lineage) get synthetic fixtures only, and
the save UI must say the format is one-way rather than claim a fidelity
guarantee no corpus backs up. Before adding a codec or a corpus leg, read
`docs/CODECS.md`, which holds the reasons.

**Every codec implements `load`, `FORMAT_NAME` and `WRITABLE`**, dispatched by
`io/formats.py`; a contract test walks `CODECS`. A writing codec also
implements `save`, `losses(doc)` and `refusal(doc)`; a read-only one (DDS)
implements none of the three and declares `CANNOT_WRITE`, one sentence worded
for a user rather than as a type name. `losses` and `refusal` answer from the
document alone, never flattening it: they run on every save. Only a codec
declaring `LOSSES_READ_TARGET` (ICO, CUR, TIFF) receives the destination as
`target=`, and may read that file's header, bounded, never its pixels;
`refusal` stays path-free. A refusal only the flattened pixels reveal is
raised from `save` as a subclass of `io/refusal.py`'s `SaveRefusal`, shown in
the same OK-only box as any other refusal.

Compositor changes are verified by diffing against a slow, obviously-correct
numpy reference implementation. Keep that reference permanently; every
renderer defect found while designing this program was invisible to timing
measurements and looked fine on screen.

**The truecolour display is pinned within 1/255 of that reference, not
byte-for-byte.** The display composites through `render/fast_rgba.py` (the
same formulas in float32, invisible layers skipped), since the float64
reference is too slow for large documents. An RGBA display assertion goes through
`tests/display_oracle.py`'s `assert_display_matches` with a tolerance of one
step per channel; anything wider is a defect, not a tolerance to raise. What
is saved (`save_flatten`) and every indexed display stay exact, and their
tests stay byte-exact.

**Run the suite through the project venv (`.venv/bin/python -m pytest`), not a
bare `pytest`.** Several codecs use Pillow, either as a fallback or as an
outside oracle, and Pillow's behaviour differs enough between versions to
change a result, so a bare `pytest` that picks up the system interpreter can
report a defect in this project that does not exist.

**`tools/xvfb_screenshot.py` screenshots the real app** under the `xcb`
platform against a throwaway Xvfb on a TCP display (so it also runs where a
sandbox blocks AF_UNIX sockets); `--file PATH` opens a document first, and
the mechanism is in its docstring. Use it before deferring a layout question to the user or
trusting a chrome/dock change from code reading: the suite runs `offscreen`,
which paints nothing inspectable and lays out differently from `xcb`. It is a
pre-check, not a replacement for the user's eyes-on pass, and not part of the
gate.

**A `perf_trace` hook costs a few trivial calls while off** and never sits
in a numpy loop body (its docstring, "Zero cost when off").

**Help screenshots come only from `tools/help_screenshots.py`**, never by
hand (`--only NAME` regenerates one). A UI change to something pictured
regenerates its image in the same commit.

**The suite runs in parallel by default**: `pytest.ini`'s addopts carry `-n
auto --maxprocesses 4 --dist worksteal`, so the full gate is a plain
`.venv/bin/python -m pytest` (about 10 minutes, measured 2026-12-11).
**The cap of 4 is deliberate**: the suite competes with other work on the
machine, and a slower gate is the accepted price. Don't raise it as a
speed-up. For the same reason `tests/conftest.py` gives each worker one BLAS
thread, a tiled-kernel pool of 2 instead of the shipped 8, and a recomposite
band pool and a resize band pool of 2 each instead of the shipped 4. For a one-off faster run, `--maxprocesses 8` raises
the cap (a bare `-n 8` is still capped at 4). Pass `-n 0` to debug with `pdb`
or `-s`, which xdist swallows. Keep `worksteal`, not `load`: the corpus legs are
adjacent in collection order, `load` puts them all on one worker, and the run
is barely faster than serial. `requirements-dev.txt` has the dated
measurements behind both choices, taken when the suite was about half as long.

**The corpus is generated, so a clean clone runs the whole gate.**
`tools/make_corpus.py` builds every corpus file in memory, deterministically,
once per test process: a couple of thousand PNGs covering the shapes real
sprite sets carry (bit depths 1 to 16, short palettes, `tRNS` of every
length, two transparent indices, `grAb` with negative offsets or a corrupt
CRC, `iCCP`, chunks in unusual orders, every filter type, split and empty
IDATs, Adam7, extensionless lump files). Most files come from its own hand
writer; slices come from Pillow's encoder and Qt's (libpng), so a leg reads
more than one writer's habits. Nothing is downloaded and nothing is
third-party art, and it never imports `daubed`: a corpus written by the codec
under test proves only that the codec agrees with itself. Its `hard_cases()`
are the dozen-odd awkward sprites the end-to-end tests open, through
`tests/hard_cases.py`. `.venv/bin/python tools/make_corpus.py --out DIR` writes the
corpus as a tree to look at (`--hard-cases`, `--list` for names and tags).

Before adding a corpus shape or a `HELD_OUT` row, read `docs/CODECS.md`,
"The generated corpus". `tools/corpus_roundtrip.py PATH` runs the same legs over any archive or tree
of PNGs you have, outside the gate; with no path it runs the generated corpus.

One test group needs a file that is not in this repo:

- `DAUBED_DOOM_LUMPS`: a WAD whose every decodable sprite, patch and flat lump
  `tests/test_doom_real_lumps.py` decodes against an independent reference
  decoder and round-trips (a Freedoom IWAD's few thousand lumps take
  seconds). It is the lump codec's primary check, and the only check against
  files another project's tools wrote. The WAD is read, never written. Hosted
  CI fetches Freedoom 0.13.0 for it (`.github/actions/freedoom-iwad`).

Without it the real-lump cases are filtered out at collection, not skipped,
so the run stays green and its summary line shows no trace of them. A release
gate run sets it. **Don't trust a specific count carried forward in prose
here**: it has gone stale before. Derive the current figure by diffing a run
with the variable set against one without.

**The skip count is 1 on every Linux run of the full suite**, with or without
`DAUBED_DOOM_LUMPS`, as an ordinary user with a system font installed (root
skips one save test and a machine with no `.ttf` two text tests; Windows skips
the POSIX-only save tests on top). A
rising count means something masked as unrunnable that should have run: filter
an unrunnable case out of its parametrize list at collection instead of
`pytest.skip`-ing it, and guard every filtered list against coming out empty.

**Windows runs the suite as a required CI job** (`offscreen`, DejaVu from
the `dejavu-fonts` action). `real_message_box` tests are deselected there (a
shown `QMessageBox` crashes Qt 5.15.2 offscreen on Windows); 23 skip on a
full run (2026-12-15). Its text measures ~1% wider, so an exact Linux layout
check may need `WINDOWS_TEXT_MARGIN` (`tests/test_toolbars.py`).
The Windows build leg's licence texts come from a table, not a package
database (`tools/host_licences.py`).

`DAUBED_TEST_FILE_OPEN_QUEUE` (`app.py`, read in `main()`) is a different
kind of seam: a pathsep-joined list of paths `main()` offers to the
file-open relay before draining it, standing in for a macOS `QFileOpenEvent`
that PyQt5 cannot construct on any platform. It fabricates a delivery that
never happens outside a test process, so `tests/test_app.py`'s subprocess
harness clears it explicitly rather than trust the developer's shell has no
stale value set.

## Prose style

**No `--` or em dash as a clause separator**, in comments, docstrings, messages
or docs. Use a comma, a colon, parentheses, or a new sentence, whichever the
site actually wants; a blind replacement with a single hyphen produces a dash
doing a job a hyphen cannot. The repo was swept once already, so the surrounding
style is now consistent and matching it keeps it that way.

Seventeen `--` survive outside this file and must stay, because in each the
dash is syntax rather than prose: `bootstrap.py`'s `["--"]` is a
`gnome-terminal` argv separator, `io/daub_doc.py`'s module docstring draws a
directory tree in which `|--` and `` `-- `` are the drawing characters,
`core/document_groups.py` and `core/document_set.py` carry `# -- queries ---`
style section dividers, and `tests/test_codec_probes.py`'s canned ImageMagick
listing holds an `r--` mode string. A grep-driven pass that "finishes the job"
breaks them. Count with:

```
git grep -nIE '[^-]--([^-a-zA-Z]|$)' -- . ':!AGENTS.md' ':!LICENSE' ':!packaging/' ':!tools/' ':!README.md' ':!.github/'
```

which should print 17 (2026-12-12). This file is excluded because naming the
exceptions quotes the character, `-I` keeps the help screenshots' PNG bytes
out, and in `packaging/`, `tools/`, `README.md` and the workflows under
`.github/` a leading double dash is a command-line flag, so adding a flag to
a build script or a workflow step must not move the count.

## Private maintainer repo

Running `git` inside `maintainer/` operates on that repo; running it from the project root operates on this one.

**Never cite a private planning document from public source.** No comment,
docstring, error message or test in this repo may point at `maintainer/`, or at
a plan, a task list, a survey, or any other file that lives only there.
Anyone who clones this repo cannot open those files, so a citation gives them a
dead pointer instead of an answer, and it reads as a missing file rather than as
a deliberate arrangement.

**Inline the reason instead.** If a decision needs justifying where it is made,
state the load-bearing fact in one sentence ("real sprites can carry a corrupt
CRC on their `grAb` chunk", "measured exact at devicePixelRatio 1 and 2")
and let the private document keep the long-form derivation. That is strictly
better for the public reader anyway: the fact travels with the code, and cannot
go stale against a file they will never see.

**This file and `tests/test_help_pages.py` are the only exceptions**, because
explaining the arrangement (this file) or checking every shipped help page for
one (that test, over `daubed/help/*.md`, with the same pattern) are the two
things that genuinely require naming it. Keeping the repo clean otherwise is
checked by:

```
git grep -nE 'maintainer/|[A-Z0-9_]+_PLAN(\.md)?\b|[A-Z0-9_]+_SURVEY\b|TODO\.md|[Tt]he TODO\b|[Tt]he plan\b|([Pp]hase|PHASE|[Ss]tage|STAGE)[ _-][0-9]' \
  -- . ':!AGENTS.md' ':!tests/test_help_pages.py' ':!tests/test_palette_preview_dock.py' ':!.gitignore'
```

which should return nothing. It catches a bare plan filename, "the plan" and a
numbered phase or stage as well as the named files, since each of those has
turned up in a comment. `.gitignore` names the directory because it has to, and
`tests/test_palette_preview_dock.py` is excluded as a false positive, not as a
third exception: a palette cycle has phases of its own, and its "Phase 1 / 4"
is the dock's label, not a citation.

**The same goes for any private file the tests were once run against**: no
count, hash, member name or description of one belongs in this tree. A fact
learned from real files is stated about real files in general ("real sprite
sets hold files with two transparent indices") or about the generated corpus,
and a design reason that rested on a count keeps the reason and loses the
count. Checked by:

```
git ls-files -z -- . ':!AGENTS.md' | xargs -0 perl -0777 -ne 'next if -B $ARGV; s/\s*\n\s*(?:#+|\/\/+)?\s*/ /g; while (/((?i:(?:reference|real-world|real|frozen|private|asset) corpus|corpus snapshot|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[0-9]+) (?:real )?(?:corpus files|real (?:files|textures|sprites))|reference (?:sprite set|files)|corpus of about)|(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{4,}) (?:corpus|reference)\b)/g) { print "$ARGV: $1\n" }'
```

which should print nothing (2026-12-13). It joins lines first, folding a
comment's `#` or `//`, because a phrase split across a line break is
invisible to `git grep`.
