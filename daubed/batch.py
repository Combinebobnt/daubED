"""Running a script over files from the command line, with no window.

```
daubed --run-script fix.py --output out/ a.png b.png
```

runs `fix.py` once per file, the same way the Scripts menu runs it once
against the open document, and saves what it changed. Without `--output` or
`--in-place` it is a dry run: the script runs and the report is printed, and
nothing is written.

**Naming the script on the command line is the consent.** There is no prompt
to ask and no digest to check it against; the user typed the path. The
"no third-party code" switches still win: `--no-addons` or `DAUBED_NO_ADDONS`
refuses the run outright, since a user who set one asked for exactly that.

**Builtin operations only.** `OPERATIONS` is a live view of the operation
registry, so this holds only because nothing here loads addons.

**Headless there is no undo**, so a raw `pixels[...] = v` the runner reports
as bypassing `daub` is still a change the user wants on disk, and is saved
like a recorded one.

**A save that would lose something is refused** unless `--accept-losses`:
there is no Save/Cancel box to put the question in, and losing a layer stack
or a palette silently is the failure this program exists to prevent. A codec
refusal always fails.

Qt-free: `app.main` dispatches here before it imports PyQt5, so a batch runs
where no display exists.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from daubed import addons, session_log
from daubed.core.history import commands
from daubed.core.progress import NULL_PROGRESS
from daubed.io import formats, palette_io
from daubed.io.refusal import SaveRefusal
from daubed.save_losses import save_losses_message
from daubed.scripting import ScriptContext, ScriptEntry, run_script, summarise

RUN_SCRIPT_FLAG = "--run-script"

#: Exit codes. `EXIT_USAGE` is also argparse's own.
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

UNTITLED = "an untitled image"

#: `summarise`'s wording for a failed run's opened files, and the batch's.
LEFT_OPEN = "Opened by the script and left open: "
OPENED = "Opened by the script: "


def wants_batch(argv) -> bool:
    """Whether `argv` asks for a batch run rather than the window."""
    return any(
        arg == RUN_SCRIPT_FLAG or arg.startswith(RUN_SCRIPT_FLAG + "=") for arg in argv[1:]
    )


def _transparent_index(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if not 0 <= value <= 255:
        raise argparse.ArgumentTypeError(f"{value} is not a palette index (0 to 255)")
    return value


def _parser() -> argparse.ArgumentParser:
    # No abbreviations: `--no-addon` must not pass for `--no-addons`.
    parser = argparse.ArgumentParser(
        prog="daubed",
        allow_abbrev=False,
        description=(
            "Run a script once per file with no window. Without --output or "
            "--in-place nothing is written."
        ),
    )
    parser.add_argument(
        RUN_SCRIPT_FLAG, dest="script", required=True, metavar="SCRIPT",
        help="the .py script to run",
    )
    parser.add_argument("files", nargs="*", metavar="FILE", help="images to run it on")
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--output", type=Path, metavar="DIR",
        help="save each changed image into DIR under its own name",
    )
    where.add_argument(
        "--in-place", action="store_true", help="save each changed image over its file"
    )
    parser.add_argument(
        "--palette", type=Path, metavar="PATH",
        help="palette for files that hold none: Doom lumps, Quake textures and sprites, Build "
             "tiles (first block is used)",
    )
    parser.add_argument(
        "--transparent-index", type=_transparent_index, metavar="N",
        help="the index a Doom picture's transparent pixels open as",
    )
    parser.add_argument(
        "--accept-losses", action="store_true",
        help="save even when the format cannot hold everything the image has",
    )
    parser.add_argument(
        addons.NO_ADDONS_FLAG, action="store_true", help="refuses the run, as it refuses addons"
    )
    return parser


#: The stderr `main` started with. A run redirects `sys.stderr` into the
#: script's own output, and a load the script asks for reports from inside it.
_report_stream = None


def _say(line: str) -> None:
    print(line, file=_report_stream or sys.stderr)


class HeadlessOpener:
    """`daub.open_path`/`open_document` with no window. Every open loads a
    fresh copy, and each document's source path is remembered so the run can
    save it."""

    def __init__(self, load, opened=()) -> None:
        self._load = load
        self._documents: list = []
        self._sources: dict[int, Path | None] = {}
        for document, path in opened:
            self._record(document, path)

    def _record(self, document, path) -> None:
        self._documents.append(document)
        self._sources[id(document)] = path

    def open_path(self, path):
        path = Path(path)
        document = self._load(path)
        if document is not None:
            self._record(document, path)
        return document

    def open_document(self, document):
        if any(open_one is document for open_one in self._documents):
            raise ValueError("that document is already open")
        document.validate()
        self._record(document, None)
        return document

    def source_of(self, document) -> Path | None:
        return self._sources.get(id(document))


class _Batch:
    def __init__(self, args, palette) -> None:
        self.output: Path | None = args.output
        self.in_place: bool = args.in_place
        self.transparent_index: int | None = args.transparent_index
        self.accept_losses: bool = args.accept_losses
        self.palette = palette
        self.failed = False
        self.saved: set[Path] = set()

    @property
    def writes(self) -> bool:
        return self.output is not None or self.in_place

    def load(self, path: Path):
        """Open `path` the way File > Open would with no prompts, or None."""
        try:
            codec = formats.codec_for(path)
            options = {}
            if self.transparent_index is not None and "transparent_index" in getattr(
                codec, "LOAD_OPTIONS", ()
            ):
                options["transparent_index"] = self.transparent_index
            document = formats.load_any(path, **options)
        except Exception as exc:
            # Fails the batch whether the command line or the script asked.
            self.failed = True
            session_log.error(f"Open failed: {path} ({type(exc).__name__}: {exc})")
            _say(f"{path.name}: could not open: {type(exc).__name__}: {exc}")
            return None
        session_log.log(f"Opened {path}")
        if getattr(codec, "NEEDS_PALETTE_ATTACH", False):
            if self.palette is not None:
                merged = document.palette.with_rgb_from(self.palette)
                commands.set_palette(document, merged, description="Load Palette")
                document.history.mark_clean()
            else:
                _say(
                    f"{path.name}: opened on a placeholder grey ramp; "
                    "pass --palette to attach real colours"
                )
        for warning in document.warnings:
            _say(f"{path.name}: {warning}")
        return document

    def run(self, entry: ScriptEntry, source: bytes, path: Path | None) -> None:
        """One run of the script: against `path`'s document, or none."""
        if path is None:
            document, opened = None, ()
        else:
            document = self.load(path)
            if document is None:
                return
            opened = ((document, path),)
        opener = HeadlessOpener(self.load, opened)
        ctx = ScriptContext(
            [] if document is None else [document],
            document,
            progress=NULL_PROGRESS,
            opener=opener,
        )
        outcome = run_script(entry, source, ctx)

        if outcome.output:
            # A closed pipe raises out of here; `main` stops the batch on it.
            sys.stdout.write(outcome.output)
            sys.stdout.flush()

        def name_of(doc) -> str:
            source_path = opener.source_of(doc)
            return UNTITLED if source_path is None else source_path.name

        short, lines = summarise(outcome, name_of)
        prefix = "" if path is None else f"{path.name}: "
        session_log.at_level(outcome.log_level, prefix + short)
        _say(prefix + short)
        for line in lines:
            # Nothing stays open with no window.
            _say("  " + line.replace(LEFT_OPEN, OPENED, 1))
        if not outcome.ok:
            if outcome.detail:
                _say(outcome.detail)
            self.failed = True
            return
        if not self.writes:
            return

        if self.in_place:
            # In place, a collision only exists inside one run: two copies of
            # one file both changed. A later run reopening a saved file is fine.
            self.saved = set()
        # An untitled document fails even unchanged: one built whole before
        # `open_document` was marked after it was built, so it reads as unchanged.
        untitled = [doc for doc in outcome.opened if opener.source_of(doc) is None]
        seen: set[int] = set()
        for doc in (*outcome.changed, *outcome.bypassed, *untitled):
            if id(doc) in seen:
                continue
            seen.add(id(doc))
            source_path = opener.source_of(doc)
            if source_path is None:
                _say(f"{UNTITLED}: not saved, it has no file name")
                self.failed = True
                continue
            if not self.save(doc, source_path):
                self.failed = True

    def save(self, document, source_path: Path) -> bool:
        target = source_path if self.output is None else self.output / source_path.name
        name = source_path.name
        key = target.resolve()
        if key in self.saved:
            _say(f"{name}: not saved, {target} was already written by this batch")
            return False
        try:
            refusal = formats.refusal_for(document, target)
        except formats.UnknownFormatError as exc:
            # A read-only format says so in its own `CANNOT_WRITE` sentence.
            _say(f"{name}: not saved: {exc}")
            return False
        if refusal is not None:
            session_log.warning(f"Save refused: {target} ({refusal})")
            _say(f"{name}: not saved: {refusal}")
            return False
        if not self.accept_losses:
            message = save_losses_message(document, target)
            if message is not None:
                _say(f"{name}: not saved, pass --accept-losses to save anyway:")
                for line in message.splitlines():
                    _say(f"  {line}" if line else "")
                return False
        before = len(document.warnings)
        try:
            formats.save_any(document, target)
        except SaveRefusal as exc:
            session_log.warning(f"Save refused: {target} ({exc})")
            _say(f"{name}: not saved: {exc}")
            return False
        except Exception as exc:
            session_log.error(f"Save failed: {target} ({type(exc).__name__}: {exc})")
            _say(f"{name}: not saved: {type(exc).__name__}: {exc}")
            return False
        document.history.mark_clean()
        self.saved.add(key)
        session_log.log(f"Saved {target} as {formats.format_name_for(target)}")
        _say(f"{name}: saved {target}")
        for warning in document.warnings[before:]:
            _say(f"{name}: {warning}")
        return True


def main(argv) -> int:
    """Run the batch `argv` (with the program name first) describes, and
    return the process's exit code."""
    global _report_stream
    _report_stream = sys.stderr
    try:
        return _main(list(argv))
    finally:
        _report_stream = None


def _main(argv: list) -> int:
    try:
        # Intermixed, so a flag may sit between two file names.
        args = _parser().parse_intermixed_args(argv[1:])
    except SystemExit as stop:
        return EXIT_USAGE if stop.code is None else int(stop.code)

    switch = addons.NO_ADDONS_FLAG if args.no_addons else addons.disabled_by(argv)
    if switch:
        _say(f"daubed: {switch} is set, which refuses running a script too")
        return EXIT_USAGE

    script = Path(args.script)
    try:
        source = script.read_bytes()
    except OSError as exc:
        _say(f"daubed: cannot read the script {script}: {exc.strerror or exc}")
        return EXIT_USAGE
    entry = ScriptEntry(script.stem, script.stem, script)

    files = [Path(name) for name in args.files]
    if args.output is not None or args.in_place:
        # One file named twice (overlapping globs) would run the script twice.
        seen: dict = {}
        for path in files:
            key = path.name if args.output is not None else path.resolve()
            if key in seen:
                target = args.output / path.name if args.output is not None else path
                _say(f"daubed: {seen[key]} and {path} would both be saved as {target}")
                return EXIT_USAGE
            seen[key] = path

    palette = None
    if args.palette is not None:
        try:
            palette = palette_io.read_palettes(args.palette).palettes[0]
        except (palette_io.PaletteReadError, OSError) as exc:
            _say(f"daubed: cannot read the palette {args.palette}: {exc}")
            return EXIT_USAGE

    if args.output is not None:
        try:
            args.output.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _say(f"daubed: cannot create {args.output}: {exc.strerror or exc}")
            return EXIT_USAGE

    session_log.log(f"Batch: {script} over {len(files)} file(s)")
    batch = _Batch(args, palette)
    try:
        if not files:
            batch.run(entry, source, None)
        for path in files:
            batch.run(entry, source, path)
    except KeyboardInterrupt:
        _say("daubed: interrupted; files already saved stay saved")
        return EXIT_INTERRUPTED
    except BrokenPipeError:
        # Whatever reads the script's output went away: stop, as a pipeline
        # stage does, without a crash dump.
        _silence_stdout()
        _say("daubed: standard output was closed; stopped, files already saved stay saved")
        return EXIT_FAILED
    return EXIT_FAILED if batch.failed else EXIT_OK


def _silence_stdout() -> None:
    """Point stdout at the null device, so the flush at exit cannot raise
    the same broken pipe again."""
    try:
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):
        pass


__all__ = [
    "EXIT_FAILED",
    "EXIT_INTERRUPTED",
    "EXIT_OK",
    "EXIT_USAGE",
    "HeadlessOpener",
    "RUN_SCRIPT_FLAG",
    "main",
    "wants_batch",
]
