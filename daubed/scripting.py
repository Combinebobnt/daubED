"""Running a user's Python script once against the open documents.

A script is a `.py` file in the scripts folder. It runs with one global,
`daub`, a `ScriptContext`, which is the whole supported API: the documents,
the registered operations and their saved presets, a recorded way to write
pixels, the history commands, progress, and opening files.

**One undo entry per document.** Every edit a script makes through `daub`
pushes its own history item as it goes, exactly as the same edit made by hand
would, and a run that finishes folds each changed document's items into one
`Script "<title>"` entry. That is the macro arrangement, for the macro's
reason: one `Ctrl+Z` backs out the whole run.

**A failed or cancelled run rolls back every document it changed**, which is
where scripts and macros part. A macro keeps the steps a cancel interrupted,
because the user can see a macro's step boundaries; a script has none, so
"what was kept" would be an accident of where its loop happened to be. Only
documents whose history moved are rolled back: undoing nothing would still
clear a redo list the user may have wanted.

**Marks are item identities, never counts**, as `ops/macro.py` explains: a
full stack evicts on every push, so its length stops rising. A mark that
eviction took cannot be rolled back to, and the outcome says so per document
rather than raising out of the handler.

**`edit_pixels` exists because a raw write is an edit nobody can undo.**
`layer.pixels[...] = v` changes the document without telling the history, and
the next recorded item's "before" then already contains the change. The block
takes a copy on entry, compares on exit and records the difference, as a
pixel diff when that is the cheaper tier. Recording anything *inside* the
block is refused at its exit for the same reason: the item recorded there
captured the unrecorded write as its starting point.

**An unrecorded write is detected, not prevented.** Each document's layers
and palette are checksummed at the start. A document whose content changed
while nothing was pushed is named in the outcome. A bypass mixed with recorded
edits on the same document is not caught: once the history moved, a changed
checksum is what it should be.

**No sandbox.** A script is ordinary Python with the user's full privileges,
the same as a `.py` addon, and is consented to the same way: a digest of the
exact bytes, asked about again whenever they change. The prompt is the
window's; the bytes it was shown are the bytes `run_script` is handed.

**The console runs each statement as a run of its own**, through the same
`execute`, so a statement gets one `Console "<line>"` entry per changed
document and a failing one rolls back only itself. One `ScriptContext` lasts
the whole console session and is rebound to the open documents before each
statement, so a `d = daub` handle keeps working. Between statements `daub`
refuses every call that acts: there is no mark for such a call to fold or roll
back against.

Qt-free, so the runner and the whole API are testable headless and a later
command-line entry needs no display.
"""

from __future__ import annotations

import builtins
import io
import os
import zlib
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Mapping

import numpy as np

from daubed import preset_store
from daubed.addons import describe, detail, user_data_dir
from daubed.core.geometry import bounding_rect_of_mask
from daubed.core.history import commands
from daubed.core.layer import Layer, layer_refusal
from daubed.core.progress import NULL_PROGRESS, Cancelled, Progress
from daubed.core.selection import pack_mask
from daubed.ops import OPERATIONS
from daubed.ops.base import OperationRefused
from daubed.ops.macro import Macro, MacroError, MacroStep, prepare, roll_back, slugify
from daubed.ops.provenance import apply_tagged

#: Points the scripts folder somewhere else, replacing the default outright,
#: the way `DAUBED_MACRO_PATH` does for macros.
ENV_SCRIPT_PATH = "DAUBED_SCRIPT_PATH"

#: The `__name__` a script runs under. Anything but `"__main__"`, so the
#: usual `if __name__ == "__main__":` guard runs nothing.
SCRIPT_MODULE_NAME = "__daubed_script__"

#: What one `edit_pixels` block's item is called before the run folds it.
EDIT_DESCRIPTION = "Script Edit"


class ScriptError(Exception):
    """Something a script asked `daub` for cannot be done. Raised into the
    script, which may catch it; uncaught, it fails the run like any other."""


@dataclass(frozen=True)
class ScriptEntry:
    """One script in the folder: its file stem, the text its menu row
    reads, and where it is."""

    name: str
    title: str
    path: Path


@dataclass(frozen=True)
class ScriptOutcome:
    """What one run did.

    The document tuples hold `Document` objects, so the caller names them.
    `changed` is the documents given a `Script` undo entry, on success only.
    `rolled_back` is every document a failed run backed out, and
    `incomplete` the ones it could not take all the way back. `bypassed`
    names a document that changed without going through `daub`. `error` and
    `detail` are `addons.describe`/`detail` of what stopped the run, empty on
    success and on a cancel. `label` is the undo entry's description, which
    `summarise` also leads with; empty means `Script "<title>"`.
    """

    title: str
    changed: tuple = ()
    opened: tuple = ()
    rolled_back: tuple = ()
    incomplete: tuple = ()
    bypassed: tuple = ()
    output: str = ""
    error: str = ""
    detail: str = ""
    cancelled: bool = False
    label: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and not self.cancelled

    @property
    def log_level(self) -> str:
        """The session-log level of this outcome's summary line."""
        from daubed import session_log

        if self.error:
            return session_log.ERROR
        return session_log.WARNING if self.incomplete or self.bypassed else session_log.INFO


def script_root(env: Mapping[str, str] | None = None) -> Path:
    """The scripts folder: `DAUBED_SCRIPT_PATH` if set, otherwise `scripts/`
    under the per-user data directory. Not created here; the window's
    Open Scripts Folder creates it, since that is a user asking for it."""
    environ = os.environ if env is None else env
    override = environ.get(ENV_SCRIPT_PATH, "")
    if override:
        return Path(override)
    return user_data_dir(environ) / "scripts"


def discover_scripts(root) -> list[ScriptEntry]:
    """Every `.py` file directly in `root`, by file name. Names starting with
    `.` or `_` are skipped, as `addons.discover` skips them, and a directory
    is never a script. An absent or unreadable `root` is no scripts."""
    root = Path(root)
    try:
        if not root.is_dir():
            return []
        paths = sorted(root.iterdir(), key=lambda path: path.name)
    except OSError:
        return []
    return [
        ScriptEntry(path.stem, path.stem, path)
        for path in paths
        if path.suffix == ".py"
        and not path.name.startswith((".", "_"))
        and path.is_file()
    ]


def content_check(document) -> int:
    """A checksum over every layer's pixels and shape and the palette.

    Not the compositor's fingerprint: that is built from revisions, which a
    raw `pixels[...] = v` does not bump, and it lives in Qt-side code.
    """
    crc = zlib.crc32(str(len(document.layers)).encode())
    for layer in document.layers:
        pixels = np.ascontiguousarray(layer.pixels)
        crc = zlib.crc32(repr((pixels.shape, pixels.dtype.str)).encode(), crc)
        crc = zlib.crc32(memoryview(pixels).cast("B"), crc)
    if document.palette is not None:
        entries = np.ascontiguousarray(document.palette.entries)
        crc = zlib.crc32(memoryview(entries).cast("B"), crc)
    return crc


def _top(document):
    items = document.history.undo_items()
    return items[-1] if items else None


def _rewind(document, mark) -> bool:
    """Undo back to `mark` and drop what was undone from redo. False when
    that could not be done fully: the mark was evicted, or an undo raised.
    Never raises; a rollback runs inside an error handler."""
    history = document.history
    present = mark is None or any(item is mark for item in history.undo_items())
    try:
        roll_back(document, mark)
    except Exception:
        try:
            history.discard_redo()
        except Exception:
            pass
        return False
    return present


@dataclass
class _Mark:
    document: object
    top: object
    check: int


class ScriptContext:
    """The `daub` a script sees. Everything here is supported; everything
    else is not.

    `documents` is what is open when the run starts, active first or not as
    the caller lists them; `document` is the active one, or None. `opener`
    supplies `open_path(path)` and `open_document(doc)`, each returning the
    adopted `Document` or None; without one, a script cannot open files.
    """

    ScriptError = ScriptError

    def __init__(
        self,
        documents,
        document=None,
        *,
        progress: Progress = NULL_PROGRESS,
        opener=None,
        operations=OPERATIONS,
    ) -> None:
        self._opener = opener
        self._operations = operations
        self._marks: dict[int, _Mark] = {}
        self._opened: list = []
        self._incomplete: list = []
        self._editing = False
        #: The open `edit_pixels` block's restore arguments, or None.
        self._open_block: tuple | None = None
        #: Bumped by every `_begin`, so a block can tell it outlived its run.
        self._run_number = 0
        #: True only while `execute` runs code. A call outside that has no
        #: mark to fold or roll back against, so the public methods refuse it.
        self._running = False
        self._rebind(documents, document, progress)

    def _rebind(self, documents, document, progress: Progress = NULL_PROGRESS) -> None:
        """Point the context at a new set of documents, for the console's
        next statement. The active one goes first if `documents` lacks it."""
        self._documents = list(documents)
        if document is not None and not any(d is document for d in self._documents):
            self._documents.insert(0, document)
        self._document = document
        self._progress = progress

    def _require_running(self) -> None:
        if not self._running:
            raise ScriptError("daub is only usable while a console statement runs")

    # What a script reads.

    @property
    def document(self):
        """The document active when the run started. It does not follow the
        active document after `open_path`. Read-only by contract."""
        return self._document

    @property
    def documents(self) -> tuple:
        """Every document the run can edit: those open at the start, then
        those the script opened. Read-only by contract."""
        return tuple(self._documents)

    commands = commands

    # What a script calls.

    def progress(self, done: int, total: int, note: str = "") -> None:
        """Report how far the script has got. Raises `Cancelled` if the user
        pressed Cancel, which rolls the whole run back."""
        self._require_running()
        self._progress.report(done, total, note)

    def run_operation(self, name: str, document=None, **values) -> bool:
        """Run the registered operation `name` on `document` (the run's
        document if None) with `values`, recorded as by hand. Returns whether
        it changed anything.

        A value out of range clamps, as a macro's does. An unknown operation,
        an unknown option name, a value the option cannot take, or a document
        the operation refuses raises `ScriptError`.
        """
        self._require_running()
        target = self._target(document)
        cls = self._operations.get(name)
        if cls is None:
            raise ScriptError(f"there is no operation called {name!r}")
        label = str(getattr(cls, "title", "") or name).strip().rstrip(".").strip() or name
        declared = [option.name for option in cls().options_schema()]
        unknown = sorted(set(values) - set(declared))
        if unknown:
            offered = ", ".join(declared) if declared else "no options"
            raise ScriptError(
                f"{label} has no option {', '.join(repr(key) for key in unknown)}; "
                f"it takes {offered}"
            )
        try:
            step = MacroStep(operation=name, values=values)
            prepared, _index, reason = prepare(
                Macro(name="script", title=label, steps=(step,)), self._operations
            )
        except MacroError as error:
            raise ScriptError(str(error)) from None
        if prepared is None:
            raise ScriptError(f"{label}: {reason.partition(': ')[2] or reason}")
        operation, resolved = prepared[0]
        availability = operation.can_run(target, resolved)
        if not availability.enabled:
            raise ScriptError(f"{label}: {availability.reason}")
        # Tagged, so the run's folded entry expands back into its steps.
        try:
            changed = apply_tagged(operation, target, dict(resolved), self._progress)
        except OperationRefused as refused:
            # Selecting nothing, or no source to fill from: refuses like any other.
            raise ScriptError(f"{label}: {refused.reason}") from None
        return bool(changed)

    def preset(self, operation: str, name: str) -> dict:
        """The values of `operation`'s preset called `name`, compared
        case-folded, for `run_operation`. Options the preset does not hold
        stay out of the dict, and any option coupled to one it holds follows
        as it does in the dialog: a Metallize preset holding only a material
        comes with that material's stops.

        Read fresh on every call, so a preset just saved is found. An unknown
        operation, a name no preset has, or a preset file that did not load
        (with its reason) raises `ScriptError`.
        """
        if not isinstance(name, str):
            raise ScriptError(f"a preset's name is text, not {name!r}")
        cls = self._operations.get(operation)
        if cls is None:
            raise ScriptError(f"there is no operation called {operation!r}")
        try:
            presets, failures = preset_store.load_all(
                preset_store.preset_root(), operation, self._operations
            )
        except (OSError, preset_store.PresetError) as error:
            raise ScriptError(f"could not read the presets of {operation!r}: {error}") from None
        found = preset_store.find(presets, name)
        if found is None:
            # Unreadable JSON leaves only the file's stem to go on.
            wanted = {name.strip().casefold(), slugify(name)}
            for failure in failures:
                if failure.name.casefold() in wanted:
                    raise ScriptError(f"preset {name!r} did not load: {failure.reason}")
            raise ScriptError(f"{operation!r} has no preset called {name!r}")
        instance = cls()
        values = dict(found.values)
        for key in found.values:
            values = {**instance.follow_edit(values, key), **found.values}
        return values

    @contextmanager
    def edit_pixels(self, layer=None, document=None) -> Iterator[np.ndarray]:
        """Yield `layer`'s live pixel array for in-place writes, and record
        what changed as one undo item when the block ends.

        `layer` is a `Layer` of the document, its index, or None for the
        active layer. A locked or hidden layer is refused, as a tool refuses
        it, and so is a block inside another block.

        Write into the array you were given: replacing, reshaping or
        retyping it raises `ScriptError` at the end of the block. So does
        running an operation or a command inside it. Any raise, inside the
        block or from those checks, puts the pixels back first.
        """
        self._require_running()
        target_document = self._target(document)
        target = self._layer(target_document, layer)
        refusal = layer_refusal(target, target_document, check_active_group=layer is None)
        if refusal:
            raise ScriptError(refusal)
        if self._editing:
            raise ScriptError("edit_pixels blocks cannot nest")
        array = target.pixels
        mark = _top(target_document)
        before = target.clone_content()
        run = self._run_number
        block = (target_document, target, array, mark, before)
        self._editing = True
        self._open_block = block
        try:
            try:
                yield array
                if not self._owns(run, block):
                    raise ScriptError(
                        "an edit_pixels block cannot outlive the statement that opened it"
                    )
                self._record_edit(*block)
            except BaseException:
                # A block resumed or finalised after its run ended was already
                # put back by that run; its mark is long gone from the stack.
                if self._owns(run, block):
                    self._restore_edit(*block)
                raise
        finally:
            if self._owns(run, block):
                self._editing = False
                self._open_block = None

    def open_path(self, path):
        """Open a file as a new document and return it, or None if it did not
        open. A file already open follows File > Open's reopen preference: a
        second copy, or the open one. Opening some formats asks the user
        questions of its own."""
        self._require_running()
        opener = self._require_opener()
        document = opener.open_path(Path(path))
        if document is not None:
            self._adopt(document)
        return document

    def open_document(self, document):
        """Open a `Document` the script built, untitled, and return it.
        Raises `ScriptError` if it is malformed or already open."""
        self._require_running()
        opener = self._require_opener()
        try:
            adopted = opener.open_document(document)
        except ValueError as error:
            raise ScriptError(str(error)) from None
        if adopted is not None:
            self._adopt(adopted)
        return adopted

    # The runner's side.

    def _owns(self, run: int, block: tuple) -> bool:
        return self._running and self._run_number == run and self._open_block is block

    def _close_open_block(self) -> bool:
        """Put back a block a suspended generator left open when the code
        returned. True if there was one."""
        block = self._open_block
        self._open_block = None
        self._editing = False
        if block is None:
            return False
        self._restore_edit(*block)
        return True

    def _begin(self) -> None:
        self._run_number += 1
        self._editing = False
        self._open_block = None
        self._marks = {}
        self._opened = []
        self._incomplete = []
        for document in self._documents:
            self._mark(document)

    def _mark(self, document) -> None:
        self._marks[id(document)] = _Mark(document, _top(document), content_check(document))

    def _adopt(self, document) -> None:
        """Mark a document right after it was adopted, so a load-time item
        (a lump's Load Palette) stays outside the run's fold. A
        reopen of one already marked keeps its run-start mark."""
        if id(document) in self._marks:
            return
        self._mark(document)
        self._documents.append(document)
        self._opened.append(document)

    def _require_opener(self):
        if self._opener is None:
            raise ScriptError("this run cannot open documents")
        return self._opener

    def _target(self, document):
        target = self._document if document is None else document
        if target is None:
            raise ScriptError("no document is open")
        if id(target) not in self._marks:
            raise ScriptError(
                "that document is not open; hand one you built to daub.open_document first"
            )
        return target

    @staticmethod
    def _layer(document, layer) -> Layer:
        if layer is None:
            return document.active_layer
        if isinstance(layer, Layer):
            if not any(entry is layer for entry in document.layers):
                raise ScriptError(f"{layer.name} is not a layer of that document")
            return layer
        if isinstance(layer, int) and not isinstance(layer, bool):
            try:
                document.check_index(layer)
            except (IndexError, ValueError) as error:
                raise ScriptError(str(error)) from None
            return document.layers[layer]
        raise ScriptError(f"a layer is a Layer or an index, not {type(layer).__name__}")

    def _record_edit(self, document, target, array, mark, before) -> None:
        if _top(document) is not mark:
            raise ScriptError(
                "something was recorded inside edit_pixels; run operations and "
                "commands before or after the block, not inside it"
            )
        index = document.layer_index_by_uid(target.uid)
        if index is None or document.layers[index] is not target:
            raise ScriptError(f"{target.name} left the document during edit_pixels")
        if target.pixels is not array:
            raise ScriptError(
                "the layer's pixels were replaced inside edit_pixels; write into "
                "the array the block gave you"
            )
        if array.shape != before.pixels.shape or array.dtype != before.pixels.dtype:
            raise ScriptError("the pixel array was reshaped or retyped inside edit_pixels")
        changed = array != before.pixels
        if changed.ndim == 3:
            changed = changed.any(axis=2)
        if not changed.any():
            return
        target.touch()
        bounds = bounding_rect_of_mask(changed)
        window = changed[bounds.slices()]
        packed = None if window.all() else pack_mask(window)
        stored = before.pixels[bounds.slices()][window]
        diff_bytes = stored.nbytes + (0 if packed is None else packed.nbytes)
        if commands._prefers_diff_tier(array.nbytes, diff_bytes):
            commands.record_pixel_diff(
                document, bounds, packed, stored, index, description=EDIT_DESCRIPTION
            )
        else:
            commands.record_snapshot(document, before, index, description=EDIT_DESCRIPTION)

    def _restore_edit(self, document, target, array, mark, before) -> None:
        """Back out of a block: undo what was recorded inside it, whose
        items started from the unrecorded write, then put the pixels back.
        That write was never recorded, so the run's rollback cannot reach it."""
        if _top(document) is not mark and not _rewind(document, mark):
            self._incomplete.append(document)
        index = document.layer_index_by_uid(before.uid)
        layer = document.layers[index] if index is not None else target
        if (
            layer.pixels is array
            and array.shape == before.pixels.shape
            and array.dtype == before.pixels.dtype
            and np.array_equal(array, before.pixels)
        ):
            return
        layer.pixels = before.pixels.copy()
        layer.touch()


def _roll_back_run(ctx: ScriptContext) -> tuple[list, list]:
    """Rewind every document whose history moved. `(rolled_back,
    incomplete)`; a document counts as incomplete when its mark was gone, an
    undo raised, or its content still differs from the run's start."""
    rolled, incomplete = [], []
    for record in ctx._marks.values():
        document = record.document
        if _top(document) is record.top:
            continue
        rolled.append(document)
        complete = _rewind(document, record.top)
        if not complete or content_check(document) != record.check:
            incomplete.append(document)
    return rolled, incomplete


def _unique(documents) -> tuple:
    seen, result = set(), []
    for document in documents:
        if id(document) not in seen:
            seen.add(id(document))
            result.append(document)
    return tuple(result)


def run_script(entry: ScriptEntry, source: bytes, ctx: ScriptContext) -> ScriptOutcome:
    """Run `source`, the bytes of `entry` the user agreed to, with `ctx` as
    `daub`, and fold or roll back what it did.

    Standard output and standard error are captured into the outcome.
    `KeyboardInterrupt` rolls back and then propagates: it is someone asking
    the process to stop, not a script failing.
    """
    namespace = {
        "__name__": SCRIPT_MODULE_NAME,
        "__file__": str(entry.path),
        "__builtins__": builtins,
        "daub": ctx,
    }
    return execute(
        source,
        namespace,
        ctx,
        filename=str(entry.path),
        title=entry.title,
        entry_label=f'Script "{entry.title}"',
    )


def execute(
    source,
    namespace: dict,
    ctx: ScriptContext,
    *,
    filename: str,
    title: str,
    entry_label: str,
    mode: str = "exec",
) -> ScriptOutcome:
    """Compile `source` in `mode` and run it in `namespace` with `ctx` as
    `daub`, then fold each changed document's items into one `entry_label`
    entry, or roll back everything it did. The script runner and the console
    both run code through here.

    Compiling happens inside the capture, so a `SyntaxError` is a failure
    like any other and a compile-time warning lands in the output.
    """
    ctx._begin()
    captured = io.StringIO()
    failure: BaseException | None = None
    cancelled = False
    try:
        with redirect_stdout(captured), redirect_stderr(captured):
            code = compile(source, filename, mode)
            ctx._running = True
            try:
                exec(code, namespace)
            finally:
                ctx._running = False
                left_open = ctx._close_open_block()
            if left_open:
                raise ScriptError(
                    "an edit_pixels block was still open when the code finished "
                    "(a generator paused inside it); its writes were put back"
                )
    except Cancelled:
        cancelled = True
    except KeyboardInterrupt:
        _roll_back_run(ctx)
        raise
    except (Exception, SystemExit) as error:
        failure = error

    if failure is not None or cancelled:
        rolled, incomplete = _roll_back_run(ctx)
        incomplete = _unique([*ctx._incomplete, *incomplete])
        stuck = {id(document) for document in incomplete}
        return ScriptOutcome(
            title=title,
            label=entry_label,
            opened=tuple(ctx._opened),
            rolled_back=tuple(rolled),
            incomplete=incomplete,
            # Not one the rollback could not finish: undoing everything left
            # can land back on its run-start top with the content still off.
            bypassed=tuple(
                record.document
                for record in ctx._marks.values()
                if id(record.document) not in stuck
                and _top(record.document) is record.top
                and content_check(record.document) != record.check
            ),
            output=captured.getvalue(),
            error="" if failure is None else describe(failure),
            detail="" if failure is None else detail(failure),
            cancelled=cancelled,
        )

    changed, bypassed = [], []
    for record in ctx._marks.values():
        document = record.document
        if _top(document) is not record.top:
            document.history.group_since(record.top, entry_label)
            changed.append(document)
        elif content_check(document) != record.check:
            bypassed.append(document)
    return ScriptOutcome(
        title=title,
        label=entry_label,
        changed=tuple(changed),
        opened=tuple(ctx._opened),
        incomplete=_unique(ctx._incomplete),
        bypassed=tuple(bypassed),
        output=captured.getvalue(),
    )


def summarise(
    outcome: ScriptOutcome, name_of: Callable[[object], str], noun: str = "script"
) -> tuple[str, list[str]]:
    """`(short, lines)` for a run: `short` fits a status bar, `lines` adds a
    line per thing a reader may need to act on. `name_of` names a document,
    and `noun` is what the run is called ("script", or the console's
    "statement").

    "Nothing changed" is said only when it is true: an image that could not
    be fully rolled back, or one changed outside undo, contradicts it."""
    title = outcome.label or f'Script "{outcome.title}"'
    lines: list[str] = []
    unchanged = not (outcome.incomplete or outcome.bypassed)
    if outcome.cancelled:
        short = f"{title} was cancelled" + (", nothing changed" if unchanged else "")
    elif outcome.error:
        short = (
            f"{title} failed" + (", nothing changed" if unchanged else "") + f": {outcome.error}"
        )
    elif outcome.changed:
        count = len(outcome.changed)
        short = f"{title} changed {'1 image' if count == 1 else f'{count} images'}"
    else:
        short = f"{title} ran, but changed nothing" if unchanged else f"{title} ran"
    if outcome.rolled_back and not outcome.ok:
        lines.append("Rolled back: " + ", ".join(name_of(d) for d in outcome.rolled_back))
    kept_open = [d for d in outcome.opened if not outcome.ok]
    if kept_open:
        lines.append(f"Opened by the {noun} and left open: " + ", ".join(map(name_of, kept_open)))
    if outcome.incomplete:
        names = ", ".join(map(name_of, outcome.incomplete))
        lines.append(f"Could not be fully rolled back: {names}")
        short += f"; {names} could not be fully rolled back"
    if outcome.bypassed:
        names = ", ".join(map(name_of, outcome.bypassed))
        lines.append(
            f"Changed without going through daub, and that change cannot be undone: {names}"
        )
        short += f"; {names} changed outside undo"
    return short, lines


__all__ = [
    "EDIT_DESCRIPTION",
    "ENV_SCRIPT_PATH",
    "SCRIPT_MODULE_NAME",
    "ScriptContext",
    "ScriptEntry",
    "ScriptError",
    "ScriptOutcome",
    "content_check",
    "discover_scripts",
    "execute",
    "run_script",
    "script_root",
    "summarise",
]
