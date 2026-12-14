"""An interactive console session on the scripting API.

One `ConsoleSession` is one console window's lifetime: one namespace and one
`ScriptContext` (`daub`). Each submitted input, a line or a complete block,
runs through `scripting.execute` as a run of its own, so it gets its own
`Console "<first line>"` undo entry per changed image, and a failing or
cancelled statement rolls back only what it did. Variables a failing
statement set before raising stay, as in any REPL.

**The context is rebound, never replaced.** Before every statement it is
pointed at the documents open at that moment, with `daub.document` the active
one. A user who wrote `d = daub` therefore keeps a working handle; a fresh
context per statement would leave `d` on an old mark table, so its edits would
be refused or go unfolded.

**An expression's value echoes into the captured output**, through a
displayhook swapped in for the statement only. It also stores the value as
`_` in the session's namespace rather than in `builtins`, where the stock hook
puts it: a document left there would outlive the session that is meant to let
it go.

**Between statements `daub` lets go of the documents.** Its document list,
its marks and the progress dialog's reporter are cleared once a statement
ends, so an image closed while the console sits idle is not held in memory by
the context; `daub.document` reads None until the next statement starts. A
variable the user set still holds whatever it holds, until the window closes.

**Standard input is empty while a statement runs.** `input()` or a bare
`help()` would otherwise read the terminal daubED was started from, and block
the window until something arrived there.

**A traceback starts at the user's own code.** The frames above the first
`<console>` one are daubED's runner, which nobody at a prompt asked about.

Qt-free, so the session is tested with no display.
"""

from __future__ import annotations

import builtins
import codeop
import dataclasses
import io
import sys
from contextlib import contextmanager

from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.ops import OPERATIONS
from daubed.scripting import ScriptContext, ScriptOutcome, execute

#: The `__name__` console code runs under.
CONSOLE_MODULE_NAME = "__daubed_console__"

#: The filename tracebacks name for console input.
CONSOLE_FILENAME = "<console>"

#: How much of a statement's first line its undo entry quotes.
CONSOLE_LABEL_CHARS = 40

INCOMPLETE = "incomplete"
SINGLE = "single"
EXEC = "exec"


def classify(source: str) -> str:
    """The REPL's compile decision for `source`.

    `"incomplete"` means it needs more lines (an open bracket, a block
    header, a block with no blank line after it yet). `"single"` compiles as
    one interactive statement, so an expression's value echoes. `"exec"` is
    anything else: a pasted run of several statements, which runs with no
    echo, and text that does not compile at all, which runs too so the
    `SyntaxError` is reported like any other failure.
    """
    try:
        code = codeop.compile_command(source, CONSOLE_FILENAME, "single")
    except (SyntaxError, ValueError, OverflowError):
        return EXEC
    return INCOMPLETE if code is None else SINGLE


def has_code(source: str) -> bool:
    """Whether `source` holds anything but blank lines and comments. Python's
    own prompt does nothing for those, and compiling them as one interactive
    statement is a `SyntaxError`."""
    return any(line.strip() and not line.strip().startswith("#") for line in source.splitlines())


def first_line(source: str) -> str:
    """The first non-blank line, stripped and elided to
    `CONSOLE_LABEL_CHARS` with an ellipsis."""
    line = next((line.strip() for line in source.splitlines() if line.strip()), "")
    if len(line) > CONSOLE_LABEL_CHARS:
        line = line[: CONSOLE_LABEL_CHARS - 1].rstrip() + "…"
    return line


def trim_traceback(detail: str) -> str:
    """Drop each traceback's frames above its first `<console>` frame."""
    kept: list[str] = []
    skipping = False
    for line in detail.splitlines():
        if line.startswith("Traceback (most recent call last):"):
            skipping = True
        elif skipping:
            if line.startswith(f'  File "{CONSOLE_FILENAME}"') or not line.startswith(" "):
                skipping = False
            else:
                continue
        kept.append(line)
    return "\n".join(kept)


@contextmanager
def _empty_stdin():
    previous = sys.stdin
    sys.stdin = io.StringIO()
    try:
        yield
    finally:
        sys.stdin = previous


class ConsoleSession:
    """One console's namespace and `daub`, run one statement at a time."""

    def __init__(self, opener=None, operations=OPERATIONS) -> None:
        self.context = ScriptContext([], None, opener=opener, operations=operations)
        self.namespace: dict = {
            "__name__": CONSOLE_MODULE_NAME,
            "__builtins__": builtins,
            "daub": self.context,
        }

    def run(
        self, source: str, documents, document=None, progress: Progress = NULL_PROGRESS
    ) -> ScriptOutcome:
        """Run one submitted input against `documents`, with `document` as
        `daub.document`. Expect `classify(source)` not to be incomplete.
        Input with no code in it runs nothing and changes nothing."""
        line = first_line(source)
        label = f'Console "{line}"'
        if not has_code(source):
            return ScriptOutcome(title=line, label=label)
        context = self.context
        context._rebind(documents, document, progress)
        mode = SINGLE if classify(source) == SINGLE else EXEC
        try:
            with self._echo(), _empty_stdin():
                outcome = execute(
                    source,
                    self.namespace,
                    context,
                    filename=CONSOLE_FILENAME,
                    mode=mode,
                    title=line,
                    entry_label=label,
                )
        finally:
            context._rebind([], None, NULL_PROGRESS)
            context._marks = {}
            context._opened = []
            context._incomplete = []
        if not outcome.detail:
            return outcome
        return dataclasses.replace(outcome, detail=trim_traceback(outcome.detail))

    @contextmanager
    def _echo(self):
        namespace = self.namespace

        def displayhook(value) -> None:
            if value is None:
                return
            namespace["_"] = None
            sys.stdout.write(repr(value) + "\n")
            namespace["_"] = value

        previous = sys.displayhook
        sys.displayhook = displayhook
        try:
            yield
        finally:
            sys.displayhook = previous


__all__ = [
    "CONSOLE_FILENAME",
    "CONSOLE_LABEL_CHARS",
    "CONSOLE_MODULE_NAME",
    "EXEC",
    "INCOMPLETE",
    "SINGLE",
    "ConsoleSession",
    "classify",
    "first_line",
    "has_code",
    "trim_traceback",
]
