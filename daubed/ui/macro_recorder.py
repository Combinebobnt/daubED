"""The window's macro recorder: a list of steps it is told about, nothing more.

A plain object rather than a QObject, since it has no signals to send and no
reason to need an application: `MainWindow` owns one and its operation path
calls `note` after every operation that ran, whether or not that operation
changed the document.

**Not gating on `apply`'s return is deliberate.** A step that changes nothing
on the recording document (a Brightness/Contrast at the identity, an Invert on
an empty layer) is still the user's stated intent for the next document, and a
recorder that kept only changes would save a macro that is not the sequence
the user performed. What is not recorded is anything that never ran: a
rejected dialog, a refused availability check, a cancel, an exception.

**What `note` is handed is the operation's stored values after `set_option`**,
so a step carries what was applied, clamped, rather than what the dialog
returned. Those are also the values at OK, never a preview's: a preview is
built from the dialog's own copy and does not touch the operation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from daubed.ops.macro import MacroCommandStep, MacroRecipeStep, MacroStep


class MacroRecorder:
    """Collects operation, command and recipe steps between `start()` and `stop()`."""

    def __init__(self) -> None:
        self._steps: list[MacroStep | MacroCommandStep | MacroRecipeStep] = []
        self._recording = False

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def steps(self) -> tuple[MacroStep | MacroCommandStep | MacroRecipeStep, ...]:
        """What has been recorded so far, without stopping."""
        return tuple(self._steps)

    def start(self) -> None:
        """Begin a fresh recording, dropping anything an earlier one left."""
        self._steps = []
        self._recording = True

    def stop(self) -> tuple[MacroStep | MacroCommandStep | MacroRecipeStep, ...]:
        """End the recording and hand back its steps, possibly none."""
        steps = tuple(self._steps)
        self._steps = []
        self._recording = False
        return steps

    def note(self, name: str, values: Mapping[str, Any]) -> None:
        """Record one operation that ran. Ignored when not recording, so the
        caller needs no guard of its own."""
        if not self._recording:
            return
        # Here rather than at the top: `daubed.ops` loads every operation, and
        # the window module is imported on paths that never run one.
        from daubed.ops.macro import MacroStep

        self._steps.append(MacroStep(operation=name, values=dict(values)))

    def note_command(self, command_id: str, values: dict | None = None) -> None:
        """Record an explicit navigation or selection command, including a
        no-op. `values` is a region command's full resolved values, every
        option and not only the edited ones, so a greyed field still replays
        what the user saw."""
        if not self._recording:
            return
        from daubed.ops.macro import MacroCommandStep

        self._steps.append(MacroCommandStep(command_id, dict(values or {})))

    def note_recipe(self, recipe, source: str | None) -> None:
        """Record a recolour recipe that ran, as a copy, `source` naming the
        saved recipe it came from (None for one never saved)."""
        if not self._recording:
            return
        from daubed.ops.macro import MacroRecipeStep

        self._steps.append(MacroRecipeStep(recipe, source))


__all__ = ["MacroRecorder"]
