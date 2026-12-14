"""The object a window hook is handed: everything an addon may do to the window.

**A facade, not the window.** An addon holding `MainWindow` itself would reach
its private methods sooner or later, and then every refactor of the window is a
break in someone's addon that nothing in this repo can see. `AddonHost` is the
whole contract: what is here is supported, what is not is not.

**The document it returns is read-only except through `put_layer`.** Every
edit goes through the history commands, and an addon writing pixels straight
into `active_document()` makes an edit the user cannot undo, which is the one
thing this program refuses to do. `put_layer` is the one write: it adds or
replaces a named layer through the commands, as a single undo step. An addon
that wants a new image builds its own `Document` and hands it to
`open_document`.

**The change feed is deduplicated, not exact.** It fires from the one point
every stroke, panel edit, layer change, undo, open, switch and close reaches,
and that point is also reached by things that change nothing (picking a tool,
saving). So an event goes out only when the active document's fingerprint or
identity moved. Saving a background document, Save All, Save Batch As and
Close Group switch documents briefly to do their work; the window holds the
feed across those, so subscribers see where things ended, not each step. A save can
still bump the document's revision without touching a pixel (recording the
bit depth a format wrote at), so one `content` event with no visible change
is possible, and a subscriber must tolerate it.

**An addon never breaks an edit.** A subscriber, a hook or a menu callback
that raises is caught, written to the session log and listed in Help >
Diagnostics; a raising subscriber is also dropped for the rest of the session,
since one that fails once on every edit would otherwise fail on all of them.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Callable, NamedTuple

from daubed.core.history.commands import LayerWriteRefused

#: The three kinds of change event, as `AddonEvent.kind` carries them.
CONTENT = "content"
SWITCHED = "switched"
CLOSED = "closed"


class AddonEvent(NamedTuple):
    """One change, delivered to a subscriber.

    `kind` is `content` (the active document changed), `switched` (a different
    document became active, including the first one opened) or `closed` (the
    document with `uid` is gone). `uid` is that document's `OpenDocument.uid`.
    """

    kind: str
    uid: int


def describe_failure(owner: str, where: str, exc: BaseException) -> str:
    """One line naming the addon, the call that failed and the exception."""
    return f"{owner} ({where}): {type(exc).__name__}: {exc}"


class ChangeFeed:
    """Subscribers, the last state they were told about, and the dedupe.

    `observe` takes the open uids and the active `(uid, fingerprint)` rather
    than a window, so the window decides what a fingerprint is and this stays
    trivially testable.
    """

    def __init__(self, on_failure: Callable[[str, BaseException], None]) -> None:
        self._on_failure = on_failure
        self._subscribers: list[tuple[str, Callable[[AddonEvent], None]]] = []
        self._uids: frozenset[int] = frozenset()
        self._state: tuple | None = None
        # A subscriber that opens a document re-enters `observe`; its events
        # queue behind the one being delivered so every subscriber sees order.
        self._pending: deque[AddonEvent] = deque()
        self._delivering = False

    def subscribe(self, owner: str, fn: Callable[[AddonEvent], None]) -> Callable[[], None]:
        entry = (owner, fn)
        self._subscribers.append(entry)

        def unsubscribe() -> None:
            if entry in self._subscribers:
                self._subscribers.remove(entry)

        return unsubscribe

    @property
    def delivering(self) -> bool:
        """Whether a subscriber is being called right now."""
        return self._delivering

    def observe(self, uids, state: tuple | None) -> None:
        """Compare against the last call and deliver whatever moved.

        Tracked whether or not anyone subscribes, so a subscriber added later
        is not told about a change that happened before it arrived.
        """
        uids = frozenset(uids)
        events = [AddonEvent(CLOSED, uid) for uid in sorted(self._uids - uids)]
        self._uids = uids
        if state != self._state:
            if state is not None:
                switched = self._state is None or self._state[0] != state[0]
                events.append(AddonEvent(SWITCHED if switched else CONTENT, state[0]))
            self._state = state
        self._pending.extend(events)
        if self._delivering:
            return
        self._delivering = True
        try:
            while self._pending:
                self._deliver(self._pending.popleft())
        finally:
            self._delivering = False

    def _deliver(self, event: AddonEvent) -> None:
        for entry in list(self._subscribers):
            if entry not in self._subscribers:
                continue
            owner, fn = entry
            try:
                fn(event)
            except Exception as exc:
                self._on_failure(describe_failure(owner, "change subscriber", exc), exc)
                # It may have unsubscribed itself before raising.
                if entry in self._subscribers:
                    self._subscribers.remove(entry)


class AddonHost:
    """What one window hook gets. One per hook, so a failure names its addon."""

    def __init__(self, window, name: str) -> None:
        self._window = window
        self._name = name

    @property
    def name(self) -> str:
        """The hook this host was handed to."""
        return self._name

    @property
    def parent_widget(self):
        """The main window, for parenting a modeless dialog and nothing else."""
        return self._window

    def active_document(self):
        """The document on screen, or None. Read it; change it only through
        `put_layer`."""
        return self._window.document

    def put_layer(
        self,
        name: str,
        pixels,
        *,
        uid: int | None = None,
        below: str | None = None,
        above: str | None = None,
        description: str | None = None,
    ) -> str:
        """Add a layer named `name`, or replace the pixels of the one so named,
        as one undo step. Returns `"added"`, `"replaced"` or `"unchanged"`.

        `pixels` is `uint8` at the document's size: `(h, w)` palette indices
        for an indexed document, `(h, w, 4)` straight RGBA otherwise. Copied.
        `uid` picks an open document (default: the active one). `below` or
        `above` names the layer to add next to (default: above the active
        layer); a replace keeps the layer where it is, with its visibility,
        opacity and blend mode. The selected layer never changes. A floating
        selection on the target is landed first, so even an `"unchanged"`
        call can have committed one. `description` is the Edit menu's undo
        text.

        Raises `ValueError`/`TypeError` for a malformed call,
        `LayerWriteRefused` (with `.reason` one of `closed`, `busy`, `locked`,
        `ambiguous`, `no-anchor`) when the program's state rules it out, and
        `RuntimeError` when called from inside a change subscriber.
        """
        return self._window.addon_put_layer(
            uid, name, pixels, below=below, above=above, description=description
        )

    def active_uid(self) -> int | None:
        """The active document's stable id, the one events carry."""
        return self._window.addon_active_uid()

    def subscribe(self, fn: Callable[[AddonEvent], None]) -> Callable[[], None]:
        """Call `fn(event)` on every change; returns a function that stops it."""
        return self._window.addon_feed.subscribe(self._name, fn)

    def open_path(self, path) -> bool:
        """Open a file as a new document, quietly. Returns whether it opened.
        Quietly means no prompt either: an SVG opens at its declared size."""
        return self._window.load_path(
            Path(path), report_errors=False, ask_options=False
        )

    def open_document(self, document) -> int:
        """Open a document the addon built, untitled, and make it active.

        Validated first, so a malformed one raises here, in the addon's own
        call, rather than somewhere inside the window later. One already open
        is refused: two entries sharing a `Document` share its history too.
        Returns its uid.
        """
        if any(entry.document is document for entry in self._window._docset):
            raise ValueError("that document is already open")
        document.validate()
        self._window._adopt_document(document, None, append=True)
        return self._window.addon_active_uid()

    def add_menu_action(
        self, name: str, title: str, status_tip: str, callback: Callable[[], None]
    ):
        """Add a row to the Addons menu, rebindable from the keybind editor.

        `name` is the row's stable id, so a binding survives a retitle; two
        rows may not share one. Returns the `QAction`.
        """
        return self._window.add_addon_menu_action(
            self._name, name, title, status_tip, callback
        )

    def add_help_button(self, dialog, button_box, entries, *, summary: str = ""):
        """Give an addon's own dialog the **?** button the builtin dialogs
        have, listing `entries` in a popup titled with the dialog's title.

        `entries` is an iterable of `(label, text)` pairs in display order,
        shown escaped, as plain text. `summary`, when given, heads the popup.
        Validated here, so a malformed entry raises `ValueError` in the
        addon's own call. Returns the button, already added to `button_box`
        (a `QDialogButtonBox`).
        """
        if not (hasattr(dialog, "finished") and hasattr(dialog, "windowTitle")):
            raise ValueError("dialog must be a QDialog")
        if isinstance(entries, (str, bytes, dict)):
            raise ValueError("entries must be a list of (label, text) pairs")
        try:
            pairs = list(entries)
        except TypeError as exc:
            raise ValueError("entries must be an iterable of (label, text) pairs") from exc
        if not pairs:
            raise ValueError("entries must hold at least one (label, text) pair")
        for pair in pairs:
            if (
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or not all(isinstance(part, str) and part.strip() for part in pair)
            ):
                raise ValueError(
                    "each help entry must be a (label, text) pair of non-empty "
                    f"strings, not {pair!r}"
                )
        if not isinstance(summary, str):
            raise ValueError("summary must be a string")
        from daubed.ui.dialog_help import install_help_button

        return install_help_button(
            dialog, button_box, [tuple(pair) for pair in pairs],
            title=dialog.windowTitle(), summary=summary,
        )


class ScriptOpener:
    """The opener a script run is handed: `AddonHost`'s two ways in, each
    returning the adopted `Document` rather than a flag or a uid.

    Through a host rather than the window, so a script opens files exactly
    the way a window hook does and a failure names it (`script:<name>`).
    """

    def __init__(self, window, name: str) -> None:
        self._window = window
        self._host = AddonHost(window, f"script:{name}")

    def open_path(self, path):
        """The new document, the open one a reopen switched to, or None."""
        before = {id(entry.document) for entry in self._window._docset}
        if not self._host.open_path(path):
            return None
        for entry in self._window._docset:
            if id(entry.document) not in before:
                return entry.document
        active = self._window._docset.active
        return None if active is None else active.document

    def open_document(self, document):
        self._host.open_document(document)
        return document


__all__ = [
    "AddonEvent",
    "AddonHost",
    "ScriptOpener",
    "CLOSED",
    "CONTENT",
    "ChangeFeed",
    "LayerWriteRefused",
    "SWITCHED",
    "describe_failure",
]
