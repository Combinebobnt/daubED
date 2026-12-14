"""Operations: stateless document transforms, driven by a schema.

**Stateless, unlike a `Tool`.** A `Tool` is event-driven and holds
in-progress state across `on_press`/`on_move`/`on_release`; an `Operation` is
a pure function of a document and a set of values, with no pointer events and
nothing to hold once `apply` returns. A common base class covering both would
drag `on_press`, `is_live` and `adopt_selection` into an operation's
namespace for no reason, which is exactly the failure `tools/base.py`'s own
docstring warns against for a `Tool` that does not need them.

**`apply` takes `values` explicitly rather than reading `self._options`**, so
an operation is testable headless with a literal dict. The window's own flow
(a dialog result written through `set_option`, then
`apply(document, operation.options)`) is only one of the ways to drive it.

**A locked or hidden layer refuses an operation that would write it**, the
same as it refuses a tool. `can_run` asks, from `written_layers`. An
operation writing somewhere other than the active layer (every frame, say, or
only the palette on an indexed image) says so through `writes` or by
overriding `written_layers`; one that declares nothing guards the active
layer, which is the safe default for an addon.

Qt-free, like the rest of `core/`, and enforced by the headless-import guard
rather than left to this sentence.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, NamedTuple

from daubed.core.availability import Availability
from daubed.core.layer import Layer, layer_refusal
from daubed.core.options import OptionHolder

#: The two homes `main_window.py`'s menus already offer, and the values
#: `Operation.menu` is expected to carry. A field rather than two separate
#: registries: the split is a presentation distinction, not two different
#: kinds of thing, and a third menu can be added by adding a third value here.
MENU_ADJUSTMENTS = "adjustments"
MENU_EFFECTS = "effects"

#: The submenu labels the builtins file themselves under, as shown. Constants
#: rather than literals so a typo in a builtin cannot split a submenu in two,
#: and exported from `daubed.ops` so an addon can join one by the same name.
#: Not a closed set: `Operation.category` is a free display string.
CATEGORY_ALPHA = "Alpha"
CATEGORY_COLOUR = "Colour"
CATEGORY_TONE = "Tone"
CATEGORY_BLUR_SHARPEN = "Blur and Sharpen"
CATEGORY_DISTORT = "Distort"
CATEGORY_EDGES = "Edges"
CATEGORY_NOISE = "Noise"
CATEGORY_RENDER = "Render"
CATEGORY_STYLIZE = "Stylize"
CATEGORY_TEXTURE = "Texture"
CATEGORY_ANIMATION = "Animation"

#: The values `Operation.writes` takes. `WRITES_ACTIVE` writes the active
#: layer's pixels. `WRITES_PALETTE_ON_INDEXED` writes only the palette on an
#: indexed image, which is a palette edit a layer lock does not stop, and the
#: active layer on truecolour.
WRITES_ACTIVE = "active"
WRITES_PALETTE_ON_INDEXED = "palette_on_indexed"

#: The values key a dialog adds, for its preview only, while the box an
#: operation's `preview_reveal` declares is checked. Never committed: OK
#: reads the dialog's `values()`, which never carries it.
PREVIEW_REVEAL = "_preview_reveal"

#: The help popup's entry for a dialog's preset row.
PRESET_HELP = (
    "Saved, named sets of this dialog's values. Choosing one sets the values it "
    "holds; the list shows Custom once you change any. The Presets button saves "
    "the current values under a name, deletes the preset shown, and opens the "
    "preset folder."
)


class OperationRefused(Exception):
    """`apply` declines to run at these values; `reason` is a whole sentence
    worded for the user. Caught by the window (status bar, no macro step), the
    macro replay (rolls the run back, names the step) and scripting
    (`ScriptError`). Not a `ValueError`, which `apply_over_layers` and the
    replay's generic arm already read as a failure."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class HelpEntry(NamedTuple):
    """One row of a parameter dialog's help popup, in the dialog's own terms."""

    #: The control's label, as the dialog shows it.
    label: str
    #: What the control does. Empty only for an addon option with no tip.
    text: str
    #: The tab the control sits on, or "" for one above the tabs.
    section: str = ""
    #: The schema option behind the control, for its range and default.
    option: object = None
    #: Why the control is greyed right now; the dialog fills it in.
    reason: str = ""


def choice_value(values, name: str, choices, default: str) -> str:
    """`values[name]` when it is one of `choices`' keys, else `default`."""
    value = values.get(name, default)
    return value if value in dict(choices) else default


def dialog_order(schema, sections) -> list[tuple[Any, str]]:
    """`(option, section title)` in the order the generated dialog builds its
    rows: unsectioned options in schema order with "", then each section's
    options in declared order. Shared by the dialog and `help_entries`, so the
    popup lists controls in the order they appear."""
    by_name = {option.name: option for option in schema}
    sectioned = {name for _title, names in sections for name in names}
    rows = [(option, "") for name, option in by_name.items() if name not in sectioned]
    for title, names in sections:
        rows.extend((by_name[name], title) for name in names)
    return rows


class Operation(OptionHolder, ABC):
    """One document transform: a schema, an availability check, and `apply`.

    `options_schema`, `option`, `option_state` and `set_option` come from
    `OptionHolder`, exactly as `Tool` inherits them.
    """

    #: Stable identifier, used for the registry and for a future settings key.
    name = ""

    #: Human label, shown on the menu item and as the parameter dialog's
    #: window title.
    title = ""

    #: Which menu this operation appears under. See `MENU_ADJUSTMENTS` and
    #: `MENU_EFFECTS` above. `OperationRegistry` refuses any other value from
    #: an operation registered after the builtin seal; a builtin's is held by
    #: the tests instead.
    menu = ""

    #: The submenu this operation sits in within `menu`, as the label shown,
    #: or "" for a row directly in the menu. A free string, not a key: labels
    #: that match after stripping and ignoring case share one submenu, and a
    #: new label makes a new one. See the `CATEGORY_*` constants above.
    #: **No `&` mnemonic**, unlike every other submenu in the window: operation
    #: titles carry none either, and with addons free to add labels there is
    #: no table to keep a mnemonic unique against.
    category: ClassVar[str] = ""

    #: The icon on this operation's menu row, as a string so `ops/` stays
    #: Qt-free: a name from `daubed.core.icon_names.ICON_NAMES`,
    #: `"addon:"` followed by the absolute path of a small PNG the addon ships,
    #: or "" for a text-only row. `OperationRegistry` refuses anything else
    #: from an operation registered after the builtin seal, the same tier
    #: split as `menu`; a builtin's icon is pinned by `tests/test_ops.py`.
    icon: ClassVar[str] = ""

    #: The key of a hand-built dialog in `ui/custom_dialogs.py`, or "" for the
    #: generated one. A key rather than a class or an import path: `ops/` is
    #: Qt-free and a test enforces it, so this side may name a dialog but
    #: never reach one. A test pins the set of keys used here equal to the set
    #: the registry offers, so a typo is a failure rather than a `KeyError` in
    #: front of a user.
    dialog = ""

    #: Menu runs and Repeat Last Effect work on a new flattened truecolour
    #: image instead of writing the source. Macros and scripts still call
    #: `apply` in place, with its ordinary availability and write rules.
    opens_new_image: ClassVar[bool] = False

    #: Whether `apply` takes a `progress` argument and reports through it.
    #: False: `apply(document, values)`. True: `apply(document, values,
    #: progress)`, with `progress` a required parameter rather than an
    #: optional one, since an optional one lets a slow operation silently
    #: never report and the user sees a dialog stuck at 0% with a Cancel
    #: that does nothing. A contract test holds the two together in both
    #: directions. See `core/progress.py` for who catches `Cancelled`.
    long_running: ClassVar[bool] = False

    #: Whether `preview_window` can produce exact stepped output without
    #: computing intervening pixels (`core/preview.py`'s `WindowPreview.pointwise`).
    #: False by default. True promises this for every path `preview_window` can take.
    pointwise_window: ClassVar[bool] = False

    def is_pointwise_window(self, values, document) -> bool:
        """Whether this render can compute only the requested output samples."""
        return self.pointwise_window

    #: One sentence saying what this operation does, shown on the menu item
    #: and in the status bar. Empty here, and empty is refused for an
    #: operation registered after the builtin seal, mirroring
    #: `Tool.status_tip`: a generated row has nowhere else to get one from.
    status_tip = ""

    #: What `apply` writes, for `written_layers`' default. See
    #: `WRITES_ACTIVE` and `WRITES_PALETTE_ON_INDEXED` above.
    writes: ClassVar[str] = WRITES_ACTIVE

    #: Whether a run over several selected layers applies this operation once
    #: per layer, each in turn made active. False when what `apply` writes is
    #: not the active layer at all (every animation frame, say), so running it
    #: once per selected layer would repeat one whole-image edit. Declared
    #: rather than inferred from `written_layers`, which can name exactly the
    #: active layer by coincidence. A builtin overriding `written_layers`
    #: declares this in its own class body, and a test holds it to that.
    per_layer: ClassVar[bool] = True

    def availability(self, document) -> Availability:
        """Whether this operation can run on `document` right now, judged
        by the document's shape alone.

        The override point for a precondition; callers ask `can_run`, never
        this, since a locked or hidden layer is not this method's question.
        The default says yes unconditionally, which is every operation with
        no document-shaped precondition.
        """
        return Availability(True)

    def written_layers(self, document, values: dict[str, Any]) -> tuple[Layer, ...]:
        """The layers `apply(document, values)` would write pixels into.

        An empty tuple for a palette-only edit on an indexed image, the
        active layer otherwise. An operation writing other layers overrides this, from
        the same computation its `apply` uses so the two cannot drift.
        """
        if self.writes == WRITES_PALETTE_ON_INDEXED and document.palette is not None:
            return ()
        return (document.active_layer,)

    def can_run(self, document, values: dict[str, Any] | None = None) -> Availability:
        """Whether this operation can run on `document` with `values` (the
        stored options when None). The gate every caller holding values asks.

        `availability` first: a refusal from the document's shape wins,
        since unlocking a layer would not help. Then the first layer
        `written_layers` names that is locked or hidden.
        """
        availability = self.availability(document)
        if not availability.enabled:
            return availability
        for layer in self.written_layers(document, self.options if values is None else values):
            reason = layer_refusal(layer, document, check_active_group=self.per_layer)
            if reason:
                return Availability(False, reason)
        return Availability(True)

    def can_open(self, document) -> Availability:
        """Whether the menu offers this operation before its values are
        chosen: `can_run` with the stored options by default.

        An operation whose values decide which layers it writes overrides
        this to refuse at most what no value could avoid, or a lock on a layer
        the stored values reach would grey the dialog where the user could
        pick values that miss it. `can_run` still judges the values chosen.
        """
        return self.can_run(document)

    def selects_at(self, values: dict[str, Any]) -> bool:
        """Whether `apply` at `values` sets the selection instead of writing
        pixels. False by default. Not named `sets_selection`: a region
        command carries that as a plain flag, and a method is always truthy.

        `macro.check` reads it the way it reads a region command's flag, and
        simulates a selection after the step, so a later step that needs one
        is not greyed on an image with nothing selected. The window lands a
        floating piece first and refreshes the selection only, as it does for
        a region command.
        """
        return False

    #: Whether the dialog's Preview checkbox starts checked. False only for an
    #: operation whose preview is too slow to run on every value change.
    preview_default: ClassVar[bool] = True

    #: `(checkbox label, tip)` for a preview-only view toggle under the
    #: Preview box, or None for none. When checked, the dialog hands the
    #: preview `PREVIEW_REVEAL: True` in its values; `apply` never sees it.
    #: Built by the generated dialog only, and only when it offers Preview.
    preview_reveal: ClassVar[tuple[str, str] | None] = None

    #: A plain-text paragraph shown above the generated dialog's form, or ""
    #: for none. For an operation whose effect needs saying before it is seen.
    dialog_note: ClassVar[str] = ""

    #: Whether this operation's dialog offers a preset row: saved, named sets
    #: of its values, kept by `daubed/preset_store.py`. Opt-in, so an operation
    #: whose options nobody has asked to save keeps a plain form. The generated
    #: dialog builds the row itself; a hand-built one must build its own.
    presets: ClassVar[bool] = False

    #: Read-only looks as `(stable id, name, held option values)` in combo
    #: order. Omit options a look should leave alone when applied and matched.
    factory_presets: ClassVar[tuple[tuple[str, str, dict[str, Any]], ...]] = ()

    #: Missing keys to fill when loading a nonempty user preset, for options
    #: whose absence in old files meant a specific value rather than no edit.
    legacy_preset_defaults: ClassVar[dict[str, Any]] = {}

    def upgrade_values(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        """Translate obsolete option keys in a saved preset or macro before validation.

        Return a new mapping without changing the saved values in place.
        """
        return dict(raw)

    #: The operation whose preset folder this one shares, or empty for its
    #: own. Its files stay that operation's: `preset_store` reads and writes
    #: them through its schema.
    presets_from: ClassVar[str] = ""

    #: The generated dialog's tabs, as `(title, option names)` in tab order,
    #: each tab a form of its named options in the order given. An option no
    #: section names sits above the tabs in schema order. Empty: one plain
    #: form, no tabs. Declared here rather than on each option, so the option
    #: types stay unchanged and the schema can stay append-only.
    dialog_sections: ClassVar[tuple[tuple[str, tuple[str, ...]], ...]] = ()

    #: Two adjacent numeric options displayed as one range, `(first, last, label, unit)`.
    dialog_ranges: ClassVar[tuple[tuple[str, str, str, str], ...]] = ()

    #: Index fields whose generated editors stop at the current palette's end.
    #: Their schema and held values still use the full declared range.
    palette_bounded_indices: ClassVar[tuple[str, ...]] = ()

    def dialog_section_reason(self, title: str, values, document) -> str:
        """A tooltip explaining why a tab is disabled, or empty to enable it."""
        return ""

    def dialog_option_visible(self, name: str, values, document) -> bool | None:
        """Override visibility for this field; None leaves Qt's layout alone."""
        return None

    #: The slug of the help page describing this operation (`02-tools`), for
    #: the help popup's link to the book, or "" for no link. An addon has no
    #: page in the shipped book, so it leaves this empty.
    help_page: ClassVar[str] = ""

    def help_entries(self) -> tuple[HelpEntry, ...]:
        """What the dialog's help popup lists, in the dialog's order.

        By default: a Preset entry when `presets` is set, then every built
        option with its `tip`, in `dialog_order`. An unbuilt option is left
        out, since its greyed field carries its own reason. A hand-built
        dialog whose controls are not one per option overrides this.
        """
        entries = [HelpEntry("Preset", PRESET_HELP)] if self.presets else []
        for option, section in dialog_order(self.options_schema(), self.dialog_sections):
            if option.is_built:
                entries.append(HelpEntry(option.label, option.tip, section, option))
        if self.preview_reveal is not None:
            entries.append(HelpEntry(*self.preview_reveal))
        return tuple(entries)

    def stops_drawing(self, name: str, values: dict[str, Any], document):
        """How the stops editor for the `GradientOption` named `name` should
        draw its gradient at `values` on `document`, as a
        `core.gradient_map.RampDrawing`, or None for an opaque, straight sRGB
        ramp.

        **None by default**, which is a gradient whose blend no other option
        changes (Metallize's). An operation whose options change how its
        gradient blends answers from its own *effective* values, so the
        dialog never has to know which option names or choice values matter.
        """
        return None

    def preset_swatch(self, values: dict[str, Any]):
        """The `(256, 4)` uint8 gradient a preset holding `values` shows in
        the preset list, or None for no picture. `values` holds only the
        preset's own keys, and there is no document: a preset is listed
        before it applies to anything.

        **None by default**, which is every operation with no gradient.
        """
        return None

    def stops_sources(self, name: str, values: dict[str, Any], document) -> tuple:
        """Stop lists the stops editor for the `GradientOption` named `name`
        can offer in place of its own at `values` on `document`, as
        `core.gradient_map.StopsSource`s, listed first in its Stops menu.

        **Empty by default.** A source that cannot apply to this document is
        still returned, with no stops and a reason, so the editor shows it
        greyed rather than leaving the user to wonder where it went.
        """
        return ()

    def stops_histogram(self, name: str, values: dict[str, Any], document, cache: dict):
        """Where `document`'s samples land on the gradient of the
        `GradientOption` named `name` at `values`, as a `(256,)` count the
        stops editor draws above its bar, or None for no strip.

        **None by default.** `cache` is a dict the dialog keeps for its life
        and hands to every call, so an operation can count the image once
        and re-place that count on each edit: the dialog is modal, so the
        document cannot change under it, and a count at 5000x5000 is too
        slow to repeat per edit.
        """
        return None

    def follow_edit(self, values: dict[str, Any], name: str) -> dict[str, Any]:
        """`values` after the option `name` was edited, with any option
        coupled to it updated to follow, for a dialog to show.

        **Identity by default**, so no operation changes by this hook
        existing. One that links options (Posterize's Linked red, green and
        blue) returns a new dict with the others moved; the dialog shows each
        moved value without reporting it as an edit of its own. Whether an
        option *applies* under the current values is a different question,
        answered by `option_state`, which the dialog already re-asks against
        its unsaved values on every edit.
        """
        return values

    def tiled_preview_axes(self, values: dict[str, Any]) -> tuple[bool, bool] | None:
        """`(horizontal, vertical)`: the axes a result at `values` is meant
        to tile along, or None for an operation unconcerned with tiling.

        An answer gives the generated dialog a Tiled box that shows tile
        copies on those axes while it is open. Display only, None by default.
        """
        return None

    def preview_transform(self, values: dict[str, Any], document):
        """The colour transform this operation would apply, for a live
        preview, or None if it has nothing to show before it is run.

        **None by default**, so no existing operation changes behaviour by
        this hook existing. An operation that implements it must produce the
        transform through the same code `apply` uses, or the preview and the
        commit can disagree, which is the one failure a preview seam must not
        have: the user judges the result from a picture that turns out not to
        be the result. The same rule holds for the two hooks below.

        This hook is for a per-pixel function of RGB. Alpha has its own hook,
        and anything spatial previews through `preview_window` instead.
        """
        return None

    def preview_alpha_transform(self, values: dict[str, Any], document):
        """The per-pixel alpha transform this operation would apply, `(N,)`
        uint8 in and out, or None. On an indexed document it rewrites the
        palette's alpha column, exactly as the committed path does."""
        return None

    def preview_window(self, values: dict[str, Any], document):
        """A `render(rect)` returning the active layer's final pixels over
        `rect`, or None.

        For an operation no per-pixel function can express: one that reads
        neighbours or absolute position, or one that reads a pixel's colour
        to decide its alpha, which the two transform hooks keep apart by
        design. `render` answers after selection
        masking, with the original pixels wherever the operation does not
        write, as `(h, w, 4)` uint8 on truecolour or `(h, w)` indices on
        indexed. Asked only when both transform hooks return None.

        Setting `pointwise_window` promises `render(rect, step=s)` equals
        `render(rect)[::s, ::s]` byte for byte, so that below 1:1 the canvas
        samples first and never renders the whole document.
        """
        return None

    def run_report(self, document, values: dict[str, Any], layers=None) -> str:
        """A sentence for the status bar after a menu run at `values` changes
        the image, or "" for none. Asked *before* `apply`, since what it reports
        can depend on the pixels the run is about to change. `layers` holds
        the selected layers' indices for a run over several, else None."""
        return ""

    def no_op_report(self, document, values: dict[str, Any]) -> str:
        """A sentence for the status bar when a menu run at `values` changed
        nothing, or "" for none. Asked after `apply` returned False."""
        return ""

    def values_refusal(self, document, values: dict[str, Any]) -> str:
        """Why `apply` would refuse `values` on `document`, or "" when it would
        run. Asked by the parameter dialog on every edit, only when OK applies
        to this image, to show the reason and grey OK; unlike `can_run` it need
        not be O(1), but should cache what it computes."""
        return ""

    @abstractmethod
    def apply(self, document, values: dict[str, Any]) -> bool:
        """Apply this operation to `document` with `values`.

        Returns whether anything changed, mirroring
        `commands.set_layer_field`: a no-op must not be recorded as a
        history item. An implementation records its own edit through
        `core/history/commands.py`; this method itself never touches the
        history stack directly.

        A `long_running` operation's `apply` also takes `progress`, reports
        through it, and lets a `Cancelled` it raises propagate: it builds its
        result in a working copy and writes the document only once that copy
        is complete, so a cancelled run leaves nothing behind to undo.

        Raises `OperationRefused` when it cannot run at these values, rather
        than returning False: a False is a no-op, which a macro walks past.
        """
        raise NotImplementedError


__all__ = [
    "CATEGORY_ALPHA",
    "CATEGORY_ANIMATION",
    "CATEGORY_BLUR_SHARPEN",
    "CATEGORY_COLOUR",
    "CATEGORY_DISTORT",
    "CATEGORY_EDGES",
    "CATEGORY_NOISE",
    "CATEGORY_RENDER",
    "CATEGORY_STYLIZE",
    "CATEGORY_TEXTURE",
    "CATEGORY_TONE",
    "MENU_ADJUSTMENTS",
    "MENU_EFFECTS",
    "PREVIEW_REVEAL",
    "WRITES_ACTIVE",
    "WRITES_PALETTE_ON_INDEXED",
    "Availability",
    "HelpEntry",
    "Operation",
    "OperationRefused",
    "dialog_order",
]
