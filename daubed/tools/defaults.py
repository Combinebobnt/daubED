"""The tool-defaults tier: which options a tool owns, and what a stored
override set is allowed to contain.

Three tiers exist once this module does, and only the first and third are
older than it:

- **schema default**: `ToolOption.default`, fixed for the build.
- **user default**: what the settings store holds, forever, per user.
- **session value**: `Tool._options` on the cached instance, until close.

**Only overrides are stored**, which is what `prune_to_overrides` enforces. A
file holding every value would pin the old number for anyone who had already
run the program once, so a later build that changed a schema default would
never reach them and it would read as the release notes being wrong. An entry
equal to its schema default is dropped rather than written.

**Pruning lives here rather than in the settings layer, and is called by the
writer rather than by the setter.** The storage layer has no business knowing
what a default is: the same argument that put `command_registry`'s own
`prune_to_overrides` beside the key table instead of beside the file. This
package is also already Qt-free, which is a test.

**A stored set from before the stroke tools took a Size, or before the Text
tool's Anti-alias tick became its Rendering choice, is migrated once**, by
`migrate_overrides`, which the window applies to every read of the store and
writes back only when it changed something. Settings import runs it on the
file's defaults before validating them, so an older export imports the same.

**A tool owns an option only if it keeps the value.** Computed rather than
listed, because the one option in the program that a tool does *not* own is
the selection tools' shared combine mode, and a hand-written list is exactly
how that exclusion gets undone: it is in `options_schema()` and it reports as
built, so any check phrased against the schema lets it through. `select.py`
pops it out of the instance dict, so intersecting the schema with a fresh
instance's `options` answers the question the store actually has: can this
value be written under this tool's name without becoming one of four copies
of one truth.
"""

from __future__ import annotations

from typing import Any

from daubed.tools.base import ToolOption

_OWNED: dict[str, tuple[ToolOption, ...]] = {}
_SHARED: tuple[ToolOption, ...] = ()
_SELECTION: tuple[str, ...] = ()

#: The registry generations the three caches above were built from (the tool
#: registry's, then the operation registry's), or `None` if they have never
#: been built. `None` rather than a number because a registry legitimately
#: sits at generation 0 before anything is filed in it.
_BUILT_AT: tuple[int, int] | None = None


def _registry():
    """The tool registry, imported on use.

    Lazily because `daubed.tools.__init__` imports every tool module and this
    one lives inside that package: a module-level import here would be a cycle
    the moment anything in `__init__` wanted this module.

    The container itself rather than its name-to-class view, because the cache
    below needs both what is in it and what generation it is at, and reading
    those off one object is what stops the two from describing different
    moments.
    """
    from daubed.tools import TOOL_REGISTRY

    return TOOL_REGISTRY


def _build_cache() -> None:
    """Fill the three caches, whenever the registry has moved on since they
    were last filled. Every public function calls this first.

    Deliberately not three module constants computed at import: this module
    lives inside the package whose `__init__` files the builtin tools, so
    there is no import-time moment at which the registry is reliably complete.
    A constant would then be empty for whoever read it first and correct for
    everyone after, which is the worst of both.

    **Keyed on the registry's generation rather than on "have I run yet".**
    A tool can be filed after this has already answered a question, and the
    old "return if the cache is non-empty" seal then kept answering from the
    list as it was, so the newcomer owned nothing: its stored options were
    read from the file and dropped on every load, with no error anywhere. A
    load-order fix does not reach it either, because most callers build a
    window directly rather than going through the application's own startup.

    **And on the operation registry's generation too.** The cache holds the
    schema entries themselves, and the Effect Brush's Effect choices are the
    registered operations: keyed on the tools alone, an operation filed after
    the first question (an addon, a JSON operation) would be missing from the
    choices every page reads here until some tool happened to register.

    `_OWNED` is cleared rather than written over, so a rebuild after a name
    goes away stops answering for it. Written over, a name that had been
    dropped would keep reporting owned options for the rest of the session.
    """
    global _SHARED, _SELECTION, _BUILT_AT

    from daubed.ops import OPERATION_REGISTRY

    registry = _registry()
    built_at = (registry.generation, OPERATION_REGISTRY.generation)
    if _BUILT_AT == built_at:
        return

    from daubed.tools.select import SelectionToolBase

    _OWNED.clear()
    selection: list[str] = []
    shared: dict[str, ToolOption] = {}
    for name, builder in registry.entries().items():
        tool = builder()
        held = set(tool.options)
        schema = tool.options_schema()
        _OWNED[name] = tuple(option for option in schema if option.name in held)
        if not issubclass(builder, SelectionToolBase):
            continue
        selection.append(name)
        # Whatever a selection tool declares but does not keep. Read off the
        # concrete tools rather than off the base class so this cannot claim
        # an option none of them actually offers.
        for option in schema:
            if option.name not in held:
                shared.setdefault(option.name, option)
    _SELECTION = tuple(selection)
    _SHARED = tuple(shared.values())
    _BUILT_AT = built_at


def selection_tools() -> tuple[str, ...]:
    """The tools sharing the options `shared_options` reports, so a page can
    say in its section note which tools a shared row covers."""
    _build_cache()
    return _SELECTION


def is_registered_tool(tool_name: str) -> bool:
    """Whether a tool answering to `tool_name` is in the registry right now.

    The question `owned_options` cannot answer, and the difference decides
    whether a stored entry is stale or merely absent. Six of the twenty-four
    tools this build ships own no options at all, so an empty ownership set says
    nothing whatever about whether the name is one the program knows: a check
    phrased as "owns nothing, so drop it" would hand the selection tools'
    shared combine mode a per-tool home, which is the one thing the store must
    never let happen.

    Read straight off the registry rather than out of the cache, so it costs
    one lookup and cannot describe a different moment than the caller's.
    """
    return _registry().get(tool_name) is not None


def owned_options(tool_name: str) -> tuple[ToolOption, ...]:
    """The schema entries `tool_name` actually keeps the value of.

    Empty for a name no tool answers to, which is what makes this safe to use
    as the "is this storable under that tool" test on both the read and the
    write side.

    **Unbuilt options are kept**, so a page can render one disabled and say
    why. Filtering them is the job of whichever caller is about to *write* a
    value. `Tool.set_option` refuses an unbuilt option outright, so a stored
    value for one is a value that raises the moment anything tries to use it.
    """
    _build_cache()
    return _OWNED.get(tool_name, ())


def shared_options() -> tuple[ToolOption, ...]:
    """The options owned by a family of tools rather than by one tool.

    Today exactly the selection tools' combine mode. It is here rather than
    absent because a page that only rendered `owned_options` would silently
    drop the one control four tools share, and "the Mode row went missing"
    reads as a rendering fault rather than as an exclusion working.
    """
    _build_cache()
    return _SHARED


def _whole_number(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _comparable(value: Any) -> Any:
    """`value` in the shape its schema default has: a list as a tuple."""
    return tuple(value) if isinstance(value, list) else value


def migrate_overrides(values: dict[str, dict[str, Any]]) -> tuple[dict[str, dict], bool]:
    """Stored stroke-tool radii as sizes, and the Text tool's stored
    `antialias` as its `rendering`: `(migrated, changed)`.

    The stroke tools took a Radius `r` before they took a Size, the dab's
    width, which is `2r + 1`. For each registered `StrokeTool` that owns
    `size` but not `radius`, a stored whole-number `radius` becomes that
    `size` unless a whole-number `size` is already stored, which wins, and `radius` is
    dropped either way: a flag or a string there was never a radius. Without
    this, `owned_options` would skip every stored radius on the read path
    and the next write would prune it, so every brush would silently open at
    its default size.

    **Scoped to the stroke tools**, since another tool may own an option of
    either name for another quantity (the Text tool's `size` is its font
    size). Anything else passes through untouched, a name no tool answers to
    included, for `prune_to_overrides`' reason. Clamping stays the tool's
    job, so a radius past the range becomes a size past it and `set_option`
    clamps it.

    The Text tool's Anti-alias tick became a Rendering choice: a stored
    `antialias` true becomes `rendering: "smooth"`, false is dropped (Hard is
    the default), and `antialias` goes either way; a stored `rendering` wins.
    **Scoped by the tool name `"text"`**: Brush, Line and others own an
    `antialias` of their own, which stays.

    Pure: `values` is not modified, and `changed` says whether anything was
    rewritten, so a caller can write the store back only then.
    """
    from daubed.tools.stroke import StrokeTool

    migrated: dict[str, dict] = {}
    changed = False
    for tool_name, options in values.items():
        if tool_name == "text" and isinstance(options, dict) and "antialias" in options:
            rewritten = {name: value for name, value in options.items() if name != "antialias"}
            if "rendering" not in rewritten and options["antialias"] is True:
                rewritten["rendering"] = "smooth"
            migrated[tool_name] = rewritten
            changed = True
            continue
        builder = _registry().get(tool_name)
        if (
            "radius" not in options
            or not isinstance(builder, type)
            or not issubclass(builder, StrokeTool)
        ):
            migrated[tool_name] = dict(options)
            continue
        owned = {option.name for option in owned_options(tool_name)}
        if "size" not in owned or "radius" in owned:
            migrated[tool_name] = dict(options)
            continue
        rewritten = {name: value for name, value in options.items() if name != "radius"}
        radius = options["radius"]
        if not _whole_number(rewritten.get("size")) and _whole_number(radius):
            rewritten["size"] = 2 * radius + 1
        migrated[tool_name] = rewritten
        changed = True
    return migrated, changed


def prune_to_overrides(values: dict[str, dict[str, Any]]) -> dict[str, dict]:
    """Drop everything that matches its schema default, leaving only the diff.

    Also drops any option a tool does not *own*. That is not the same test as
    "unknown": the combine mode is declared, built and reachable through
    `option()`, so a check phrased against the schema keeps it, and a kept
    entry would put one shared value under four tool keys with the last one
    restored deciding what the other three got. `owned_options` is the only
    test that excludes it.

    **A whole entry under a name no tool answers to is kept verbatim**, and
    the split between the two cases is on what kind of name is unknown. An
    unrecognised *option* under a tool that is loaded is genuinely stale, and
    a loaded tool is the authority on its own schema. An unrecognised *tool
    name* is a much weaker statement: it says only that nothing answers to it
    in this session. Dropping it means one edit to an unrelated tool silently
    discards every option the user ever set for anything not loaded right now,
    and nothing anywhere reports the loss. A preserved entry is inert while
    its tool is away, because `owned_options` answers `()` for the name on
    every read path, so keeping it costs nothing but the bytes.

    An entry left with nothing still drops, preserved or not: `{"x": {}}` in
    the file is an override set claiming an override it does not have.

    **A colour is compared as a tuple.** The store reads one back as a JSON
    list, and a list never equals the tuple default, so a colour at its
    default would otherwise be kept forever.
    """
    clean: dict[str, dict] = {}
    for tool_name, options in values.items():
        if not is_registered_tool(tool_name):
            if options:
                clean[tool_name] = dict(options)
            continue
        owned = {option.name: option for option in owned_options(tool_name)}
        kept = {
            name: value
            for name, value in options.items()
            if name in owned and _comparable(value) != owned[name].default
        }
        if kept:
            clean[tool_name] = kept
    return clean
