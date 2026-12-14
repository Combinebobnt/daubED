"""The tool-defaults tier: ownership, sharing, and what survives pruning.

Qt-free, like the module it covers, these run in the 200-odd tests that
predate any PyQt5 in this project and must keep doing so.
"""

import pytest

from daubed.tools import TOOL_CLASSES, TOOL_REGISTRY
from daubed.tools.defaults import (
    is_registered_tool,
    migrate_overrides,
    owned_options,
    prune_to_overrides,
    selection_tools,
    shared_options,
)
from daubed.tools.fill import ALPHA_MODE_OPTION, ALPHA_MODE_STRAIGHT, FillTool
from daubed.tools.select import COMBINE_OPTION, WandSelectTool

#: A tool name nothing will ever answer to, for the "this build has no such
#: tool" cases. Deliberately not the name of a plausible tool: these tests
#: assert on what happens when a name is *unknown*, so a name somebody might
#: one day install would make them pass for the opposite reason on that
#: machine, quietly and only there.
ABSENT_TOOL = "no-such-tool"

# ----------------------------------------------------------------------
# Ownership
# ----------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(TOOL_REGISTRY.builtin_names()))
def test_owned_options_are_exactly_the_values_a_tool_keeps(name):
    """The anti-drift assertion the whole module exists for.

    `owned_options` is computed rather than listed precisely so it cannot
    disagree with what `Tool.options` (and therefore the store) can hold.
    A hand-written list would pass on the day it was written and rot on the
    day a tool changed.

    **The shipped tools, which are the ones this suite covers.** The names are
    read at collection, so a tool registered by a test that ran earlier would
    otherwise be a case here or not depending on the order.
    """
    tool = TOOL_CLASSES[name]()
    assert {option.name for option in owned_options(name)} == set(tool.options)


def test_a_selection_tool_does_not_own_the_combine_mode():
    """The single exclusion this module exists to make, stated on its own.

    It is not the "unknown option" case: `combine` is in `options_schema()`,
    reports as built, and answers through `option()`. Only the intersection
    with what the instance keeps excludes it.
    """
    for name in ("select", "ellipse", "lasso", "wand"):
        assert COMBINE_OPTION not in {o.name for o in owned_options(name)}, name
    # The wand's own choice option *is* owned, so the exclusion is specific
    # rather than the whole tool dropping out.
    assert "match" in {o.name for o in owned_options("wand")}


def test_an_unknown_tool_owns_nothing_rather_than_raising():
    """Which is what makes this safe as the read-side filter, and what makes
    an entry preserved for an absent tool inert rather than dangerous: a
    config naming a tool nothing answers to degrades to nothing, not to an
    error and not to a value anything acts on."""
    assert owned_options(ABSENT_TOOL) == ()


def test_owning_nothing_is_not_the_same_answer_as_not_being_known():
    """The distinction the storage path splits on, pinned on its own because
    the two look interchangeable and are not. Four of the nineteen tools this
    build ships own no options at all, so "owns nothing" would classify a
    fifth of the program as unknown, and preserving a `select` entry verbatim is
    exactly how the shared combine mode gets a per-tool home."""
    assert owned_options("select") == ()
    assert is_registered_tool("select") is True
    assert is_registered_tool(ABSENT_TOOL) is False


def test_owned_options_keep_an_unbuilt_option(register_addon_tool):
    """Kept here and filtered by whoever writes. A page renders one disabled
    and says why, which it cannot do for an option it is never handed.

    On an addon stub: no shipped tool declares an unbuilt option any more,
    and an addon still may."""
    from daubed.core.options import IntOption

    register_addon_tool(
        options_schema=lambda self: (
            IntOption("depth", "Depth", 0, 4, 0, unbuilt_reason="Not built yet: depth."),
        )
    )
    depth = {o.name: o for o in owned_options("demo_addon")}["depth"]
    assert depth.is_built is False
    assert depth.unbuilt_reason


# ----------------------------------------------------------------------
# Sharing
# ----------------------------------------------------------------------


def test_the_combine_mode_is_reported_as_shared():
    """It has to be reported *somewhere*, or a page built from `owned_options`
    alone would silently drop the one control four tools have in common."""
    assert [option.name for option in shared_options()] == [COMBINE_OPTION]


def test_selection_tools_names_the_four_that_share_it():
    """**Intersected with the shipped tools rather than compared outright.**
    The list is computed by `issubclass` over the whole registry, so an addon
    subclassing the selection base lands in it automatically, and a
    polygon-select is one of the likelier addons anyone would write. An exact
    equality here would report that as a defect while the sharing it is about
    is working exactly as designed.
    """
    shipped = set(TOOL_REGISTRY.builtin_names())
    assert set(selection_tools()) & shipped == {"select", "ellipse", "lasso", "wand"}


def test_nothing_is_both_owned_and_shared():
    """The two lists partition the schema. An option in both would be a value
    with two homes, which is the state the sharing exists to prevent."""
    shared_names = {option.name for option in shared_options()}
    for name in TOOL_REGISTRY.builtin_names():
        assert not shared_names & {o.name for o in owned_options(name)}, name


# ----------------------------------------------------------------------
# Pruning
# ----------------------------------------------------------------------


def test_a_value_equal_to_its_schema_default_is_dropped():
    """Storing it would pin today's number for anyone who has run the program
    once, so a later build that changed the default would never reach them."""
    assert prune_to_overrides({"pencil": {"size": 1}}) == {}


def test_a_value_that_differs_is_kept():
    assert prune_to_overrides({"pencil": {"size": 11}}) == {"pencil": {"size": 11}}


def test_a_tool_left_with_nothing_drops_out_entirely():
    """Rather than leaving an empty dict behind: `{"pencil": {}}` in the file
    is an override set claiming an override it does not have."""
    values = {"pencil": {"size": 1}, "wand": {"match": "global"}}
    assert prune_to_overrides(values) == {"wand": {"match": "global"}}


def test_an_unknown_option_under_a_known_tool_is_dropped():
    """A loaded tool is the authority on its own schema, so an option name it
    does not have is genuinely stale rather than merely absent."""
    assert prune_to_overrides({"pencil": {"wobble": 3}}) == {}


def test_an_entry_for_a_tool_this_build_has_none_of_is_kept_verbatim():
    """The other half of the same split, and the opposite answer.

    An unknown *option* under a loaded tool is stale. An unknown *tool name*
    says only that nothing answers to it right now, which a tool the user has
    installed and is not running satisfies exactly. Dropping it means one edit
    to an unrelated tool discards every option they ever set for anything
    absent, with nothing anywhere reporting it.

    Verbatim rather than pruned, because there is no schema to prune against:
    the value is compared to a default only by whatever build has the tool.
    """
    assert prune_to_overrides({ABSENT_TOOL: {"radius": 2}}) == {
        ABSENT_TOOL: {"radius": 2}
    }
    # Alongside a live entry, so preservation is not an all-or-nothing path.
    mixed = {ABSENT_TOOL: {"radius": 2}, "pencil": {"size": 1}}
    assert prune_to_overrides(mixed) == {ABSENT_TOOL: {"radius": 2}}


def test_an_absent_tool_left_with_nothing_still_drops_out():
    """Preservation does not extend to an empty dict: `{"x": {}}` in the file
    is an override set claiming an override it does not have, whether or not
    anything answers to `x`."""
    assert prune_to_overrides({ABSENT_TOOL: {}}) == {}


# ----------------------------------------------------------------------
# Migration: a stroke tool's stored radius becomes its size
# ----------------------------------------------------------------------


def test_a_stored_stroke_tool_radius_migrates_to_its_size():
    """`2r + 1`, the same dab, and `changed` says a write-back is due. The
    input is not touched. A size over the range is the tool's to clamp."""
    stored = {"brush": {"radius": 9, "hardness": 40}, "pencil": {"radius": 32}}
    migrated, changed = migrate_overrides(stored)
    assert migrated == {"brush": {"hardness": 40, "size": 19}, "pencil": {"size": 65}}
    assert changed is True
    assert stored == {"brush": {"radius": 9, "hardness": 40}, "pencil": {"radius": 32}}


def test_a_stored_size_wins_over_a_stored_radius():
    migrated, changed = migrate_overrides({"brush": {"radius": 9, "size": 4}})
    assert migrated == {"brush": {"size": 4}}
    assert changed is True


def test_a_stored_size_that_is_not_a_whole_number_loses_to_the_radius():
    """Only a hand-edited file gets here; the radius is the one usable value."""
    migrated, changed = migrate_overrides({"brush": {"radius": 9, "size": "abc"}})
    assert migrated == {"brush": {"size": 19}}
    assert changed is True


def test_a_radius_outside_the_stroke_tools_is_left_alone():
    """An unregistered name passes through verbatim, as `prune_to_overrides`
    keeps it, and so does the Text tool, whose `size` is its font size: the
    migration is scoped to the stroke tools. Nothing rewritten, so no write."""
    stored = {ABSENT_TOOL: {"radius": 2}, "text": {"radius": 3, "size": 12}}
    migrated, changed = migrate_overrides(stored)
    assert migrated == stored
    assert changed is False


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ({"antialias": True, "size": 20}, {"size": 20, "rendering": "smooth"}),
        ({"antialias": False, "size": 20}, {"size": 20}),
        ({"antialias": True, "rendering": "hard"}, {"rendering": "hard"}),
    ],
    ids=["true-is-smooth", "false-is-dropped", "rendering-wins"],
)
def test_the_text_tools_stored_antialias_migrates_to_rendering(stored, expected):
    migrated, changed = migrate_overrides({"text": stored})
    assert migrated == {"text": expected}
    assert changed is True


def test_another_tools_stored_antialias_is_left_alone():
    """Brush, Line and others own an `antialias` of their own: the Text
    migration is scoped by name. Revert: drop the name check (red)."""
    stored = {"brush": {"antialias": True}, "line": {"antialias": False}}
    migrated, changed = migrate_overrides(stored)
    assert migrated == stored
    assert changed is False


@pytest.mark.parametrize("value", [True, "3", 2.5])
def test_a_radius_that_is_not_a_whole_number_is_dropped(value):
    migrated, changed = migrate_overrides({"brush": {"radius": value, "spacing": 2}})
    assert migrated == {"brush": {"spacing": 2}}
    assert changed is True


def test_an_addon_stroke_tool_that_still_owns_radius_keeps_it():
    """An addon written before Size, inheriting the Pencil's `size` but
    declaring its own `radius`, keeps its stored radius verbatim: rewritten,
    the write-back would prune a `size` it reads nothing from."""
    from daubed.core.options import IntOption
    from daubed.tools import TOOL_REGISTRY
    from daubed.tools.pencil import PencilTool

    class OldAddon(PencilTool):
        name = "oldaddon"
        title = "Old addon"
        status_tip = "A stub stroke tool, filed by a test rather than shipped."

        def options_schema(self):
            return (*super().options_schema(), IntOption("radius", "Radius", 0, 32, 0))

    try:
        TOOL_REGISTRY.register(OldAddon)
        migrated, changed = migrate_overrides({"oldaddon": {"radius": 4}})
        assert migrated == {"oldaddon": {"radius": 4}}
        assert changed is False
    finally:
        TOOL_REGISTRY.reset_addons()


def test_a_store_with_no_radius_is_returned_unchanged():
    stored = {"brush": {"size": 4}, "wand": {"match": "global"}}
    migrated, changed = migrate_overrides(stored)
    assert migrated == stored
    assert changed is False


def test_the_shared_combine_mode_cannot_be_stored_under_a_tool():
    """**The one that is not the unknown-name case.** A hand-edited config is
    exactly how one shared value gets four per-tool homes, and the last one
    restored would decide what the other three got. `combine` passes every
    check phrased against the schema, so this pins the check that excludes it.
    """
    assert prune_to_overrides({"select": {COMBINE_OPTION: "union"}}) == {}
    # Even alongside a legitimate entry for the same tool.
    assert prune_to_overrides(
        {"wand": {COMBINE_OPTION: "union", "match": "global"}}
    ) == {"wand": {"match": "global"}}


def test_a_stored_colour_prunes_against_its_tuple_default(register_addon_tool):
    """The store reads a colour back as a JSON list, which never equals the
    tuple default: compared raw, a colour at its default would stay stored
    and pin today's value. On an addon stub with a grouped colour and index."""
    from daubed.core.options import ColourOption, IndexOption

    register_addon_tool(
        options_schema=lambda self: (
            ColourOption("glow_colour", "Glow colour", (0, 0, 0, 255), group="glow"),
            IndexOption("glow_index", "Glow index", 0, 255, 0, group="glow"),
        )
    )
    assert prune_to_overrides({"demo_addon": {"glow_colour": [0, 0, 0, 255]}}) == {}
    assert prune_to_overrides({"demo_addon": {"glow_colour": (0, 0, 0, 255)}}) == {}
    assert prune_to_overrides({"demo_addon": {"glow_index": 0}}) == {}
    assert prune_to_overrides(
        {"demo_addon": {"glow_colour": [9, 0, 0, 255], "glow_index": 4}}
    ) == {"demo_addon": {"glow_colour": [9, 0, 0, 255], "glow_index": 4}}


def test_a_choice_option_prunes_against_its_own_default():
    assert prune_to_overrides({"wand": {"match": "contiguous"}}) == {}
    assert prune_to_overrides({"wand": {"match": "global"}}) == {
        "wand": {"match": "global"}
    }


TOLERANCE_GROUP_DEFAULTS = {
    "tolerance": 0,
    "per_channel": False,
    "hue_tolerance": 10,
    "saturation_tolerance": 100,
    "value_tolerance": 100,
    "alpha_tolerance": 0,
}


#: The tools carrying the whole tolerance group, each owning its own copy.
TOLERANT_TOOLS = ("wand", "fill", "recolour")


def test_the_tolerance_group_is_owned_by_the_wand_the_fill_and_recolour_and_no_other_tool():
    """Ordinary per-tool options, unlike `combine`: each of the three owns
    the whole group, and no other tool owns any of it."""
    for name in TOLERANT_TOOLS:
        defaults = {o.name: o.default for o in owned_options(name)}
        group = {key: defaults.get(key, "missing") for key in TOLERANCE_GROUP_DEFAULTS}
        assert group == TOLERANCE_GROUP_DEFAULTS, name
    for name in TOOL_CLASSES:
        if name not in TOLERANT_TOOLS:
            assert not set(TOLERANCE_GROUP_DEFAULTS) & {o.name for o in owned_options(name)}, name


@pytest.mark.parametrize("name", TOLERANT_TOOLS)
def test_the_tolerance_options_store_only_their_diffs(name):
    assert prune_to_overrides({name: dict(TOLERANCE_GROUP_DEFAULTS)}) == {}
    changed = {**TOLERANCE_GROUP_DEFAULTS, "per_channel": True, "hue_tolerance": 30}
    assert prune_to_overrides({name: changed}) == {
        name: {"per_channel": True, "hue_tolerance": 30}
    }
    assert prune_to_overrides({name: {**TOLERANCE_GROUP_DEFAULTS, "tolerance": 25}}) == {
        name: {"tolerance": 25}
    }


@pytest.fixture
def late_tool():
    """A tool filed into the live registry *after* the caches have answered.

    The build is forced here rather than left to whatever ran first, and that
    is the whole fixture. A cache that has never been filled fills itself on
    the next call and finds the newcomer already there, so a test relying on
    an alphabetically-earlier module having asked a question first passes in
    the broken state as readily as in the fixed one.

    The teardown is not tidiness: a stub left in the shared registry outlives
    the test that filed it and turns up in an unrelated module, which under
    this suite's randomised order is a failure nobody can reproduce from the
    report.
    """
    from daubed.core.options import IntOption
    from daubed.tools import TOOL_REGISTRY
    from daubed.tools.base import Tool

    class LateTool(Tool):
        name = "late"
        title = "Late"
        # Required of anything filed after the seal: the panel row it gets is
        # generated, so there is nowhere else for a tip to come from.
        status_tip = "A stub tool, filed by a test rather than shipped."

        def options_schema(self):
            return (IntOption("width", "Width", 1, 9, 3),)

    owned_options("pencil")

    try:
        TOOL_REGISTRY.register(LateTool)
        yield LateTool
    finally:
        TOOL_REGISTRY.reset_addons()


def test_a_tool_filed_after_the_caches_answered_is_pruned_not_preserved(late_tool):
    """A tool that *is* here is pruned against its own schema, whenever it
    arrived.

    Preservation is the answer for a name nothing answers to, and the registry
    is asked that question directly, so a tool filed late is never mistaken for
    an absent one. What it can be mistaken for is a tool that owns nothing, and
    the ownership cache is where that goes wrong: sealed on first use, it keeps
    answering from the tool list as it was, and a newcomer's every stored
    option is then read out of the config and dropped again on every load, with
    no error raised anywhere.

    **Both directions asserted, and the second is the one that fires.** With a
    sealed cache the first passes for the opposite reason: the entry is dropped
    because the tool appears to own nothing, not because the value matches a
    default. A test asserting only that would report the bug as fixed.
    """
    default = {o.name: o for o in late_tool().options_schema()}["width"].default

    assert prune_to_overrides({"late": {"width": default}}) == {}
    assert prune_to_overrides({"late": {"width": default + 1}}) == {
        "late": {"width": default + 1}
    }


# ----------------------------------------------------------------------
# alpha_mode: the fill and the wand share one schema object, not one value
# ----------------------------------------------------------------------
#
# The opposite shape from `combine` above, on purpose. `combine` is one value
# four tools must never disagree about, so it lives on the base class and each
# subclass's `__init__` pops it back out of `self._options`. The fill and the
# wand are unrelated tool classes with no shared strip row binding them, so
# `alpha_mode` gets the ordinary treatment instead: the same `ChoiceOption`
# object is referenced from both schemas so label and tip cannot drift, but
# neither tool pops it, so `OptionHolder.__init__` seeds it into each
# instance's own `_options` dict exactly like `match` or `radius` would be.
# These tests pin that this is what actually happens, in the same shape
# AGENTS.md's own bug report is written in: a stored per-tool value must not
# decide what an unrelated tool reads.


def test_alpha_mode_is_owned_independently_by_the_fill_and_the_wand():
    """Not popped by either `__init__`, unlike `combine`: both keep the value,
    so both own it. If either tool ever stopped owning it, the generic
    parametrized `test_owned_options_are_exactly_the_values_a_tool_keeps`
    above would already say so; this pins the specific pair by name."""
    assert ALPHA_MODE_OPTION in {o.name for o in owned_options("fill")}
    assert ALPHA_MODE_OPTION in {o.name for o in owned_options("wand")}


def test_alpha_mode_is_not_reported_as_shared():
    """`shared_options` is the selection tools' `combine` mechanism, built for
    a value with one home across a family of tools sharing a base class. The
    fill is not a selection tool at all, so `alpha_mode` has no way onto that
    list, and this pins that it does not appear there by any other route
    either."""
    assert ALPHA_MODE_OPTION not in {o.name for o in shared_options()}


def test_setting_alpha_mode_on_the_fill_does_not_change_the_wands():
    """The read-side leak `AGENTS.md` documents by name, aimed at this pair:
    with `combine` phrased as a per-tool key sharing a class attribute, a
    stored `{"select": {"combine": "subtract"}}` puts every selection tool on
    Subtract. The equivalent failure here would be setting the fill's
    alpha_mode and having a *freshly constructed* wand read it back, which is
    exactly what happens if `alpha_mode` were ever hoisted onto a shared
    holder the way `combine` is. It is not: each tool's `_options` dict is its
    own, seeded independently at construction, so this must stay green.
    """
    fill = FillTool()
    fill.set_option(ALPHA_MODE_OPTION, ALPHA_MODE_STRAIGHT)
    assert WandSelectTool().option(ALPHA_MODE_OPTION) != ALPHA_MODE_STRAIGHT


def test_setting_alpha_mode_on_the_wand_does_not_change_the_fills():
    """The other direction of the same leak, since a shared holder would leak
    both ways at once and a one-directional test could pass by accident."""
    wand = WandSelectTool()
    wand.set_option(ALPHA_MODE_OPTION, ALPHA_MODE_STRAIGHT)
    assert FillTool().option(ALPHA_MODE_OPTION) != ALPHA_MODE_STRAIGHT


def test_alpha_mode_prunes_and_stores_independently_per_tool():
    """The write-side half of the same guarantee: an override for one tool
    must not imply, or require, one for the other, unlike `combine`, which
    `prune_to_overrides` refuses to store under any tool name at all."""
    assert prune_to_overrides({"fill": {ALPHA_MODE_OPTION: ALPHA_MODE_STRAIGHT}}) == {
        "fill": {ALPHA_MODE_OPTION: ALPHA_MODE_STRAIGHT}
    }
    assert prune_to_overrides({"wand": {ALPHA_MODE_OPTION: ALPHA_MODE_STRAIGHT}}) == {
        "wand": {ALPHA_MODE_OPTION: ALPHA_MODE_STRAIGHT}
    }
    # Both at once, to different values, neither affecting the other's entry.
    assert prune_to_overrides(
        {
            "fill": {ALPHA_MODE_OPTION: ALPHA_MODE_STRAIGHT},
            "wand": {"match": "global"},
        }
    ) == {
        "fill": {ALPHA_MODE_OPTION: ALPHA_MODE_STRAIGHT},
        "wand": {"match": "global"},
    }
