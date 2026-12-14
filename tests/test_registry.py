"""The shared name-to-entry container, and the tool registry built on it.

Everything about the container itself is asserted on a *fresh* `Registry`
built in the test. The live tool registry is only ever read here, never
registered into: a stub left behind in it outlives this module and surfaces
somewhere else entirely, which under the randomised test order this suite runs
in is a failure nobody can reproduce from the report.
"""

import pytest

from daubed.core.options import (
    BoolOption,
    ChoiceOption,
    ColourOption,
    IndexOption,
    IntOption,
    Option,
    OptionState,
)
from daubed.core.registry import Registry, ShadowedNameError
from daubed.tools import (
    TOOL_CLASSES,
    TOOL_REGISTRY,
    IncompleteToolError,
    ToolRegistry,
)
from daubed.tools import base as tools_base


def _entry(name, tag=""):
    """A stand-in entry: the container inspects nothing but `name`.

    `tag` only reaches the class's repr, so that two entries claiming one name
    are told apart in a failure message rather than both reading as
    `Entry_alpha`.
    """
    return type(f"Entry_{name}{tag}", (), {"name": name})


def _sealed(*names):
    registry = Registry("widget")
    for name in names:
        registry.register(_entry(name))
    registry.seal_builtins()
    return registry


# ----------------------------------------------------------------------
# Order
# ----------------------------------------------------------------------


def test_builtins_keep_the_order_they_were_registered_in():
    registry = _sealed("alpha", "beta", "gamma")
    assert registry.names() == ("alpha", "beta", "gamma")
    assert registry.builtin_names() == ("alpha", "beta", "gamma")


def test_later_registrations_follow_every_builtin_in_arrival_order():
    """The ordering guarantee the container's docstring makes, and the reason
    it makes one: a consumer turns this into a tuple and compares that tuple
    for equality, so a container that interleaved or sorted would reorder the
    Tools panel with no other symptom."""
    registry = _sealed("alpha", "beta")
    registry.register(_entry("zulu"))
    registry.register(_entry("aardvark"))

    assert registry.names() == ("alpha", "beta", "zulu", "aardvark")
    assert registry.builtin_names() == ("alpha", "beta")
    assert registry.addon_names() == ("zulu", "aardvark")


def test_the_view_iterates_in_the_same_order_as_names():
    registry = _sealed("alpha", "beta")
    registry.register(_entry("zulu"))
    assert tuple(registry.entries()) == registry.names()


def test_a_name_registered_before_the_seal_is_a_builtin_and_after_it_is_not():
    registry = _sealed("alpha")
    registry.register(_entry("zulu"))
    assert registry.is_builtin("alpha") is True
    assert registry.is_builtin("zulu") is False
    assert registry.is_builtin("nothing-by-this-name") is False


# ----------------------------------------------------------------------
# Shadow refusal
# ----------------------------------------------------------------------


def test_a_later_registration_cannot_take_a_builtin_name():
    """Refused rather than allowed to win, because call sites name a builtin
    as a literal string: an entry that displaced one would break the feature
    reading it with no error raised anywhere.

    **The attempt is swallowed rather than asserted on**, deliberately, and
    the next test asserts the raise instead. What this one is for is the
    *harm*, and a `pytest.raises` around the call would stop at "did not
    raise" without ever reaching it, reporting that a guard is missing rather
    than that a builtin was silently replaced.
    """
    registry = Registry("widget")
    incumbent = _entry("alpha", "_incumbent")
    registry.register(incumbent)
    registry.seal_builtins()
    impostor = _entry("alpha", "_impostor")

    try:
        registry.register(impostor)
    except ShadowedNameError:
        pass

    assert registry.get("alpha") is incumbent
    assert registry.get("alpha") is not impostor
    assert registry.addon_names() == ()
    assert registry.names() == ("alpha",)


def test_the_refusal_names_both_the_incumbent_and_the_newcomer():
    registry = _sealed("alpha")
    with pytest.raises(ShadowedNameError) as raised:
        registry.register(_entry("alpha"))
    message = str(raised.value)
    assert "alpha" in message
    assert "builtin" in message


def test_two_late_registrations_cannot_share_one_name_either():
    """Two things answering to one name is the same failure whichever tier
    the incumbent is in."""
    registry = _sealed("alpha")
    first = _entry("zulu")
    registry.register(first)
    with pytest.raises(ShadowedNameError):
        registry.register(_entry("zulu"))
    assert registry.get("zulu") is first


def test_an_entry_without_a_name_is_refused():
    registry = Registry("widget")
    with pytest.raises(ValueError):
        registry.register(type("Nameless", (), {}))
    with pytest.raises(ValueError):
        registry.register(_entry(""))


def test_a_missing_name_reads_as_none_rather_than_raising():
    registry = _sealed("alpha")
    assert registry.get("beta") is None


# ----------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------


def test_registering_bumps_the_generation():
    registry = Registry("widget")
    start = registry.generation
    registry.register(_entry("alpha"))
    after_one = registry.generation
    registry.register(_entry("beta"))
    assert start < after_one < registry.generation


def test_sealing_does_not_bump_the_generation():
    """The seal records which tier later entries land in. It changes nothing
    a cache keyed on the generation would need to rebuild for."""
    registry = Registry("widget")
    registry.register(_entry("alpha"))
    before = registry.generation
    registry.seal_builtins()
    assert registry.generation == before


def test_a_refused_registration_does_not_bump_the_generation():
    registry = _sealed("alpha")
    before = registry.generation
    with pytest.raises(ShadowedNameError):
        registry.register(_entry("alpha"))
    assert registry.generation == before


def test_rollback_and_reset_bump_the_generation_too():
    """Monotonic and never reused, so a value read once stays a usable
    description of the registry as it was then."""
    registry = _sealed("alpha")
    mark = registry.generation
    registry.register(_entry("zulu"))
    after_register = registry.generation
    registry.rollback_to(mark)
    after_rollback = registry.generation
    registry.reset_addons()
    assert mark < after_register < after_rollback < registry.generation


# ----------------------------------------------------------------------
# Rollback
# ----------------------------------------------------------------------


def test_rollback_drops_exactly_what_arrived_after_the_mark():
    """For a load that registered some of its entries and then raised: a
    half-live entry left behind is worse than either finishing or failing."""
    registry = _sealed("alpha")
    registry.register(_entry("early"))
    mark = registry.generation
    registry.register(_entry("late"))
    registry.register(_entry("later"))

    registry.rollback_to(mark)

    assert registry.names() == ("alpha", "early")
    assert registry.get("late") is None
    assert registry.get("later") is None


def test_rollback_never_drops_a_builtin():
    """Whatever generation is passed. The builtin tier is what the program
    ships, so a caller asking to unwind past it is describing a bug."""
    registry = _sealed("alpha", "beta")
    registry.register(_entry("zulu"))
    registry.rollback_to(0)
    assert registry.names() == ("alpha", "beta")
    assert registry.builtin_names() == ("alpha", "beta")


def test_rollback_to_the_current_generation_drops_nothing():
    registry = _sealed("alpha")
    registry.register(_entry("zulu"))
    registry.rollback_to(registry.generation)
    assert registry.names() == ("alpha", "zulu")


def test_a_name_dropped_by_rollback_can_be_registered_again():
    registry = _sealed("alpha")
    mark = registry.generation
    registry.register(_entry("zulu"))
    registry.rollback_to(mark)
    replacement = _entry("zulu")
    registry.register(replacement)
    assert registry.get("zulu") is replacement


# ----------------------------------------------------------------------
# Reset
# ----------------------------------------------------------------------


def test_reset_clears_every_late_registration_and_keeps_the_builtins():
    registry = _sealed("alpha", "beta")
    registry.register(_entry("zulu"))
    registry.register(_entry("yankee"))

    registry.reset_addons()

    assert registry.names() == ("alpha", "beta")
    assert registry.addon_names() == ()
    assert tuple(registry.entries()) == ("alpha", "beta")


def test_reset_is_safe_with_nothing_to_clear():
    registry = _sealed("alpha")
    registry.reset_addons()
    registry.reset_addons()
    assert registry.names() == ("alpha",)


# ----------------------------------------------------------------------
# The view
# ----------------------------------------------------------------------


def test_the_view_refuses_a_write():
    """A caller that could write through it would be registering without the
    name check, which is the one thing the container exists to do."""
    registry = _sealed("alpha")
    view = registry.entries()
    with pytest.raises(TypeError):
        view["beta"] = _entry("beta")
    with pytest.raises(TypeError):
        del view["alpha"]


def test_the_view_is_live_rather_than_a_snapshot():
    registry = _sealed("alpha")
    view = registry.entries()
    registry.register(_entry("zulu"))
    assert "zulu" in view
    registry.reset_addons()
    assert "zulu" not in view


# ----------------------------------------------------------------------
# The tool registry built on it
# ----------------------------------------------------------------------


def test_every_tool_is_a_sealed_builtin_in_its_declared_order():
    """The exact list, as an ordered equality rather than a count: the panel
    and the keybind table both derive their order from this one."""
    assert TOOL_REGISTRY.sealed is True
    assert TOOL_REGISTRY.builtin_names() == (
        "pencil",
        "brush",
        "eraser",
        "fill",
        "recolour",
        "shapes",
        "line",
        "text",
        "gradient",
        "eyedropper",
        "clone",
        "smudge",
        "effect_brush",
        "smart_fill_brush",
        "liquify",
        "select",
        "ellipse",
        "lasso",
        "wand",
        "move",
        "bounds",
        "spray",
        "pan",
        "zoom",
    )
    assert TOOL_REGISTRY.addon_names() == ()


def test_tool_classes_is_the_registry_view():
    assert tuple(TOOL_CLASSES) == TOOL_REGISTRY.names()
    for name, cls in TOOL_CLASSES.items():
        assert TOOL_REGISTRY.get(name) is cls
        assert cls.name == name


def test_tool_classes_cannot_be_written_to():
    """It used to be a plain dict, which is a list anything can add to
    quietly. The tools in it are the ones the suite covers as exact
    equalities, so the container is what draws that line."""
    with pytest.raises(TypeError):
        TOOL_CLASSES["stub"] = object


def test_the_offsets_tool_stays_out_of_the_registry():
    """It is not a peer tool: the sprite-offset dialog installs its own
    instance, so a registry entry would give it a panel row and a keybind row
    that installed a tool the dialog is meanwhile driving."""
    assert "offsets" not in TOOL_CLASSES


# ----------------------------------------------------------------------
# What a tool arriving after the seal has to bring
# ----------------------------------------------------------------------
#
# On fresh `ToolRegistry` instances, like everything else about the container
# here: a refusal leaves nothing behind, but a test needs the accepted case
# beside it to mean anything, and that one would leak into the live registry.


def _tool_registry():
    """A tool-tier registry holding one shipped entry, already sealed."""
    registry = ToolRegistry("tool")
    registry.register(_entry("incumbent"))
    registry.seal_builtins()
    return registry


def _late(name="late", **attributes):
    return type(f"Late_{name}", (), {"name": name, **attributes})


def test_a_shipped_tool_needs_no_class_tip_and_the_nineteen_carry_none():
    """Where a tip lives depends on the tier, and this pins both halves.

    The shipped nineteen are described by the panel's own written row table,
    next to the rest of that panel's prose, so their classes say nothing.
    That is why the check below is on the addon tier alone rather than on
    every registration: applied uniformly it would refuse this program's
    own tools.
    """
    registry = ToolRegistry("tool")
    registry.register(_entry("shipped"))
    assert registry.builtin_names() == ("shipped",)

    for name, cls in TOOL_CLASSES.items():
        assert cls.status_tip == "", name


def test_a_tool_filed_after_the_seal_is_refused_without_a_status_tip():
    """The refusal the panel's convention rests on: a generated row has
    nowhere else to get a tip from, and a button that cannot say what it does
    is the defect that convention exists to prevent."""
    registry = _tool_registry()
    with pytest.raises(IncompleteToolError, match="status_tip"):
        registry.register(_late(title="Late", status_tip=""))

    assert registry.addon_names() == ()
    assert registry.get("late") is None


def test_a_tool_filed_after_the_seal_is_refused_without_a_title():
    """The row's label, which has exactly the same problem and would fail
    later and worse: a missing tip is a silent button, a missing title is an
    `AttributeError` while the panel is being built, so before any window
    exists."""
    registry = _tool_registry()
    with pytest.raises(IncompleteToolError, match="title"):
        registry.register(_late(title="", status_tip="Does a thing."))


def test_a_tool_that_declares_neither_is_refused_rather_than_raising():
    """A bare class carrying only a name is the likeliest first attempt at an
    addon, and it must come back as a refusal naming what is missing, not as
    an `AttributeError` from somewhere else."""
    registry = _tool_registry()
    with pytest.raises(IncompleteToolError) as raised:
        registry.register(_late())

    assert "title" in str(raised.value)
    assert "status_tip" in str(raised.value)


def test_a_tip_of_spaces_is_no_tip():
    """Whitespace passes a truthiness check and renders as an empty tooltip,
    which is the state the refusal is about rather than a clever edge case."""
    registry = _tool_registry()
    with pytest.raises(IncompleteToolError, match="status_tip"):
        registry.register(_late(title="Late", status_tip="   "))


def test_a_complete_tool_is_accepted_after_the_seal():
    """The other direction, without which the four above pass on a registry
    that refuses everything."""
    registry = _tool_registry()
    registry.register(_late(title="Late", status_tip="Does a thing."))

    assert registry.addon_names() == ("late",)


def test_a_shadowed_name_is_still_refused_first_and_foremost():
    """The contract check is added beside the shadow refusal, not in front of
    it: a complete tool claiming a shipped name is the dangerous case, since
    several call sites name a tool as a literal string."""
    registry = _tool_registry()
    with pytest.raises(ShadowedNameError):
        registry.register(_late(name="incumbent", title="L", status_tip="Thing."))


@pytest.mark.parametrize("name", ["size-increase", "size-decrease"])
def test_a_late_tool_may_not_take_a_tool_size_commands_name(name):
    """Its generated `tool-<name>` keybind row would repeat the fixed Increase
    or Decrease Tool Size row's id. Written out rather than read from the
    keybind table, so the table losing a row cannot quietly pass this."""
    registry = _tool_registry()
    with pytest.raises(ShadowedNameError, match=f"tool-{name}"):
        registry.register(_late(name=name, title="Late", status_tip="Thing."))

    assert registry.addon_names() == ()


# ----------------------------------------------------------------------
# Option identity
# ----------------------------------------------------------------------


def test_the_option_schema_is_re_exported_rather_than_copied():
    """A second `IntOption` would compare unequal to the first, and every
    schema check in the options strip would quietly start answering a
    different question."""
    assert tools_base.IntOption is IntOption
    assert tools_base.ChoiceOption is ChoiceOption
    assert tools_base.IndexOption is IndexOption
    assert tools_base.ColourOption is ColourOption
    assert tools_base.BoolOption is BoolOption
    assert tools_base.OptionState is OptionState
    assert tools_base.ToolOption is Option
