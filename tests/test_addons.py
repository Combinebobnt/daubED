"""The addon loader: discovery, consent, rollback, and what Diagnostics says.

**Nothing here skips.** Every test builds the addon directory it needs out of
`tmp_path` and points the loader at it with `monkeypatch.setenv`, so there is
no environment in which these are inert. Building what a test needs, rather
than skipping when it is absent, is the same arrangement the corpus tests use
with their generated corpus. A `skipif` on a missing directory here would
raise the suite's skip count, which is a deliberate invariant of exactly 1,
and it would do so while looking like ordinary caution.

The `addon_dir` fixture's teardown is **mandatory rather than tidy**. An addon
that registers a stub leaves it in the live tool registry, a loaded addon
leaves a module in `sys.modules`, and a load leaves a report that
`diagnostics_text` reads for the rest of the session: all three surface in
some unrelated module, and under the randomised order this suite runs in that
is a failure nobody can reproduce from the report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from daubed import addons
from daubed.hooks import WINDOW_HOOKS
from daubed.ops import OPERATION_REGISTRY
from daubed.tools import TOOL_REGISTRY
from daubed.ui import diagnostics
from tests.platform_env import DATA_VAR, HOME_VAR, under_tilde


@pytest.fixture
def addon_dir(tmp_path, monkeypatch):
    """An empty addon directory, already pointed at by the environment."""
    root = tmp_path / "addons"
    root.mkdir()
    monkeypatch.setenv(addons.ENV_ADDON_PATH, str(root))
    monkeypatch.delenv(addons.ENV_NO_ADDONS, raising=False)
    yield root
    TOOL_REGISTRY.reset_addons()
    OPERATION_REGISTRY.reset_addons()
    WINDOW_HOOKS.reset_addons()
    addons.clear_last_report()
    for name in [n for n in sys.modules if n.startswith(addons.MODULE_PREFIX)]:
        del sys.modules[name]


class Asker:
    """Stands in for the consent dialog and remembers being asked.

    The call list is what lets "this must not ask again" be an assertion
    rather than "nothing blew up".
    """

    def __init__(self, answer=True):
        self.answer = answer
        self.calls = []

    def __call__(self, path, digest):
        self.calls.append((Path(path).name, digest))
        return self.answer

    @property
    def names(self):
        return [name for name, _ in self.calls]


def allow(path, digest):
    return True


def registers(name: str) -> str:
    """Source for an addon that files one stub entry in the tool registry.

    The stub carries a title and a status tip because the tool tier refuses a
    post-seal registration without them: a generated panel row is built from
    those two and has no way to ask for them later. It is a bare type rather
    than a `Tool` subclass, since the registry inspects nothing else.
    """
    return (
        "from daubed.tools import TOOL_REGISTRY\n"
        "TOOL_REGISTRY.register(type('Stub', (), {"
        f"'name': {name!r}, 'title': 'Stub', 'status_tip': 'A stub tool.'"
        "}))\n"
    )


def write(root: Path, name: str, body: str) -> Path:
    path = root / name
    path.write_text(body)
    return path


def json_stub(name: str = "stub_json", **overrides) -> str:
    """Source for a `.json` addon unit describing one LUT operation.

    `kind: lut` with a two-point negation curve is the simplest complete
    shape: no interpreter involved, so a test using this is exercising the
    loader's data-unit branch, not `json_op`'s own parsing (that is
    `test_json_op.py`'s job).
    """
    data = {
        "name": name,
        "title": "Stub JSON",
        "status_tip": "A stub JSON operation.",
        "kind": "lut",
        "points": [[0, 255], [255, 0]],
    }
    data.update(overrides)
    return json.dumps(data)


def load(**kwargs):
    kwargs.setdefault("ask", allow)
    kwargs.setdefault("confirmed", set())
    kwargs.setdefault("operation_registry", OPERATION_REGISTRY)
    return addons.load_addons([TOOL_REGISTRY, OPERATION_REGISTRY], **kwargs)


# ----------------------------------------------------------------------
# Discovery
# ----------------------------------------------------------------------


def test_the_loader_creates_nothing(tmp_path, monkeypatch):
    """A directory conjured at startup is a claim that something uses it."""
    root = tmp_path / "never-made"
    monkeypatch.setenv(addons.ENV_ADDON_PATH, str(root))
    monkeypatch.delenv(addons.ENV_NO_ADDONS, raising=False)
    try:
        report = load()
        assert not root.exists()
        assert report.records == ()
        assert report.root == str(root)
    finally:
        addons.clear_last_report()


def test_the_addon_path_replaces_the_default_root_rather_than_adding_to_it(tmp_path):
    """A test pointing at its own directory must not also pick up whatever the
    person running it has installed."""
    default = addons.addon_root({})
    assert default.name == "addons"
    assert default.parent == Path(addons.__file__).resolve().parent.parent

    chosen = addons.addon_root({addons.ENV_ADDON_PATH: str(tmp_path)})
    assert chosen == tmp_path


def test_a_frozen_build_looks_in_the_per_user_data_directory(monkeypatch, tmp_path):
    """Nothing inside a frozen bundle is writable, so "beside the package"
    would be a directory the user cannot put a file in. This is the assertion
    the frozen build's own self-check mirrors."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    root = addons.addon_root({DATA_VAR: str(tmp_path)})
    assert root == tmp_path / "daubED" / "addons"
    assert not root.exists()


def test_the_addon_path_still_beats_the_frozen_default(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    chosen = addons.addon_root(
        {addons.ENV_ADDON_PATH: str(tmp_path), DATA_VAR: "/nowhere"}
    )
    assert chosen == tmp_path


def test_a_source_run_is_unaffected_by_the_data_directory(tmp_path):
    """`XDG_DATA_HOME` is set on most desktops (`LOCALAPPDATA` on every
    Windows one), so the source-tree branch has to ignore it rather than merely
    not consult it by accident."""
    root = addons.addon_root({DATA_VAR: str(tmp_path)})
    assert root == Path(addons.__file__).resolve().parent.parent / "addons"


@pytest.mark.parametrize(
    "platform, environ, expected",
    [
        ("linux", {"XDG_DATA_HOME": "/xdg"}, Path("/xdg/daubED")),
        ("linux", {}, Path.home() / ".local/share/daubED"),
        ("win32", {"LOCALAPPDATA": "/local"}, Path("/local/daubED")),
        ("win32", {}, Path.home() / "AppData/Local/daubED"),
        ("darwin", {"XDG_DATA_HOME": "/xdg"}, Path.home() / "Library/Application Support/daubED"),
    ],
)
def test_each_platforms_data_directory(monkeypatch, platform, environ, expected):
    """Parametrised over `sys.platform` rather than skipped off it: two of the
    three branches would otherwise never run anywhere this suite is run, and a
    skip here would also raise the full gate's skip count, which is a
    deliberate invariant of exactly 1."""
    monkeypatch.setattr(sys, "platform", platform)
    assert addons.user_data_dir(environ) == expected


def test_units_load_in_sorted_name_order(addon_dir):
    write(addon_dir, "zulu.py", registers("stub_zulu"))
    write(addon_dir, "alpha.py", registers("stub_alpha"))
    write(addon_dir, "mike.py", registers("stub_mike"))

    report = load()

    assert report.names() == ("alpha.py", "mike.py", "zulu.py")
    assert TOOL_REGISTRY.addon_names() == ("stub_alpha", "stub_mike", "stub_zulu")


def test_dot_and_underscore_prefixed_names_are_skipped(addon_dir):
    write(addon_dir, ".hidden.py", registers("stub_hidden"))
    write(addon_dir, "_parked.py", registers("stub_parked"))
    write(addon_dir, "live.py", registers("stub_live"))

    report = load()

    assert report.names() == ("live.py",)
    assert TOOL_REGISTRY.addon_names() == ("stub_live",)


def test_a_file_that_is_not_python_is_not_an_addon(addon_dir):
    write(addon_dir, "notes.txt", "not code")
    assert load().records == ()


def test_a_directory_package_loads_and_can_import_its_own_submodules(addon_dir):
    package = addon_dir / "kit"
    package.mkdir()
    write(package, "helper.py", "NAME = 'stub_from_helper'\n")
    write(
        package,
        "__init__.py",
        "from . import helper\n"
        "from daubed.tools import TOOL_REGISTRY\n"
        "TOOL_REGISTRY.register(type('Stub', (), {\n"
        "    'name': helper.NAME,\n"
        "    'title': 'Stub',\n"
        "    'status_tip': 'A stub tool.',\n"
        "}))\n",
    )

    report = load()

    assert report.names() == ("kit",)
    assert report.failed == ()
    assert TOOL_REGISTRY.addon_names() == ("stub_from_helper",)


def test_a_directory_without_an_init_is_not_an_addon(addon_dir):
    plain = addon_dir / "assets"
    plain.mkdir()
    write(plain, "thing.py", registers("stub_never"))

    assert load().records == ()
    assert TOOL_REGISTRY.addon_names() == ()


# ----------------------------------------------------------------------
# The kill switch
# ----------------------------------------------------------------------


def test_the_environment_kill_switch_skips_discovery(addon_dir, monkeypatch):
    write(addon_dir, "live.py", registers("stub_live"))
    monkeypatch.setenv(addons.ENV_NO_ADDONS, "1")

    report = load()

    assert report.disabled_by == addons.ENV_NO_ADDONS
    assert report.records == ()
    assert TOOL_REGISTRY.addon_names() == ()


def test_the_command_line_kill_switch_skips_discovery(addon_dir):
    write(addon_dir, "live.py", registers("stub_live"))

    report = load(argv=["daubed", "--no-addons", "picture.png"])

    assert report.disabled_by == addons.NO_ADDONS_FLAG
    assert TOOL_REGISTRY.addon_names() == ()


def test_an_unset_kill_switch_leaves_addons_on(addon_dir, monkeypatch):
    """`DAUBED_NO_ADDONS=0` is someone turning it off, not on."""
    monkeypatch.setenv(addons.ENV_NO_ADDONS, "0")
    write(addon_dir, "live.py", registers("stub_live"))

    assert load().names() == ("live.py",)


# ----------------------------------------------------------------------
# Control 1: a failing addon's own message reaches Diagnostics
# ----------------------------------------------------------------------


def test_a_failing_addons_message_reaches_the_diagnostics_text(addon_dir):
    """The strong form: the exception's *text*, not the word "failed".

    A report that named only the file and its status would be green against
    any weaker assertion while telling the person reading a bug report
    nothing they could act on.
    """
    write(addon_dir, "broken.py", "raise RuntimeError('kaboom-marker-9134')\n")

    report = load()

    assert [record.name for record in report.failed] == ["broken.py"]
    text = diagnostics.diagnostics_text("0.0.0")
    assert "kaboom-marker-9134" in text
    assert "broken.py" in text


def test_a_json_units_non_string_category_is_listed_as_failed_with_the_reason(
    addon_dir,
):
    """Refused rather than coerced to a label, and the refusal is what the
    person reading Diagnostics sees, not merely a count."""
    write(addon_dir, "stub.json", json_stub("stub_json", category=5))

    load()

    lines = diagnostics.diagnostics_text("0.0.0").splitlines()
    failed = [line for line in lines if line.startswith("Addon: stub.json (failed)")]
    assert len(failed) == 1
    assert "'category' must be a string" in failed[0]
    assert OPERATION_REGISTRY.addon_names() == ()


def test_a_failing_addon_does_not_stop_the_ones_after_it(addon_dir):
    write(addon_dir, "a_broken.py", "raise RuntimeError('kaboom-marker-9134')\n")
    write(addon_dir, "b_fine.py", registers("stub_fine"))

    report = load()

    assert [record.name for record in report.loaded] == ["b_fine.py"]
    assert TOOL_REGISTRY.addon_names() == ("stub_fine",)


def test_an_addon_that_exits_at_import_is_caught_like_any_other_failure(addon_dir):
    """`SystemExit` is not an `Exception`, so a loader catching only the
    latter lets a stray `sys.exit()` in someone's debugging leftovers take
    the whole program down before the window exists."""
    write(addon_dir, "a_quitter.py", "import sys\nsys.exit(3)\n")
    write(addon_dir, "b_fine.py", registers("stub_fine"))

    report = load()

    assert [record.name for record in report.failed] == ["a_quitter.py"]
    assert "SystemExit" in report.failed[0].message
    assert TOOL_REGISTRY.addon_names() == ("stub_fine",)


def test_a_keyboard_interrupt_is_not_swallowed(addon_dir):
    """The one thing that must travel: it means the person at the keyboard
    asked for the process to stop."""
    write(addon_dir, "impatient.py", "raise KeyboardInterrupt\n")

    with pytest.raises(KeyboardInterrupt):
        load()


# ----------------------------------------------------------------------
# Control 2: rollback of a partial registration
# ----------------------------------------------------------------------


def test_a_partial_registration_is_rolled_back(addon_dir):
    write(
        addon_dir,
        "half.py",
        registers("stub_half") + "raise RuntimeError('too late')\n",
    )

    report = load()

    assert [record.name for record in report.failed] == ["half.py"]
    assert TOOL_REGISTRY.addon_names() == ()
    assert TOOL_REGISTRY.get("stub_half") is None


def test_a_rollback_keeps_what_an_earlier_addon_registered(addon_dir):
    """The other direction, and the one a plausible wrong fix gets wrong:
    unwinding the whole addon tier instead of this addon's own share of it
    passes the test above while deleting a working addon's tools."""
    write(addon_dir, "a_good.py", registers("stub_good"))
    write(
        addon_dir,
        "b_half.py",
        registers("stub_half") + "raise RuntimeError('too late')\n",
    )

    load()

    assert TOOL_REGISTRY.addon_names() == ("stub_good",)


def test_an_addon_shadowing_an_earlier_ones_name_rolls_back_only_its_own(addon_dir):
    """Shadowing is not a special case in the loader: the refusal travels the
    same path as any other import-time failure, and unwinds the same way."""
    write(addon_dir, "a_first.py", registers("stub_shared"))
    write(
        addon_dir,
        "b_second.py",
        registers("stub_second") + registers("stub_shared"),
    )

    report = load()

    assert [record.name for record in report.failed] == ["b_second.py"]
    assert "stub_shared" in report.failed[0].message
    assert TOOL_REGISTRY.addon_names() == ("stub_shared",)


def test_an_addon_registering_a_tool_with_no_tip_fails_like_any_other(addon_dir):
    """A tool the panel could not describe is refused where the addon can be
    named for it.

    The refusal happens inside `exec_module`, so it arrives here as an
    ordinary failed load: the addon is rolled back, the ones around it are
    untouched, and Diagnostics carries a message saying what was missing
    rather than the user meeting a blank button with no explanation anywhere.
    """
    write(addon_dir, "a_good.py", registers("stub_good"))
    write(
        addon_dir,
        "b_tipless.py",
        "from daubed.tools import TOOL_REGISTRY\n"
        "TOOL_REGISTRY.register(type('Stub', (), {"
        "'name': 'stub_tipless', 'title': 'Tipless'}))\n",
    )

    report = load()

    assert [record.name for record in report.failed] == ["b_tipless.py"]
    assert "status_tip" in report.failed[0].message
    assert TOOL_REGISTRY.addon_names() == ("stub_good",)


def test_an_addon_tool_named_like_a_tool_size_command_fails_with_the_reason(
    addon_dir,
):
    """`size-increase` would give the tool the keybind id the fixed Increase
    Tool Size row already holds, so the addon fails where it can be named for
    it rather than leaving one of the two commands unbindable."""
    write(addon_dir, "a_good.py", registers("stub_good"))
    write(addon_dir, "b_size.py", registers("size-increase"))

    report = load()

    assert [record.name for record in report.failed] == ["b_size.py"]
    assert "tool-size-increase" in report.failed[0].message
    assert TOOL_REGISTRY.addon_names() == ("stub_good",)


def test_a_failed_addon_leaves_nothing_importable_behind(addon_dir):
    write(addon_dir, "half.py", "raise RuntimeError('too late')\n")

    load()

    assert addons.MODULE_PREFIX + "half" not in sys.modules


# ----------------------------------------------------------------------
# Control 3: sys.path
# ----------------------------------------------------------------------


def test_sys_path_is_byte_identical_across_a_load(addon_dir):
    write(addon_dir, "alpha.py", registers("stub_alpha"))
    write(addon_dir, "beta.py", registers("stub_beta"))
    before = list(sys.path)

    load()

    assert sys.path == before


def test_sys_path_is_untouched_while_an_addon_is_executing(addon_dir, tmp_path):
    """The direction the before-and-after comparison cannot see.

    An insert-then-remove pair around `exec_module` restores `sys.path`
    exactly, so it passes that comparison while changing how every import an
    addon makes resolves, which is the difference between an addon that works
    here and the same addon failing on a machine whose directory holds a
    module of the same name.
    """
    probe = tmp_path / "sys-path-probe.json"
    write(
        addon_dir,
        "nosy.py",
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(probe)!r}).write_text(json.dumps(sys.path))\n",
    )
    before = list(sys.path)

    load()

    assert json.loads(probe.read_text()) == before


# ----------------------------------------------------------------------
# Control 4: consent, keyed on path *and* content
# ----------------------------------------------------------------------


def test_an_addon_is_asked_about_before_it_runs(addon_dir):
    write(addon_dir, "live.py", registers("stub_live"))
    asker = Asker(answer=True)

    report = load(ask=asker)

    assert asker.names == ["live.py"]
    assert [record.name for record in report.loaded] == ["live.py"]


def test_a_declined_addon_does_not_run_and_reports_as_declined(addon_dir):
    """Declined is a different answer from failed, and Diagnostics says so:
    one is the user's decision and the other is a defect in the addon."""
    write(addon_dir, "live.py", registers("stub_live"))
    asker = Asker(answer=False)

    report = load(ask=asker)

    assert [record.name for record in report.declined] == ["live.py"]
    assert report.failed == ()
    assert TOOL_REGISTRY.addon_names() == ()
    assert "live.py (declined)" in diagnostics.diagnostics_text("0.0.0")


def test_with_no_way_to_ask_nothing_runs(addon_dir):
    """A caller that cannot put the question cannot answer it either."""
    write(addon_dir, "live.py", registers("stub_live"))

    report = addons.load_addons([TOOL_REGISTRY], confirmed=set())

    assert [record.name for record in report.declined] == ["live.py"]
    assert TOOL_REGISTRY.addon_names() == ()


def test_an_addon_whose_content_changed_is_asked_about_again(addon_dir):
    """Keying the stored agreement on the path alone would confirm a file
    once and then run whatever that path later contains."""
    path = write(addon_dir, "live.py", registers("stub_live"))
    confirmed = set()
    first = Asker(answer=True)
    load(ask=first, confirmed=confirmed)
    TOOL_REGISTRY.reset_addons()

    path.write_text(registers("stub_changed"))
    second = Asker(answer=True)
    load(ask=second, confirmed=confirmed)

    assert first.names == ["live.py"]
    assert second.names == ["live.py"]


def test_an_unchanged_addon_is_not_asked_about_twice(addon_dir):
    """The direction the re-prompt test cannot see: a loader that never
    stores an accepted pair, or never consults the stored set, re-asks on
    every launch and passes that test perfectly."""
    write(addon_dir, "live.py", registers("stub_live"))
    confirmed = set()
    first = Asker(answer=True)
    load(ask=first, confirmed=confirmed)
    TOOL_REGISTRY.reset_addons()

    second = Asker(answer=True)
    report = load(ask=second, confirmed=confirmed)

    assert first.names == ["live.py"]
    assert second.names == []
    assert [record.name for record in report.loaded] == ["live.py"]


def test_the_same_content_at_another_path_is_asked_about_again(addon_dir):
    """The third direction: keying on the digest alone lets content agreed to
    in one place run silently from another, which is the arrangement that
    makes a copied file no longer a decision the user gets to make."""
    body = registers("stub_first")
    write(addon_dir, "first.py", body)
    confirmed = set()
    load(ask=Asker(answer=True), confirmed=confirmed)
    TOOL_REGISTRY.reset_addons()

    (addon_dir / "first.py").unlink()
    write(addon_dir, "second.py", body)
    asker = Asker(answer=True)
    load(ask=asker, confirmed=confirmed)

    assert asker.names == ["second.py"]


def test_a_declined_addon_is_asked_about_again_next_time(addon_dir):
    """Declining is not a stored answer: nothing is remembered, so the file
    is asked about again rather than quietly never offered."""
    write(addon_dir, "live.py", registers("stub_live"))
    confirmed = set()
    load(ask=Asker(answer=False), confirmed=confirmed)

    second = Asker(answer=True)
    load(ask=second, confirmed=confirmed)

    assert second.names == ["live.py"]
    assert len(confirmed) == 1


def test_a_packages_digest_covers_every_python_file_beneath_it(addon_dir):
    """A package is only as agreed-to as its least-recently-read file."""
    package = addon_dir / "kit"
    package.mkdir()
    write(package, "helper.py", "NAME = 'stub_from_helper'\n")
    write(
        package,
        "__init__.py",
        "from . import helper\n"
        "from daubed.tools import TOOL_REGISTRY\n"
        "TOOL_REGISTRY.register(type('Stub', (), {\n"
        "    'name': helper.NAME,\n"
        "    'title': 'Stub',\n"
        "    'status_tip': 'A stub tool.',\n"
        "}))\n",
    )
    before = addons.content_digest(package)

    write(package, "helper.py", "NAME = 'stub_something_else'\n")

    assert addons.content_digest(package) != before


# ----------------------------------------------------------------------
# The data-only (.json) unit shape
# ----------------------------------------------------------------------
#
# No consent, no digest, no sys.modules entry, no sys.path involvement:
# nothing here executes. `json_op`'s own parsing correctness (LUT curves,
# expressions, the two positive controls) lives in `test_json_op.py`; these
# are about the loader's seam, the same split `registers()`'s tests above
# keep for the `.py` shape.


def test_a_json_unit_is_discovered_and_registered_into_the_operation_registry(
    addon_dir,
):
    write(addon_dir, "stub.json", json_stub("stub_json"))

    report = load()

    assert [record.name for record in report.loaded] == ["stub.json"]
    assert OPERATION_REGISTRY.addon_names() == ("stub_json",)


def test_a_json_unit_is_never_asked_for_consent(addon_dir):
    write(addon_dir, "stub.json", json_stub("stub_json"))
    asker = Asker(answer=True)

    load(ask=asker)

    assert asker.calls == []


def test_a_json_unit_does_not_populate_the_confirmed_set(addon_dir):
    """The direction the re-prompt tests above exist to catch for a code
    addon does not apply here: nothing executes, so nothing is remembered
    either."""
    write(addon_dir, "stub.json", json_stub("stub_json"))
    confirmed: set = set()

    load(confirmed=confirmed)

    assert confirmed == set()


def test_json_and_python_units_interleave_in_one_sorted_order(addon_dir):
    write(addon_dir, "a_json.json", json_stub("stub_a"))
    write(addon_dir, "b_python.py", registers("stub_b"))

    report = load()

    assert report.names() == ("a_json.json", "b_python.py")


def test_a_json_units_parse_failure_reaches_diagnostics(addon_dir):
    write(addon_dir, "broken.json", "{not valid json")

    report = load()

    assert [record.name for record in report.failed] == ["broken.json"]
    text = diagnostics.diagnostics_text("0.0.0")
    assert "broken.json" in text
    assert "invalid JSON" in text


def test_a_json_units_parse_failure_does_not_stop_units_after_it(addon_dir):
    write(addon_dir, "a_broken.json", "{not valid json")
    write(addon_dir, "b_fine.json", json_stub("stub_fine"))

    report = load()

    assert [record.name for record in report.loaded] == ["b_fine.json"]
    assert OPERATION_REGISTRY.addon_names() == ("stub_fine",)


def test_a_json_unit_shadowing_a_builtin_operation_fails_and_registers_nothing(
    addon_dir,
):
    write(addon_dir, "shadow.json", json_stub("invert"))

    report = load()

    assert [record.name for record in report.failed] == ["shadow.json"]
    assert "invert" in report.failed[0].message
    assert OPERATION_REGISTRY.addon_names() == ()


def test_a_json_unit_with_no_operation_registry_configured_fails_clearly(addon_dir):
    """`operation_registry` left as None is a caller error, not something to
    skip silently: a `.json` unit found with nowhere to register comes back
    as a named failure."""
    write(addon_dir, "stub.json", json_stub("stub_json"))

    report = addons.load_addons([TOOL_REGISTRY], ask=allow, confirmed=set())

    assert [record.name for record in report.failed] == ["stub.json"]
    assert "operation registry" in report.failed[0].message
    assert OPERATION_REGISTRY.addon_names() == ()


def test_a_json_units_incomplete_data_fails_like_any_other(addon_dir):
    write(addon_dir, "incomplete.json", json.dumps({"name": "stub_incomplete"}))

    report = load()

    assert [record.name for record in report.failed] == ["incomplete.json"]
    assert OPERATION_REGISTRY.addon_names() == ()


def test_a_json_unit_does_not_touch_sys_path(addon_dir):
    write(addon_dir, "stub.json", json_stub("stub_json"))
    before = list(sys.path)

    load()

    assert sys.path == before


# ----------------------------------------------------------------------
# Addon icons: a refused icon fails the addon, never the menus
# ----------------------------------------------------------------------


def registers_operation(name: str, icon_expression: str) -> str:
    """Source for a `.py` addon filing one operation whose `icon` is the
    Python expression given, evaluated inside the addon module."""
    return (
        "from pathlib import Path\n"
        "from daubed.ops import ADDON_ICON_PREFIX, OPERATION_REGISTRY, Operation\n"
        "class Stub(Operation):\n"
        f"    name = {name!r}\n"
        "    title = 'Stub Py'\n"
        "    status_tip = 'A stub Python operation.'\n"
        "    menu = 'adjustments'\n"
        f"    icon = {icon_expression}\n"
        "    def apply(self, document, values):\n"
        "        return False\n"
        "OPERATION_REGISTRY.register(Stub)\n"
    )


def test_a_json_unit_with_a_png_beside_it_loads_wearing_it(addon_dir, write_png_icon):
    path = write_png_icon("addons/mine.png")
    write(addon_dir, "stub.json", json_stub("stub_json", icon="mine.png"))

    report = load()

    assert [record.name for record in report.loaded] == ["stub.json"]
    assert OPERATION_REGISTRY.entries()["stub_json"].icon == f"addon:{path.resolve()}"


def test_a_json_unit_whose_icon_file_is_missing_fails_and_registers_nothing(addon_dir):
    write(addon_dir, "stub.json", json_stub("stub_json", icon="absent.png"))

    report = load()

    assert [record.name for record in report.failed] == ["stub.json"]
    assert "'icon'" in report.failed[0].message
    assert OPERATION_REGISTRY.addon_names() == ()


def test_a_missing_icon_file_is_named_in_diagnostics_beside_the_key(addon_dir):
    """Help > Diagnostics is where a user finds out why the addon vanished,
    so its line has to name both the key and the file it could not find."""
    write(addon_dir, "stub.json", json_stub("stub_json", icon="absent.png"))

    load()

    lines = diagnostics.diagnostics_text("0.0.0").splitlines()
    failed = [line for line in lines if line.startswith("Addon: stub.json (failed)")]
    assert len(failed) == 1
    assert "'icon'" in failed[0]
    assert "absent.png" in failed[0]


def test_a_json_unit_naming_an_unknown_icon_fails_and_registers_nothing(addon_dir):
    write(addon_dir, "stub.json", json_stub("stub_json", icon="file-opne"))

    report = load()

    assert [record.name for record in report.failed] == ["stub.json"]
    assert "not a known icon name" in report.failed[0].message
    assert OPERATION_REGISTRY.addon_names() == ()


def test_a_python_unit_whose_icon_file_is_missing_fails_and_registers_nothing(addon_dir):
    source = registers_operation(
        "stub_py", "ADDON_ICON_PREFIX + str(Path(__file__).with_name('absent.png'))"
    )
    write(addon_dir, "stub.py", source)

    report = load()

    assert [record.name for record in report.failed] == ["stub.py"]
    assert "does not exist" in report.failed[0].message
    assert OPERATION_REGISTRY.addon_names() == ()


def test_a_python_unit_with_a_png_beside_it_wears_it_in_the_menu(
    addon_dir, write_png_icon, qapp
):
    """The whole route: an addon's own file, registered, then a real window's
    menu row built from it."""
    from daubed.ui.main_window import MainWindow

    write_png_icon("addons/mine.png")
    source = registers_operation(
        "stub_py", "ADDON_ICON_PREFIX + str(Path(__file__).with_name('mine.png'))"
    )
    write(addon_dir, "stub.py", source)

    report = load()
    assert [record.name for record in report.loaded] == ["stub.py"]
    win = MainWindow()
    try:
        image = win._operation_actions["stub_py"].icon().pixmap(16, 16).toImage()
        assert image.pixelColor(8, 8).getRgb() == (0x80, 0x40, 0x20, 0xFF)
    finally:
        win.close()
        win.deleteLater()


def test_diagnostics_scrubs_the_home_path_from_a_json_failures_report(
    addon_dir, tmp_path, monkeypatch
):
    """A `.json` failure carries no traceback frame naming its own file (it
    is data being read, not code being executed), so the leak this asserts
    against is the search root, not the addon's own path. Checked against
    the scrubbed `~/addons` as well as the negative, the same way the `.py` version of
    this test is, so a scrub function that stopped replacing anything would
    not pass this vacuously.
    """
    write(addon_dir, "broken.json", "{not valid json")
    load()

    monkeypatch.setenv(HOME_VAR, str(tmp_path))
    text = diagnostics.diagnostics_text("0.0.0")

    assert "broken.json" in text
    assert str(tmp_path) not in text
    assert under_tilde("addons") in text


# ----------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------


def test_diagnostics_counts_each_outcome(addon_dir):
    write(addon_dir, "a_good.py", registers("stub_good"))
    write(addon_dir, "b_broken.py", "raise RuntimeError('kaboom-marker-9134')\n")
    write(addon_dir, "c_declined.py", registers("stub_declined"))

    def ask(path, digest):
        return Path(path).name != "c_declined.py"

    load(ask=ask)
    text = diagnostics.diagnostics_text("0.0.0")

    assert "Addons: 1 loaded, 1 declined, 1 failed" in text
    assert "Addon: a_good.py (loaded)" in text
    assert "Addon: c_declined.py (declined)" in text


def test_diagnostics_says_when_addons_were_switched_off(addon_dir):
    load(argv=["daubed", "--no-addons"])

    assert "Addons: disabled (--no-addons)" in diagnostics.diagnostics_text("0.0.0")


def test_diagnostics_says_when_the_loader_has_not_run():
    """A section that vanishes when there is nothing to say is
    indistinguishable from a build too old to have one."""
    addons.clear_last_report()

    assert "Addons: not loaded" in diagnostics.diagnostics_text("0.0.0")


def test_diagnostics_scrubs_the_home_path_from_the_addon_section(
    addon_dir, tmp_path, monkeypatch
):
    """Both the search root and every traceback frame of a failing addon sit
    under the home directory, which is the one thing this dialog promises not
    to carry into a bug report."""
    write(addon_dir, "broken.py", "raise RuntimeError('kaboom-marker-9134')\n")
    load()

    monkeypatch.setenv(HOME_VAR, str(tmp_path))
    assert Path.home() == tmp_path
    text = diagnostics.diagnostics_text("0.0.0")

    assert "kaboom-marker-9134" in text
    assert str(tmp_path) not in text
    assert under_tilde("addons") in text


def test_a_failing_addons_traceback_names_the_line_that_raised(addon_dir):
    write(
        addon_dir,
        "broken.py",
        "def boom():\n    raise RuntimeError('kaboom-marker-9134')\n\n\nboom()\n",
    )

    load()
    text = diagnostics.diagnostics_text("0.0.0")

    assert "in boom" in text
    assert "Traceback (most recent call last)" in text
