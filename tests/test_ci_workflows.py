"""The hosted workflows under `.github/`, checked for what no local run can
show. Nothing here executes a workflow; these are the mistakes that would
otherwise surface only on a hosted runner, or not surface at all: a token
with more rights than a job needs, a step naming a script that was renamed,
an action from outside GitHub, an expression pasted into a shell line.

PyYAML reads YAML 1.1, where the bare key `on` is the boolean true, so a
workflow's triggers are looked up under either."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
GITHUB = ROOT / ".github"
WORKFLOWS = sorted((GITHUB / "workflows").glob("*.yml"))
ACTIONS = sorted((GITHUB / "actions").glob("*/action.yml"))

_OWN_ACTION_RE = re.compile(r"^actions/[a-z][a-z0-9-]*@v[0-9]+$")
#: Repository paths a shell line can name: scripts and requirement files.
_REPO_PATH_RE = re.compile(
    r"(?<![\w./-])((?:tools|packaging)/[\w./-]+\.(?:py|sh|txt|spec)"
    r"|requirements[\w-]*\.txt|constraints\.txt)"
)


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    return workflow.get("on", workflow.get(True))


def _steps(path: Path) -> list[tuple[str, dict]]:
    """`(where, step)` for every step of a workflow or composite action."""
    document = _load(path)
    if "runs" in document:
        return [(_relative(path), step) for step in document["runs"]["steps"]]
    return [
        (f"{_relative(path)} job {name}", step)
        for name, job in document["jobs"].items()
        for step in job.get("steps", [])
    ]


def _all_steps() -> list[tuple[str, dict]]:
    return [found for path in WORKFLOWS + ACTIONS for found in _steps(path)]


def _strings(node: object) -> Iterator[str]:
    """Every string in a parsed document, keys included. Comments are gone by
    then, so prose about a thing never counts as the thing."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(key)
            yield from _strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _strings(item)


def test_the_tree_holds_the_workflows_and_actions_and_nothing_else():
    assert [path.name for path in WORKFLOWS] == [
        "bench.yml", "build-leg.yml", "build.yml", "test.yml",
    ]
    assert ACTIONS, "no composite action found"
    files = {path for path in GITHUB.rglob("*") if path.is_file()}
    assert files == set(WORKFLOWS + ACTIONS), "a file under .github/ that nothing here checks"


@pytest.mark.parametrize("path", WORKFLOWS + ACTIONS, ids=_relative)
def test_every_file_parses_to_a_mapping(path):
    assert isinstance(_load(path), dict)


@pytest.mark.parametrize("path", WORKFLOWS, ids=_relative)
def test_each_workflow_grants_read_only_by_default(path):
    """Without this line a workflow's token takes the repository's default,
    which the repository's settings may leave at read and write."""
    assert _load(path).get("permissions") == {"contents": "read"}


def test_only_the_release_job_asks_for_more_and_only_to_write_contents():
    raised = {
        (path.name, name): job["permissions"]
        for path in WORKFLOWS
        for name, job in _load(path)["jobs"].items()
        if "permissions" in job
    }
    assert raised == {("build.yml", "release"): {"contents": "write"}}


@pytest.mark.parametrize("path", WORKFLOWS + ACTIONS, ids=_relative)
def test_no_file_reads_a_secret(path):
    """The built-in token is the only credential any of this needs."""
    used = [text for text in _strings(_load(path)) if re.search(r"\bsecrets\b", text)]
    assert not used


@pytest.mark.parametrize("path", WORKFLOWS, ids=_relative)
def test_no_workflow_runs_a_forks_code_with_this_repositorys_token(path):
    assert "pull_request_target" not in _triggers(_load(path))


def test_the_test_workflow_runs_on_pull_requests_and_by_hand():
    triggers = _triggers(_load(GITHUB / "workflows" / "test.yml"))
    assert set(triggers) == {"pull_request", "workflow_dispatch"}


def test_every_action_used_is_local_or_githubs_own_at_a_major_tag():
    used = [(where, step["uses"]) for where, step in _all_steps() if "uses" in step]
    used += [
        (f"{_relative(path)} job {name}", job["uses"])
        for path in WORKFLOWS
        for name, job in _load(path)["jobs"].items()
        if "uses" in job
    ]
    assert used, "no `uses:` found, so this checked nothing"
    for where, target in used:
        if target.startswith("./"):
            local = ROOT / target
            found = local.is_file() or (local / "action.yml").is_file()
            assert found, f"{where} uses {target}, which is not in this tree"
        else:
            assert _OWN_ACTION_RE.match(target), f"{where} uses {target}"


def _declared_inputs(target: str) -> dict:
    """The inputs a local action or reusable workflow declares."""
    local = ROOT / target
    if local.is_file():
        return (_triggers(_load(local))["workflow_call"] or {}).get("inputs") or {}
    return _load(local / "action.yml").get("inputs") or {}


def test_every_local_action_and_workflow_is_passed_inputs_it_declares():
    """A name the callee does not declare, or a required one left out, stops
    the hosted run when it starts, before any step."""
    calls = [(where, step) for where, step in _all_steps() if "uses" in step]
    calls += [
        (f"{_relative(path)} job {name}", job)
        for path in WORKFLOWS
        for name, job in _load(path)["jobs"].items()
        if "uses" in job
    ]
    local = [(where, call) for where, call in calls if call["uses"].startswith("./")]
    assert any(call.get("with") for _, call in local), "no inputs passed, so this checked nothing"
    for where, call in local:
        declared = _declared_inputs(call["uses"])
        passed = set(call.get("with") or {})
        required = {
            name
            for name, spec in declared.items()
            if (spec or {}).get("required") and "default" not in (spec or {})
        }
        assert passed <= set(declared), f"{where} passes {sorted(passed - set(declared))}"
        assert required <= passed, f"{where} omits {sorted(required - passed)}"


@pytest.mark.parametrize("path", WORKFLOWS + ACTIONS, ids=_relative)
def test_every_input_a_file_reads_is_one_it_declares(path):
    document = _load(path)
    if "runs" in document:
        declared = set(document.get("inputs") or {})
    else:
        declared = {
            name
            for trigger in ("workflow_call", "workflow_dispatch")
            for name in ((_triggers(document).get(trigger) or {}).get("inputs") or {})
        }
    read = {name for text in _strings(document) for name in re.findall(r"\binputs\.([\w-]+)", text)}
    assert read <= declared, f"{_relative(path)} reads {sorted(read - declared)}"


def test_no_checkout_leaves_the_token_in_the_working_tree():
    """By default checkout writes the job's token into the clone's git
    configuration, where every later step, a test included, can read it."""
    checkouts = [
        (where, step)
        for where, step in _all_steps()
        if step.get("uses", "").startswith("actions/checkout@")
    ]
    assert checkouts
    for where, step in checkouts:
        assert (step.get("with") or {}).get("persist-credentials") is False, where


def test_the_token_reaches_only_the_steps_that_run_gh():
    """Set for the whole release job, the write token would also be in the
    environment of the Python steps, which have no use for it."""
    for path in WORKFLOWS:
        document = _load(path)
        scopes = [(f"{_relative(path)} top level", document)]
        scopes += [(f"{_relative(path)} job {name}", job) for name, job in document["jobs"].items()]
        for where, scope in scopes:
            wide = [text for text in _strings(scope.get("env") or {}) if "github.token" in text]
            assert not wide, where
    holding = [
        (where, step)
        for where, step in _all_steps()
        if any("github.token" in text for text in _strings(step.get("env") or {}))
    ]
    assert holding, "no step holds the token, so this checked nothing"
    for where, step in holding:
        assert re.match(r"\s*gh\s", step.get("run", "")), f"{where}: {step.get('name')}"


def test_a_failed_lint_does_not_keep_the_tests_from_running():
    """Both are steps of one action, and a step is skipped once an earlier
    one has failed unless it says otherwise: a style finding would hide every
    test result of the run."""
    steps = _load(GITHUB / "actions" / "suite" / "action.yml")["runs"]["steps"]
    lint = next(index for index, step in enumerate(steps) if "ruff" in step["run"])
    tests = next(index for index, step in enumerate(steps) if "pytest" in step["run"])
    assert lint < tests
    assert "cancelled()" in str(steps[tests].get("if", ""))


def test_lint_off_also_turns_off_the_suites_own_ruff_test():
    """tests/test_lint.py runs ruff inside the suite, so without this switch a
    bundle build passing lint 'false' would still be held back by a style
    finding. `x && '' || y` is always y in a workflow expression, since '' is
    falsy, so the expression must yield '1' on the left."""
    steps = _load(GITHUB / "actions" / "suite" / "action.yml")["runs"]["steps"]
    tests = next(step for step in steps if "pytest" in step["run"])
    switch = tests.get("env", {}).get("DAUBED_NO_LINT_TEST")
    assert switch == "${{ inputs.lint != 'true' && '1' || '' }}"


def test_every_script_and_requirement_file_a_step_names_exists():
    named = {
        (where, match)
        for where, step in _all_steps()
        for match in _REPO_PATH_RE.findall(step.get("run", ""))
    }
    paths = {path for _, path in named}
    # The scan itself is under test here: these are named today.
    assert {"tools/check_release_tag.py", "constraints.txt", "requirements-dev.txt"} <= paths
    missing = sorted((where, path) for where, path in named if not (ROOT / path).is_file())
    assert not missing


def test_no_expression_is_pasted_into_a_shell_line():
    """An expression is expanded into the script's text before the shell
    reads it, so a tag or branch name containing shell syntax would run.
    Values reach a script through `env:` instead."""
    pasted = [where for where, step in _all_steps() if "${{" in step.get("run", "")]
    assert not pasted


def test_every_run_step_of_a_composite_action_names_its_shell():
    """A workflow step has a default shell; a composite action's does not,
    and the hosted runner rejects the whole action over one that omits it."""
    bare = [
        (_relative(path), step.get("name"))
        for path in ACTIONS
        for _, step in _steps(path)
        if "run" in step and "shell" not in step
    ]
    assert not bare


def test_the_release_is_a_draft_and_only_ever_made_from_a_tag():
    build = _load(GITHUB / "workflows" / "build.yml")
    assert _triggers(build)["push"] == {"tags": ["v*"]}
    assert "refs/tags/v" in build["jobs"]["release"]["if"]
    creating = [
        (where, step["run"])
        for where, step in _all_steps()
        if re.search(r"release\s+create", step.get("run", ""))
    ]
    assert [where for where, _ in creating] == [".github/workflows/build.yml job release"]
    assert all("--draft" in run and "--verify-tag" in run for _, run in creating)


def test_every_job_is_bounded_and_no_runner_image_floats():
    """A hosted job with no limit of its own may run six hours, and a
    `-latest` image moves to a newer glibc with no change in this tree."""
    for path in WORKFLOWS:
        document = _load(path)
        for name, job in document["jobs"].items():
            if "steps" in job:
                assert "timeout-minutes" in job, f"{_relative(path)} job {name}"
        floating = [text for text in _strings(document) if text.endswith("-latest")]
        assert not floating, f"{_relative(path)}: {floating}"


def _leg_job() -> dict:
    return _load(GITHUB / "workflows" / "build-leg.yml")["jobs"]["leg"]


def test_the_build_leg_runs_every_step_in_bash():
    """Windows runners default to PowerShell, where "$TAG" is an empty
    PowerShell variable: the tag check would fail on the first real tag, which
    no dispatched run exercises."""
    assert _leg_job()["defaults"] == {"run": {"shell": "bash"}}


def test_the_build_runs_a_linux_and_a_windows_leg_and_the_release_waits_for_both():
    jobs = _load(GITHUB / "workflows" / "build.yml")["jobs"]
    strategy = jobs["build"]["strategy"]
    assert strategy["fail-fast"] is False
    runners = [row["runner"] for row in strategy["matrix"]["include"]]
    assert sorted(r.split("-")[0] for r in runners) == ["ubuntu", "windows"]
    assert jobs["build"]["with"]["runner"] == "${{ matrix.runner }}"
    assert jobs["release"]["needs"] == ["build", "build-macos"]
    # Waiting on macOS must not mean requiring it: only the required legs
    # gate the release, and !cancelled() lets it run after a red macOS leg.
    condition = jobs["release"]["if"]
    assert "!cancelled()" in condition and "needs.build.result == 'success'" in condition
    assert "build-macos" not in condition
    assert "continue-on-error" not in jobs["build"]


def test_the_macos_leg_runs_after_the_suites_and_never_runs_one_itself():
    """A hosted macOS job is a build and a short start-up check only, and no
    bundle is built from a tree whose suite is red: so the macOS leg waits
    for the legs that run it, and skips the suite step itself."""
    job = _load(GITHUB / "workflows" / "build.yml")["jobs"]["build-macos"]
    assert job["needs"] == "build"
    assert job["with"]["runner"].startswith("macos-")
    assert job["with"]["job-minutes"] <= 30
    steps = _leg_job()["steps"]
    suite = [s for s in steps if s.get("uses") == "./.github/actions/suite"]
    assert suite and all(s.get("if") == "runner.os != 'macOS'" for s in suite)
    on_macos = [s for s in steps if "macOS" in s.get("if", "") and "!=" not in s["if"]]
    assert on_macos, "no macOS step found, so this checked nothing"
    assert not [s for s in on_macos if "pytest" in s.get("run", "")]


def test_the_release_warns_when_the_macos_app_is_missing():
    (step,) = [
        s
        for s in _load(GITHUB / "workflows" / "build.yml")["jobs"]["release"]["steps"]
        if "build-macos" in s.get("if", "")
    ]
    assert step["if"] == "needs.build-macos.result != 'success'"
    assert "::warning::" in step["run"]


def test_the_windows_and_macos_build_environments_use_the_containers_pip():
    """Each clean venv stands in for the Debian container, so the pip that
    resolves it is the same one."""
    container = (ROOT / "packaging" / "container_build.sh").read_text(encoding="utf-8")
    (pinned,) = re.findall(r"^PIP_VERSION=(\S+)$", container, re.M)
    steps = [s for s in _leg_job()["steps"] if "PIP_VERSION" in (s.get("env") or {})]
    assert sorted(s["if"] for s in steps) == ["runner.os == 'Windows'", "runner.os == 'macOS'"]
    for step in steps:
        assert step["env"]["PIP_VERSION"] == pinned
        assert "--only-binary :all:" in step["run"]
