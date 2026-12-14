"""Finding, consenting to and importing user addons, plus a report of what
happened to each one.

**Qt-free**, so the whole of discovery, hashing, consent bookkeeping and
rollback is testable without a display and cannot drag Qt into a path that
runs before the application object exists. The consent prompt itself is a
dialog and therefore cannot live here, so it is **injected**: `load_addons`
takes an `ask(path, digest) -> bool` callable that the Qt layer supplies, and
the decision of *what* to ask about (the exact `(path, digest)` pair, looked
up in the confirmed set) stays here. That split is deliberate rather than
incidental. The keying is the security-relevant half: a set keyed on path
alone confirms a file once and then runs whatever that path later contains,
and keeping that decision in this module is what lets it be tested headless
instead of behind a modal.

`ask` defaults to refusing. A caller with no way to put a question to the
user cannot consent on the user's behalf, so an unconfirmed addon is skipped
and reported as declined rather than run quietly.

**Nothing here raises for anything an installation can be in**, matching the
settings layer: an absent directory, an unreadable file, a module that throws
at import and a module that calls `sys.exit()` all come back as a record in
the report. `KeyboardInterrupt` is the one exception, deliberately: it means
the person at the keyboard is asking for the process to stop, and swallowing
it per addon would make Ctrl-C during a slow import do nothing.

**A failed import is unwound.** The generation each registry is on is read
before `exec_module` and every registration made after it is rolled back, so
a module that registers one thing and then raises leaves nothing behind. A
half-live entry is worse than either outcome: it is offered in the UI, it
answers to a name nothing else can take, and no error says why it does not
work. The unwind is per addon, not a reset of the whole addon tier, so an
earlier addon that loaded cleanly is untouched by a later one that did not.

**`sys.path` is never touched.** An addon is imported from an explicit file
location, so putting its directory on the import path would buy nothing and
would change how every later import in the process resolves, including the
program's own.

**A third unit shape, `.json`, is never imported as a module.** A `.json`
file is parsed directly into an `Operation` by `daubed.ops.json_op`, which
touches no `sys.path`, no `sys.modules` and no consent bookkeeping, because
nothing executes: `content_digest`, the confirmed-pair set and `ask` are a
code addon's concerns and a data addon has none of them. `operation_registry`
names where a parsed operation is filed, since a `.json` unit's own content
cannot call `.register()` the way a `.py` unit's code does; a `.json` unit
found with no `operation_registry` given comes back as a failed record
rather than being silently skipped.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, MutableSet, Sequence

from daubed.core.registry import Registry

#: Points the search somewhere else. It **replaces** the default directory
#: rather than adding to it, so a caller that sets it gets exactly the addons
#: it named and nothing from the machine it happens to run on.
ENV_ADDON_PATH = "DAUBED_ADDON_PATH"

#: Skips discovery entirely, as does `--no-addons` on the command line. The
#: recovery path when an addon breaks startup, and the first bisection step a
#: bug report needs.
ENV_NO_ADDONS = "DAUBED_NO_ADDONS"
NO_ADDONS_FLAG = "--no-addons"

#: Prefix for the module name an addon is imported under. Namespaced so an
#: addon called `json.py` cannot be mistaken for, or displace, a real module
#: in `sys.modules`.
MODULE_PREFIX = "daubed_addon_"

#: What the user was asked to confirm: the resolved path and a digest of the
#: code at it. Both halves are load-bearing. See the module docstring.
ConsentPair = tuple[str, str]

AskConsent = Callable[[Path, str], bool]

LOADED = "loaded"
DECLINED = "declined"
FAILED = "failed"


def refuse_consent(path: Path, digest: str) -> bool:
    """The default `ask`: consent nobody gave is not consent."""
    return False


@dataclass(frozen=True)
class AddonRecord:
    """What became of one candidate addon."""

    name: str
    path: str
    status: str
    message: str = ""
    detail: str = ""


@dataclass(frozen=True)
class AddonReport:
    """What became of one whole pass over the addon directory.

    `disabled_by` names the switch that skipped discovery, and is empty when
    discovery ran. `root` is None only in that case, since a report with no
    search at all has no directory to name.
    """

    root: str | None = None
    disabled_by: str = ""
    records: tuple[AddonRecord, ...] = field(default_factory=tuple)

    def with_status(self, status: str) -> tuple[AddonRecord, ...]:
        return tuple(record for record in self.records if record.status == status)

    @property
    def loaded(self) -> tuple[AddonRecord, ...]:
        return self.with_status(LOADED)

    @property
    def declined(self) -> tuple[AddonRecord, ...]:
        return self.with_status(DECLINED)

    @property
    def failed(self) -> tuple[AddonRecord, ...]:
        return self.with_status(FAILED)

    def names(self) -> tuple[str, ...]:
        return tuple(record.name for record in self.records)


_LAST_REPORT: AddonReport | None = None


def last_report() -> AddonReport | None:
    """The report from the most recent `load_addons`, or None if it has not
    run in this process. Diagnostics reads this rather than being handed a
    report, so nothing between the entry point and the dialog has to carry
    one."""
    return _LAST_REPORT


def clear_last_report() -> None:
    """Forget the last report. For test teardown: a report left behind
    outlives the test that produced it and turns up in another module's
    diagnostics output, which under a randomised order reads as a leak from
    nowhere."""
    global _LAST_REPORT
    _LAST_REPORT = None


def user_data_dir(environ: Mapping[str, str]) -> Path:
    """The platform's per-user application data directory, for daubED.

    Stdlib only and Qt-free, deliberately: this module is imported before a
    `QApplication` exists, so `QStandardPaths` is not available to it. Takes
    `environ` rather than reading `os.environ`, matching `addon_root`'s own
    seam, so a test can drive every platform's branch.

    Public because the macro store keeps its files under the same directory,
    and a second copy of the per-platform rules would drift from this one.
    """
    if sys.platform == "win32":
        base = environ.get("LOCALAPPDATA", "")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "daubED"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "daubED"
    base = environ.get("XDG_DATA_HOME", "")
    return (Path(base) if base else Path.home() / ".local" / "share") / "daubED"


def addon_root(env: Mapping[str, str] | None = None) -> Path:
    """Where addons are looked for: `addons/` beside the launcher, unless
    `DAUBED_ADDON_PATH` names somewhere else.

    Beside the launcher rather than inside the package so that "drop a file
    in the folder" is literally true in the shipped layout. The directory is
    **not created**, here or anywhere: an empty folder appearing in a fresh
    checkout is a claim that something uses it, and nothing does until a user
    puts a file there.

    **A frozen build reads the per-user data directory instead.** There, the
    package lives inside the bundle's own internal directory, which is
    temporary on some layouts and read-only inside a mounted AppImage, so
    "beside the package" is not a place a user can put a file at all. The
    per-user data directory is the one location that is writable and named
    the same way for every shipped build.
    """
    environ = os.environ if env is None else env
    override = environ.get(ENV_ADDON_PATH, "")
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        return user_data_dir(environ) / "addons"
    return Path(__file__).resolve().parent.parent / "addons"


def disabled_by(
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """The switch that turns addons off, or "" if they are wanted.

    The string is what gets reported, so the diagnostics say which of the two
    switches is in force rather than only that something is.
    """
    if argv is not None and NO_ADDONS_FLAG in argv:
        return NO_ADDONS_FLAG
    environ = os.environ if env is None else env
    value = environ.get(ENV_NO_ADDONS, "")
    if str(value).strip().lower() in ("1", "true", "yes", "on"):
        return ENV_NO_ADDONS
    return ""


def content_digest(path: Path) -> str:
    """A digest of the code a load would run, for a file or a package.

    A package hashes every `.py` beneath it, in sorted relative-path order,
    with each name folded in alongside its bytes so that moving code between
    two files changes the answer. Non-Python files in a package are
    deliberately not hashed: they cannot execute, and hashing an artwork
    folder would re-ask on a change that runs nothing.
    """
    digest = hashlib.sha256()
    if path.is_dir():
        sources = sorted(path.rglob("*.py"), key=lambda p: p.relative_to(path).parts)
        for source in sources:
            digest.update(source.relative_to(path).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(source.read_bytes())
            digest.update(b"\0")
    else:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def discover(root: Path) -> list[Path]:
    """The addon units in `root`, in sorted order by name.

    A unit is a `.py` file, a directory holding an `__init__.py`, or a
    `.json` file (a data-only operation; see the module docstring). Names
    starting with `.` or `_` are skipped, which covers editor backups,
    `__pycache__` and the convention for parking an addon without deleting
    it. Sorted so that the order tools appear in is at least reproducible;
    it is still filesystem order made deterministic, not a considered order.
    The three shapes interleave in that one order rather than each getting
    its own pass, so a `.json` file named `a.json` still loads ahead of a
    `.py` file named `b.py`.
    """
    units: list[Path] = []
    for entry in sorted(root.iterdir(), key=lambda entry: entry.name):
        if entry.name.startswith(".") or entry.name.startswith("_"):
            continue
        if entry.is_dir():
            if (entry / "__init__.py").is_file():
                units.append(entry)
        elif entry.suffix in (".py", ".json"):
            units.append(entry)
    return units


def is_data_unit(path: Path) -> bool:
    """Whether `path` is the data-only (`.json`) unit shape.

    A single-purpose predicate rather than an inlined suffix check at each
    call site, since "how is a `.json` unit told apart from a code one"
    is a question worth answering in exactly one place.
    """
    return path.is_file() and path.suffix == ".json"


def _import_unit(path: Path) -> None:
    """Import one unit from its location, without touching `sys.path`.

    The module goes into `sys.modules` before it is executed, because a
    package's own `from . import x` resolves its parent through there, and
    comes back out again if the execution raised so that a failed addon
    leaves no importable half.
    """
    module_name = MODULE_PREFIX + path.stem
    if path.is_dir():
        spec = importlib.util.spec_from_file_location(
            module_name,
            path / "__init__.py",
            submodule_search_locations=[str(path)],
        )
    else:
        spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"no import machinery for {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise


def describe(exc: BaseException) -> str:
    """One line naming the failure, for the report's summary line.

    Public, along with `detail` below, because the crash dump wants the same
    two formats an addon failure does and a second copy could only disagree.
    """
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def detail(exc: BaseException) -> str:
    return "".join(
        traceback.format_exception(type(exc), exc, exc.__traceback__)
    ).rstrip()


def _load_data_unit(
    unit: Path, resolved: Path, operation_registry: Registry | None
) -> AddonRecord:
    """Parse and register one `.json` unit, and report on it.

    No consent, no digest, no `sys.modules` entry: nothing here executes, so
    there is nothing the code-addon half of this module needs to guard.
    `Registry.register` either fully succeeds or raises before mutating
    anything (a refused name bumps no generation), so there is no partial
    state to unwind; the rollback here is defensive symmetry with the code
    path rather than a case this shape can actually produce today.
    """
    if operation_registry is None:
        return AddonRecord(
            unit.name,
            str(resolved),
            FAILED,
            "no operation registry configured for a data addon",
        )
    from daubed.ops.json_op import load_operation

    mark = operation_registry.generation
    try:
        operation_cls = load_operation(unit)
        operation_registry.register(operation_cls)
    except Exception as exc:
        operation_registry.rollback_to(mark)
        return AddonRecord(unit.name, str(resolved), FAILED, describe(exc), detail(exc))
    return AddonRecord(unit.name, str(resolved), LOADED)


def load_addons(
    registries: Iterable[Registry],
    *,
    root: Path | str | None = None,
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    ask: AskConsent | None = None,
    confirmed: MutableSet[ConsentPair] | None = None,
    operation_registry: Registry | None = None,
) -> AddonReport:
    """Import every addon in the search directory, and report on each.

    `registries` are the containers a `.py` or directory unit's own code may
    call `.register()` on. They are needed only to unwind a load that raised:
    this function registers nothing itself for those two shapes, and takes
    them as an argument rather than reaching for a global because each tier
    owns its own registry.

    `confirmed` is the set of pairs the user has already agreed to run, and
    is **mutated** as pairs are accepted, so the caller persists it after the
    call. Passing None means nothing is remembered, which asks about
    everything. Neither `confirmed` nor `ask` is consulted for a `.json`
    unit: nothing executes, so there is nothing to consent to.

    `operation_registry` is where a `.json` unit's parsed `Operation` is
    filed. Unlike the other two shapes, parsing a `.json` file does not run
    code that chooses its own registry, so this function has to be told
    which one; a `.json` unit found with `operation_registry` left as None
    comes back as a failed record naming the gap, rather than being silently
    skipped or raising out of this function.
    """
    global _LAST_REPORT

    containers = tuple(registries)
    switch = disabled_by(argv, env)
    if switch:
        _LAST_REPORT = AddonReport(disabled_by=switch)
        return _LAST_REPORT

    search = Path(root) if root is not None else addon_root(env)
    agreed: MutableSet[ConsentPair] = set() if confirmed is None else confirmed
    consent = refuse_consent if ask is None else ask
    records: list[AddonRecord] = []

    units: list[Path] = []
    if search.is_dir():
        try:
            units = discover(search)
        except OSError as exc:
            records.append(
                AddonRecord(search.name, str(search), FAILED, describe(exc))
            )

    for unit in units:
        resolved = unit.resolve()

        if is_data_unit(unit):
            records.append(_load_data_unit(unit, resolved, operation_registry))
            continue

        try:
            digest = content_digest(unit)
        except OSError as exc:
            records.append(
                AddonRecord(unit.name, str(resolved), FAILED, describe(exc))
            )
            continue

        pair = (str(resolved), digest)
        if pair not in agreed:
            if not consent(unit, digest):
                records.append(AddonRecord(unit.name, str(resolved), DECLINED))
                continue
            agreed.add(pair)

        marks = [container.generation for container in containers]
        try:
            _import_unit(unit)
        except (Exception, SystemExit) as exc:
            for container, mark in zip(containers, marks):
                container.rollback_to(mark)
            records.append(
                AddonRecord(
                    unit.name, str(resolved), FAILED, describe(exc), detail(exc)
                )
            )
        else:
            records.append(AddonRecord(unit.name, str(resolved), LOADED))

    _LAST_REPORT = AddonReport(root=str(search), records=tuple(records))
    return _LAST_REPORT


__all__ = [
    "AddonRecord",
    "AddonReport",
    "DECLINED",
    "ENV_ADDON_PATH",
    "ENV_NO_ADDONS",
    "FAILED",
    "LOADED",
    "MODULE_PREFIX",
    "NO_ADDONS_FLAG",
    "addon_root",
    "clear_last_report",
    "content_digest",
    "disabled_by",
    "discover",
    "is_data_unit",
    "last_report",
    "load_addons",
    "refuse_consent",
    "user_data_dir",
]
