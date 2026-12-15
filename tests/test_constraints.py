"""`constraints.txt` against the three requirement files and the checked-in
notices. The file is only read by a hosted install and the container build,
so a pin that drifted from what it must agree with would otherwise first show
up there: as a freeze stopped by a notice for another version, or as a suite
run on a version nobody chose."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONSTRAINTS = ROOT / "constraints.txt"
REQUIREMENT_FILES = (
    ROOT / "requirements.txt",
    ROOT / "requirements-dev.txt",
    ROOT / "packaging" / "requirements-build.txt",
)
NOTICES = ROOT / "packaging" / "notices"

_PIN_RE = re.compile(r"^(?P<name>[A-Za-z0-9._-]+)==(?P<version>[A-Za-z0-9.!+_-]+)$")
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+")


def _normalise(name: str) -> str:
    """As pip compares names: `resvg_py` and `resvg-py` are one project."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _lines(path: Path) -> list[str]:
    stripped = (line.split("#", 1)[0].strip() for line in path.read_text("utf-8").splitlines())
    return [line for line in stripped if line]


def _pins() -> dict[tuple[str, str], str]:
    """`(normalised name, marker)` to version for every constraints line. A
    name may appear once per marker, which is how one package gets a pin per
    platform."""
    pins: dict[tuple[str, str], str] = {}
    for line in _lines(CONSTRAINTS):
        requirement, _, marker = (part.strip() for part in line.partition(";"))
        match = _PIN_RE.match(requirement)
        assert match is not None, f"constraints.txt line is not an exact pin: {line!r}"
        key = (_normalise(match.group("name")), marker)
        assert key not in pins, f"constraints.txt pins {key} twice"
        pins[key] = match.group("version")
    return pins


def _versions(pins: dict[tuple[str, str], str]) -> dict[str, set[str]]:
    """Normalised name to every version pinned for it, across markers."""
    versions: dict[str, set[str]] = {}
    for (name, _), version in pins.items():
        versions.setdefault(name, set()).add(version)
    return versions


def _requirements(path: Path) -> dict[str, str]:
    """Normalised name to the whole line, for each requirement in `path`."""
    return {_normalise(_NAME_RE.match(line).group(0)): line for line in _lines(path)}


def _versioned_stem(stem: str) -> tuple[str, str]:
    name, _, version = stem.rpartition("-")
    return _normalise(name), version


def test_every_requirement_has_a_pin():
    pins = _versions(_pins())
    for path in REQUIREMENT_FILES:
        unpinned = sorted(set(_requirements(path)) - set(pins))
        assert not unpinned, f"{path.name} asks for {unpinned}, which constraints.txt does not pin"


def test_a_requirement_pinned_in_its_own_file_has_the_same_pin_here():
    """PyInstaller is pinned where it is asked for; two pins that disagree
    make an install with both files unsatisfiable."""
    pins = _versions(_pins())
    own_pins = 0
    for path in REQUIREMENT_FILES:
        for name, line in _requirements(path).items():
            match = _PIN_RE.match(line)
            if match is not None:
                own_pins += 1
                assert pins[name] == {match.group("version")}, f"{path.name}: {line}"
    assert own_pins, "no requirement file pins anything, so this compared nothing"


def test_the_pins_match_the_versions_the_checked_in_notices_were_made_for():
    """A frozen build stops when a wheel that links crates, or one with a
    notice supplement, is installed at a version its checked-in notices do not
    name. The pin has to be that version."""
    stems = [path.name.removesuffix("-crates.txt") for path in NOTICES.glob("*-crates.txt")]
    stems += [path.name for path in (NOTICES / "supplements" / "wheels").iterdir()]
    assert stems, "no versioned notices found, so this compared nothing"
    pins = _versions(_pins())
    for stem in stems:
        name, version = _versioned_stem(stem)
        assert name in pins, f"the notices cover {stem}, which constraints.txt does not pin"
        assert version in pins[name], f"notices are for {stem}, the pins are {sorted(pins[name])}"


def test_every_qt_wheel_pin_has_its_checked_in_notices():
    """The other direction: a platform's Qt pin with no notices directory of
    its version stops that platform's freeze."""
    wheels = {path.name for path in (NOTICES / "supplements" / "wheels").iterdir()}
    qt_pins = [version for (name, _), version in _pins().items() if name == "pyqt5-qt5"]
    assert len(qt_pins) == 2
    for version in qt_pins:
        assert f"pyqt5_qt5-{version}" in wheels, f"no Qt notices for the {version} pin"


WIN32 = 'sys_platform == "win32"'
NOT_WIN32 = 'sys_platform != "win32"'
# PyInstaller's (pefile, pywin32-ctypes) and pytest's (colorama) extras.
WIN32_ONLY = {"colorama", "pefile", "pywin32-ctypes"}
DARWIN = 'sys_platform == "darwin"'
# PyInstaller's Mach-O reader, which it requires on macOS only.
DARWIN_ONLY = {"macholib"}


def test_only_the_decided_pins_are_conditional():
    """A marker on a pin leaves that package floating wherever the marker is
    false. PyQt5-Qt5 has one pin per platform (no Windows wheel of 5.15.19
    exists), and a few packages only Windows or only macOS installs are
    pinned for it; any other marker would be a pin that silently does not
    apply somewhere."""
    conditional = {key for key in _pins() if key[1]}
    expected = {("pyqt5-qt5", NOT_WIN32), ("pyqt5-qt5", WIN32)}
    expected |= {(name, WIN32) for name in WIN32_ONLY}
    expected |= {(name, DARWIN) for name in DARWIN_ONLY}
    assert conditional == expected
