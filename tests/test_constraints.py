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


def _pins() -> dict[str, tuple[str, str]]:
    """Normalised name to `(version, marker)` for every constraints line."""
    pins: dict[str, tuple[str, str]] = {}
    for line in _lines(CONSTRAINTS):
        requirement, _, marker = (part.strip() for part in line.partition(";"))
        match = _PIN_RE.match(requirement)
        assert match is not None, f"constraints.txt line is not an exact pin: {line!r}"
        name = _normalise(match.group("name"))
        assert name not in pins, f"constraints.txt pins {name} twice"
        pins[name] = (match.group("version"), marker)
    return pins


def _requirements(path: Path) -> dict[str, str]:
    """Normalised name to the whole line, for each requirement in `path`."""
    return {_normalise(_NAME_RE.match(line).group(0)): line for line in _lines(path)}


def _versioned_stem(stem: str) -> tuple[str, str]:
    name, _, version = stem.rpartition("-")
    return _normalise(name), version


def test_every_requirement_has_a_pin():
    pins = _pins()
    for path in REQUIREMENT_FILES:
        unpinned = sorted(set(_requirements(path)) - set(pins))
        assert not unpinned, f"{path.name} asks for {unpinned}, which constraints.txt does not pin"


def test_a_requirement_pinned_in_its_own_file_has_the_same_pin_here():
    """PyInstaller is pinned where it is asked for; two pins that disagree
    make an install with both files unsatisfiable."""
    pins = _pins()
    own_pins = 0
    for path in REQUIREMENT_FILES:
        for name, line in _requirements(path).items():
            match = _PIN_RE.match(line)
            if match is not None:
                own_pins += 1
                assert pins[name][0] == match.group("version"), f"{path.name}: {line}"
    assert own_pins, "no requirement file pins anything, so this compared nothing"


def test_the_pins_match_the_versions_the_checked_in_notices_were_made_for():
    """A frozen build stops when a wheel that links crates, or one with a
    notice supplement, is installed at a version its checked-in notices do not
    name. The pin has to be that version."""
    stems = [path.name.removesuffix("-crates.txt") for path in NOTICES.glob("*-crates.txt")]
    stems += [path.name for path in (NOTICES / "supplements" / "wheels").iterdir()]
    assert stems, "no versioned notices found, so this compared nothing"
    pins = _pins()
    for stem in stems:
        name, version = _versioned_stem(stem)
        assert name in pins, f"the notices cover {stem}, which constraints.txt does not pin"
        assert pins[name][0] == version, f"notices are for {stem}, the pin is {pins[name][0]}"


def test_only_the_qt_wheel_pin_is_conditional():
    """A marker on a pin leaves that package floating wherever the marker is
    false. One is deliberate (no Windows wheel of that Qt build exists); a
    second would be a pin that silently does not apply somewhere."""
    conditional = {name: marker for name, (_, marker) in _pins().items() if marker}
    assert list(conditional) == ["pyqt5-qt5"]
    assert "win32" in conditional["pyqt5-qt5"]
