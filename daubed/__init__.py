"""daubED: a general-purpose image editor with exact indexed-palette editing and
classic game-engine formats."""

#: The shipped version, kept here rather than in `ui/main_window.py` so that
#: anything Qt-free can read it: the packaging spec and the AppImage build
#: script both need it without importing PyQt5. `CHANGELOG.md`'s newest
#: heading must match, which `tests/test_version.py` pins.
__version__ = "0.1-dev"
