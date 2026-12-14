"""The environment variables the running platform reads for home and per-user
data, so a test steers the branch the product actually takes.

Python on Windows answers `Path.home()` and `os.path.expanduser("~")` from
`USERPROFILE` and ignores `HOME`, and `daubed.addons.user_data_dir` reads
`LOCALAPPDATA` there instead of `XDG_DATA_HOME`. A test that sets the Linux
names on Windows changes nothing and then asserts against the runner's real
directories.
"""

from __future__ import annotations

import os
import sys

#: The variable `Path.home()` reads.
HOME_VAR = "USERPROFILE" if sys.platform == "win32" else "HOME"

#: The variable `daubed.addons.user_data_dir` reads for its base directory.
DATA_VAR = "LOCALAPPDATA" if sys.platform == "win32" else "XDG_DATA_HOME"


def fake_home(user: str) -> str:
    """A home directory for `user` in the running platform's own shape."""
    return f"C:\\Users\\{user}" if sys.platform == "win32" else f"/home/{user}"


def under_tilde(*parts: str) -> str:
    """`parts` below a scrubbed home, as the scrub writes it: `~` and then the
    platform's own separator, since only the home prefix itself is replaced."""
    return os.sep.join(("~", *parts))
