#!/usr/bin/env python3
"""Launch daubED against a real (headless) X server and grab a screenshot.

The pytest suite runs entirely under `QT_QPA_PLATFORM=offscreen`, which never
paints anything a human (or an image diff) can look at: it exists to make the
*correctness* suite fast and CI-friendly, not to answer "does this look
right". Gross layout defects, a dock stacking wrong, a dialog opening at the
wrong size, a chrome band eating half the canvas, are invisible to that suite
and today only surface once someone runs the app and looks.

This tool runs the real Qt `xcb` platform against a throwaway `Xvfb` server
so a layout regression can be caught by inspecting an image, without waiting
for a human eyes-on pass. It is a pre-check, not a replacement for one:
anything needing real desktop clipboard interop, a window manager, or
subjective judgement about whether something *reads* right still needs the
user's own machine.

Xvfb's default unix-socket transport is unavailable in some sandboxed
environments (AF_UNIX bind/connect denied at the syscall level); TCP loopback
is not, so this always starts Xvfb with `-listen tcp` and points daubED at
`127.0.0.1:<display>` rather than the bare `:<display>` form. This is a
superset of what a normal desktop needs too, so the same invocation works
unsandboxed.

`--exe` points the same harness at a built binary instead of the source tree,
which is how a frozen build gets driven against the real `xcb` plugin. The
pytest suite and the frozen build's own smoke mode both run offscreen, and
offscreen never loads `libqxcb.so` at all, so a platform plugin missing from
a bundle is invisible to everything except this.

Usage:
    python3 tools/xvfb_screenshot.py [--out shot.png] [--file some.png]
    python3 tools/xvfb_screenshot.py --exe dist/daubED/daubED
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = ROOT / ".venv" / "bin" / "python3"

XVFB_STARTUP_TIMEOUT = 5.0
READY_TIMEOUT = 15.0


def _wait_for_file(path: Path, proc: subprocess.Popen, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        if proc.poll() is not None:
            return False
        time.sleep(0.05)
    return False


def _wait_for_display(display: str, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        probe = subprocess.run(
            ["xdpyinfo", "-display", display],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if probe.returncode == 0:
            return True
        time.sleep(0.1)
    return False


class XvfbStartError(RuntimeError):
    """The throwaway Xvfb did not come up, or another server holds its display."""


@contextmanager
def throwaway_xvfb(display_num: int, geometry: str):
    """Run an Xvfb on TCP display `display_num` for the block, yielding the
    `127.0.0.1:<n>` string to use as `DISPLAY`, and stop it afterwards.

    Raises `XvfbStartError` if the server never answers, or exits at once
    because the display is taken (a leftover server there would otherwise
    answer in its place, with whatever state it holds). Shared with
    `tools/help_screenshots.py`, which draws into it in-process rather than
    launching the app as a child.
    """
    display = f"127.0.0.1:{display_num}"
    xvfb_log = tempfile.NamedTemporaryFile(prefix="xvfb_", suffix=".log", delete=False)
    xvfb = subprocess.Popen(
        ["Xvfb", f":{display_num}", "-screen", "0", geometry, "-listen", "tcp", "-ac"],
        stdout=xvfb_log,
        stderr=subprocess.STDOUT,
    )
    keep_log = False
    try:
        if not _wait_for_display(display, XVFB_STARTUP_TIMEOUT) or xvfb.poll() is not None:
            keep_log = True
            raise XvfbStartError(
                f"Xvfb did not come up on {display} (display taken?); log at {xvfb_log.name}"
            )
        yield display
    finally:
        xvfb.terminate()
        xvfb.wait(timeout=5)
        xvfb_log.close()
        if not keep_log:
            Path(xvfb_log.name).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("/tmp/daubed_screenshot.png"))
    parser.add_argument("--file", help="path to open in daubED before the screenshot")
    parser.add_argument(
        "--exe",
        type=Path,
        default=None,
        help="run this built binary instead of the source tree's daubed.app",
    )
    parser.add_argument("--display-num", type=int, default=97, help="X display number")
    parser.add_argument("--geometry", default="1100x800x24", help="Xvfb screen geometry")
    parser.add_argument(
        "--settle",
        type=float,
        default=0.5,
        help="seconds to let the window finish laying out after it reports ready",
    )
    args = parser.parse_args(argv)

    try:
        with throwaway_xvfb(args.display_num, args.geometry) as display:
            return _shoot(args, display)
    except XvfbStartError as error:
        print(error, file=sys.stderr)
        return 1


def _shoot(args, display: str) -> int:
    daubed_proc: subprocess.Popen | None = None
    config_dir = tempfile.TemporaryDirectory(prefix="daubed_xvfb_config_")
    ready_file = Path(tempfile.gettempdir()) / f"daubed_xvfb_ready_{os.getpid()}"
    try:
        # A throwaway config dir: the app saves its layout on SIGTERM, which
        # would overwrite the user's own, and a saved layout would hide the defaults.
        env = dict(
            os.environ,
            DISPLAY=display,
            DAUBED_READY_FILE=str(ready_file),
            XDG_CONFIG_HOME=config_dir.name,
        )
        if args.exe is not None:
            if not args.exe.is_file():
                print(f"no such executable: {args.exe}", file=sys.stderr)
                return 1
            cmd = [str(args.exe.resolve())]
        else:
            cmd = [str(VENV_PYTHON), "-m", "daubed.app"]
        if args.file:
            cmd.append(args.file)
        daubed_proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)

        if not _wait_for_file(ready_file, daubed_proc, READY_TIMEOUT):
            print("daubED never signalled ready (or exited early)", file=sys.stderr)
            return 1
        time.sleep(args.settle)

        shot = subprocess.run(
            ["import", "-display", display, "-window", "root", str(args.out)],
            capture_output=True,
            text=True,
        )
        if shot.returncode != 0:
            print(f"screenshot capture failed: {shot.stderr}", file=sys.stderr)
            return 1

        print(f"Wrote {args.out}")
        return 0
    finally:
        if daubed_proc is not None and daubed_proc.poll() is None:
            daubed_proc.terminate()
            daubed_proc.wait(timeout=5)
        ready_file.unlink(missing_ok=True)
        config_dir.cleanup()


if __name__ == "__main__":
    sys.exit(main())
