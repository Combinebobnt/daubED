"""`daubed/crash_report.py` in isolation: report assembly, the write, the
retention pass, the pending/`.reported` handshake, the rate limiter, the
faulthandler-log rotation, and where dumps land.

Qt-free, so it runs in the default tier the way the codec tests do.
"""

from __future__ import annotations

import os
import sys
import time

import pytest

from daubed import crash_report
from daubed.crash_report import (
    RateLimiter,
    build_report,
    crash_dir,
    extract_summary,
    fingerprint,
    mark_reported,
    pending_reports,
    prune,
    rotate_faulthandler_log,
    summary_for,
    write_report,
)
from tests.platform_env import HOME_VAR, fake_home, under_tilde


def _make_exc():
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        return sys.exc_info()


def test_a_report_carries_the_traceback_the_environment_and_the_log():
    exc_type, exc_value, exc_tb = _make_exc()
    text = build_report(
        exc_type,
        exc_value,
        exc_tb,
        env_text="daubED: 0.1.0-dev\nQt: 5.15.8",
        log_text="[12:00:00] did a thing",
    )
    assert "RuntimeError: boom" in text
    assert "daubED: 0.1.0-dev" in text
    assert "did a thing" in text
    assert "test_crash_report.py" in text


def test_a_report_scrubs_the_home_path():
    """The traceback section is built from real filenames, and in a developer
    or user checkout every one of them sits under the home directory."""
    home = os.path.expanduser("~")
    if not home or home == os.sep:
        pytest.skip("no home directory to scrub")
    exc_type, exc_value, exc_tb = _make_exc()
    text = build_report(
        exc_type, exc_value, exc_tb, env_text="env", log_text=f"opened {home}/pic.png"
    )
    assert home not in text
    assert "~/pic.png" in text


#: A stand-in login name, so no test depends on (or writes down) the real one.
FAKE_USER = "quillfeather"


@pytest.fixture
def fake_user(monkeypatch):
    monkeypatch.setenv(HOME_VAR, fake_home(FAKE_USER))
    monkeypatch.setattr(crash_report.getpass, "getuser", lambda: FAKE_USER)
    return FAKE_USER


@pytest.mark.parametrize(
    ("raw", "scrubbed"),
    [
        ("/media/quillfeather/stick/a.py", "/media/<user>/stick/a.py"),
        ('File "/run/media/quillfeather/x.py", line 3', 'File "/run/media/<user>/x.py", line 3'),
        ("Addon root: /mnt/quillfeather", "Addon root: /mnt/<user>"),
        ("/srv/quillfeather: denied", "/srv/<user>: denied"),
        ("D:\\quillfeather\\addons\\a.py", "D:\\<user>\\addons\\a.py"),
        (os.path.join(fake_home(FAKE_USER), "pic.png"), under_tilde("pic.png")),
    ],
)
def test_a_path_segment_naming_the_user_is_scrubbed_outside_home(fake_user, raw, scrubbed):
    assert crash_report.scrub_home(raw) == scrubbed


@pytest.mark.parametrize(
    "raw",
    [
        "/srv/quillfeathers/a.py",
        "/srv/old-quillfeather/a.py",
        "/srv/quillfeather.png",
        "logged in as quillfeather today",
    ],
)
def test_text_that_only_contains_the_username_is_left_alone(fake_user, raw):
    assert crash_report.scrub_home(raw) == raw


def test_a_report_names_no_user_from_a_path_outside_home(fake_user):
    exc_type, exc_value, exc_tb = _make_exc()
    text = build_report(
        exc_type, exc_value, exc_tb, env_text="env", log_text="opened /media/quillfeather/a.png"
    )
    assert "/quillfeather/" not in text
    assert "/media/<user>/a.png" in text


def test_a_failed_username_lookup_still_scrubs_home(monkeypatch):
    def fail():
        raise OSError("no such user")

    monkeypatch.setenv(HOME_VAR, fake_home(FAKE_USER))
    monkeypatch.setattr(crash_report.getpass, "getuser", fail)
    raw = os.path.join(fake_home(FAKE_USER), "a") + " /media/x/b"
    assert crash_report.scrub_home(raw) == under_tilde("a") + " /media/x/b"


def test_extract_summary_gets_the_exception_line_from_a_round_trip():
    """Written against a real `build_report` output rather than a hand-built
    string: the parser finds the end of the traceback section by looking for
    the log marker, so a fixture carrying its own copy of the markers would
    keep passing after the writer stopped using them."""
    exc_type, exc_value, exc_tb = _make_exc()
    text = build_report(exc_type, exc_value, exc_tb, env_text="env", log_text="(empty)")
    assert extract_summary(text) == "RuntimeError: boom"


def test_a_report_with_perf_trace_entries_keeps_the_exception_as_its_summary():
    """The trace section goes after the session log: anything before the log
    marker would be read as the exception line."""
    exc_type, exc_value, exc_tb = _make_exc()
    text = build_report(
        exc_type, exc_value, exc_tb, env_text="env", log_text="(empty)",
        trace_text="[12:00:00] perf op undo: 3.0ms",
    )
    assert extract_summary(text) == "RuntimeError: boom"
    assert text.index(crash_report.LOG_MARKER) < text.index(crash_report.TRACE_MARKER)
    assert "perf op undo: 3.0ms" in text


def test_a_report_without_trace_text_has_no_trace_section():
    exc_type, exc_value, exc_tb = _make_exc()
    text = build_report(exc_type, exc_value, exc_tb, env_text="env", log_text="(empty)")
    assert crash_report.TRACE_MARKER not in text


def test_the_crash_hook_adds_the_trace_only_while_recording(monkeypatch):
    from daubed import app, perf_trace

    perf_trace.enable(True)
    perf_trace.mark("before the crash")
    for n in range(crash_report.TRACE_ENTRIES + 5):
        perf_trace.mark(f"entry {n}")
    recorded = app._perf_trace_text()
    perf_trace.enable(False)
    assert app._perf_trace_text() == ""
    assert len(recorded.splitlines()) == crash_report.TRACE_ENTRIES
    assert "before the crash" not in recorded
    assert recorded.endswith(f"entry {crash_report.TRACE_ENTRIES + 4}")


def test_a_report_heads_its_traceback_only_with_pythons_own_line():
    """Python's "Traceback (most recent call last):" already names the
    section, so a heading of the report's own above it reads as a duplicate."""
    exc_type, exc_value, exc_tb = _make_exc()
    text = build_report(exc_type, exc_value, exc_tb, env_text="env", log_text="(empty)")
    headed = [line for line in text.splitlines() if line.startswith("Traceback")]
    assert headed == ["Traceback (most recent call last):"]


def test_a_dump_written_with_the_old_traceback_heading_still_gives_its_summary():
    """Dumps already on disk carry a "Traceback:" heading the sweep still reads."""
    old = (
        "daubED crash report\nTime: t\n\nenv\n\nTraceback:\n"
        "Traceback (most recent call last):\n  File \"x.py\", line 1\n"
        "RuntimeError: boom\n\nSession log:\n[12:00:00] last line\n"
    )
    assert extract_summary(old) == "RuntimeError: boom"


def test_extract_summary_falls_back_to_the_first_line_of_a_foreign_file():
    assert extract_summary("Fatal Python error: Segmentation fault\n\nX") == (
        "Fatal Python error: Segmentation fault"
    )


def test_write_report_lands_in_the_dump_directory(tmp_path):
    path = write_report("hello", tmp_path / "crashes")
    assert path.parent == tmp_path / "crashes"
    assert path.read_text() == "hello"
    assert not list(path.parent.glob("*.tmp"))


def test_prune_drops_the_oldest_beyond_keep(tmp_path):
    """**Names descending while mtimes ascend**, deliberately: with both in the
    same order (which is what a natural fixture produces) a sort with no key at
    all keeps the same five files, and the retention rule reads as tested when
    nothing about it is."""
    paths = []
    for index in reversed(range(7)):
        path = tmp_path / f"crash-2026010{index}-000000-aaaaaaaa.txt"
        path.write_text(str(index))
        paths.append(path)
        time.sleep(0.01)
    prune(tmp_path, keep=5)

    remaining = {path.name for path in tmp_path.glob("crash-*.txt")}
    assert len(remaining) == 5
    # paths[0] is the newest name and the oldest file, so it is the one to go.
    assert paths[0].name not in remaining
    assert paths[-1].name in remaining


def test_prune_leaves_reported_files_and_the_live_log_alone(tmp_path):
    for index in range(7):
        (tmp_path / f"crash-2026010{index}-000000-aaaaaaaa.txt.reported").write_text("x")
        time.sleep(0.005)
    (tmp_path / "faulthandler.log").write_text("live")
    prune(tmp_path, keep=5)
    assert len(list(tmp_path.glob("*.reported"))) == 7
    assert (tmp_path / "faulthandler.log").exists()


def test_pending_reports_and_mark_reported_round_trip(tmp_path):
    first = write_report("a", tmp_path)
    second = write_report("b", tmp_path)
    assert set(pending_reports(tmp_path)) == {first, second}

    reported = mark_reported(first)
    assert reported is not None
    assert reported.name == first.name + ".reported"
    assert reported.exists()
    assert not first.exists()
    assert pending_reports(tmp_path) == [second]


def test_mark_reported_degrades_rather_than_raising(tmp_path, monkeypatch):
    """A failed rename means "show it again next launch", never an exception
    raised from inside the sweep. Windows refuses the rename outright while
    another process holds the file open, and a dump the user has just opened in
    an editor is exactly that."""
    path = write_report("a", tmp_path)

    def _refuse(source, dest):
        raise PermissionError("held open")

    monkeypatch.setattr(crash_report.os, "replace", _refuse)
    assert mark_reported(path) is None
    assert path.exists()


def test_the_rate_limiter_writes_once_per_fingerprint():
    limiter = RateLimiter(max_dumps=3)
    exc_type, _, exc_tb = _make_exc()
    fp = fingerprint(exc_type, exc_tb)

    assert limiter.should_write(fp) is True
    assert limiter.should_write(fp) is False


def test_the_rate_limiter_writes_for_each_distinct_fingerprint():
    limiter = RateLimiter(max_dumps=3)
    exc_type, _, exc_tb = _make_exc()
    assert limiter.should_write(fingerprint(exc_type, exc_tb)) is True
    assert limiter.should_write(("SomethingElse", ("other.py", 1))) is True


def test_the_rate_limiter_hard_caps_total_dumps():
    limiter = RateLimiter(max_dumps=2)
    results = [limiter.should_write(("Err", ("f.py", n))) for n in range(5)]
    assert results == [True, True, False, False, False]


def test_rotating_a_non_empty_faulthandler_log_puts_it_in_the_pending_queue(tmp_path):
    log_path = tmp_path / "faulthandler.log"
    log_path.write_text("Fatal Python error: Segmentation fault\n")

    dest = rotate_faulthandler_log(tmp_path)

    assert dest is not None
    assert not log_path.exists()
    assert dest in pending_reports(tmp_path)
    assert "Segmentation fault" in dest.read_text()


def test_rotation_leaves_an_empty_log_alone(tmp_path):
    log_path = tmp_path / "faulthandler.log"
    log_path.write_text("")
    assert rotate_faulthandler_log(tmp_path) is None
    assert log_path.exists()


def test_rotation_with_no_log_present_does_nothing(tmp_path):
    assert rotate_faulthandler_log(tmp_path) is None


def test_a_rotated_log_gets_the_fixed_summary_rather_than_a_parsed_line(tmp_path):
    """A hard abort never runs Python's own exception formatter, so a rotated
    log has no traceback section at all and `extract_summary` on it would show
    whatever line the native dump happened to end on."""
    log_path = tmp_path / "faulthandler.log"
    log_path.write_text(
        "Fatal Python error: Segmentation fault\n\n"
        "Current thread 0x00007f (most recent call first):\n"
        '  File "/usr/lib/python3.11/site.py", line 1 in <module>\n'
    )
    dest = rotate_faulthandler_log(tmp_path)

    assert summary_for(dest, dest.read_text()) == crash_report.FAULTHANDLER_SUMMARY


def test_an_ordinary_dump_still_gets_its_own_exception_line(tmp_path):
    exc_type, exc_value, exc_tb = _make_exc()
    text = build_report(exc_type, exc_value, exc_tb, env_text="env", log_text="(empty)")
    path = write_report(text, tmp_path)
    assert summary_for(path, text) == "RuntimeError: boom"


def test_the_crash_directory_honours_xdg_config_home(tmp_path, monkeypatch):
    """The override has to be cleared first: `tests/conftest.py` points
    `DAUBED_CRASH_DIR` at a temp directory for the whole suite, and with it set
    this function returns before reaching the branch under test."""
    if sys.platform == "darwin" or os.name == "nt":
        pytest.skip("XDG_CONFIG_HOME is the Linux branch only")
    monkeypatch.delenv("DAUBED_CRASH_DIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    assert crash_dir() == tmp_path / "cfg" / "daubED" / "crashes"


def test_the_crash_directory_override_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("DAUBED_CRASH_DIR", str(tmp_path / "elsewhere"))
    assert crash_dir() == tmp_path / "elsewhere"
