"""The timing bench runs, reports every declared cell, and compares reports.

Its numbers are not checked: they depend on the machine. What is checked is
that a run can be trusted to be complete, since a cell missing from a report
reads as one that was never slow.
"""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path

import pytest

from daubed import perf_bench


def _bench_dirs(root: Path) -> set[str]:
    return {p.name for p in root.glob("daubed-bench-*")}


@pytest.fixture
def private_tmp(tmp_path, monkeypatch) -> Path:
    """The bench's temp directories land here, never in the shared temp dir
    another worker's run may be using at the same moment."""
    root = tmp_path / "tmp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


def _run(tmp_path, qapp, *extra) -> tuple[Path, str]:
    out = tmp_path / "report.txt"
    # A long deadline: the watchdog ends the process, which here is a pytest worker.
    assert perf_bench.main(["--quick", "--out", str(out), "--deadline", "900", *extra]) == 0
    return out, out.read_text(encoding="utf-8")


def _cells(text: str) -> dict[str, list[str]]:
    rows = {}
    for line in text.splitlines():
        if line.startswith("env:"):
            continue
        parts = line.split("\t")
        rows[parts[0].split("@")[0]] = parts
    return rows


def test_a_quick_run_reports_every_declared_cell_and_cleans_up(
    tmp_path, qapp, capsys, private_tmp
):
    out, text = _run(tmp_path, qapp, "--force-display")
    rows = _cells(text)
    declared = [cell for _group, cell in perf_bench.CELLS]
    assert sorted(rows) == sorted(declared)
    for cell in declared:
        assert rows[cell][1] != "-", f"{cell} did not run: {rows[cell][3]}"
    assert "env: qt_platform=offscreen" in text
    assert _bench_dirs(private_tmp) == set()
    assert str(out) in capsys.readouterr().out


def test_display_cells_are_skipped_offscreen_and_say_so(tmp_path, qapp, private_tmp):
    _out, text = _run(tmp_path, qapp)
    rows = _cells(text)
    display = [cell for group, cell in perf_bench.CELLS if group == "display"]
    assert display
    for cell in display:
        assert rows[cell][1] == "-"
        assert rows[cell][3] == "skipped: offscreen"
    # The rest still ran.
    assert rows["window_fill16"][1] != "-"


def test_compare_prints_a_ratio_per_shared_cell_and_names_one_sided_cells(tmp_path, capsys):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text(
        "env: os=Linux\nblur@512\t2.00\t3.00\tnote\nonly_here\t1.00\t1.00\t\n", encoding="utf-8"
    )
    second.write_text(
        "env: os=Windows\nblur@512\t5.00\t6.00\tnote\nonly_there\t4.00\t4.00\t\n",
        encoding="utf-8",
    )
    assert perf_bench.main(["--compare", str(first), str(second)]) == 0
    lines = {line.split("\t")[0]: line.split("\t") for line in capsys.readouterr().out.splitlines()}
    assert lines["blur@512"][3] == "2.50x"
    assert lines["only_here"][-1] == "only in a.txt"
    assert lines["only_there"][-1] == "only in b.txt"


def test_compare_needs_two_reports(tmp_path):
    report = tmp_path / "a.txt"
    report.write_text("x\t1\t1\t\n", encoding="utf-8")
    assert perf_bench.main(["--compare", str(report)]) == 2


def test_a_cell_that_raises_still_leaves_a_report_of_what_ran(
    tmp_path, qapp, private_tmp, monkeypatch
):
    """A tester's run that fails late must not come back empty-handed."""

    def broken(report, *args):
        report.current = "png_save_large"
        raise RuntimeError("disk full")

    monkeypatch.setattr(perf_bench, "_io", broken)
    out = tmp_path / "report.txt"
    with pytest.raises(RuntimeError):
        perf_bench.main(["--quick", "--out", str(out), "--deadline", "900"])
    text = out.read_text(encoding="utf-8")
    assert "env: quick=True" in text
    assert "\ninpaint_core@" in text
    assert text.endswith("error: png_save_large: RuntimeError: disk full\n")


def test_the_watchdog_times_each_cell_not_the_whole_run(tmp_path, monkeypatch):
    """Cells that each finish in time never trip it, however long the run;
    one cell that overruns does, and the partial report names it."""
    exits: list = []
    fired = threading.Event()

    def fake_exit(code):
        exits.append(code)
        fired.set()

    monkeypatch.setattr(perf_bench.os, "_exit", fake_exit)
    report = perf_bench._Report()
    out = tmp_path / "report.txt"
    stop = perf_bench._watchdog(report, out, 2.0)
    try:
        end = time.perf_counter() + 4.0
        step = 0
        while time.perf_counter() < end:
            report.current = f"cell{step}"
            step += 1
            time.sleep(0.1)
        assert exits == []
        report.current = "stuck"
        assert fired.wait(10.0)
    finally:
        stop.set()
    assert exits[0] == 3
    assert "watchdog: stuck still running after 2 s" in out.read_text(encoding="utf-8")
