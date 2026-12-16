"""A fixed timing bench, run the same way on every platform, for comparing them.

Run from source as `python -m daubed.perf_bench`, or from a release bundle as
`daubED --bench`. It prints a plain table and writes the same text to
`--out` (by default `daubED-bench.txt` in the current directory), so a tester
can attach one file and the analysis is one `--compare` away:

    python -m daubed.perf_bench --compare linux.txt windows.txt [vm.txt]

prints each cell's ratio against the first report.

**The report format.** Header lines `env: key=value`, then one line per
cell: `cell<TAB>median_ms<TAB>max_ms<TAB>note`. A cell that did not run has
`-` in both number columns and says why in its note, so every declared cell
appears in every report and a missing one cannot pass as fast.

**The cells, by group.**

- `compute`: the algorithms alone, no window. Smart Fill, a blur, a sharpen
  and an invert over a small centred selection, a whole-layer copy, full and
  narrow recomposites, a smooth reduction, and one large allocation. Timed
  per image size.
- `io`: PNG loads by scanline filter type, a large PNG save and load, and a
  run of atomic writes with the number of replace retries they needed.
- `window`: the same operations through a real main window, each ending in a
  forced synchronous composite, so what the window adds around the algorithm
  shows as the gap to the matching compute cell (named in the note).
- `display`: synchronous repaints of the shown canvas, which only mean
  something on a platform that puts windows on screen. Skipped on
  `offscreen` and `minimal`.

**The bench never chooses a Qt platform**, unlike the frozen `--smoke` and
`--self-check` modes, which default to `offscreen`: a default here would
make a run on a real desktop skip its display cells, which are the reason to
run it there. Whoever starts it says which platform, or gets the system's.

**Timed with `time.perf_counter`, never `time.monotonic`**: before Python
3.13 the latter ticks at about 15.6 ms on Windows, which would turn every
sub-millisecond cell into 0 or 15.6.

The app is built as `app.main` builds it (high-DPI attributes before the
application object, the theme, the icon), so a display scaled to 150% or
200% reports its real device pixel ratio. The window gets no settings object
and so reads and writes none of the user's configuration, and every document
is built in memory and marked clean before teardown, so no unsaved-work
prompt can stall a run. A watchdog thread prints what has been measured and
exits non-zero if one cell outlives the deadline: a Qt timer cannot fire
while a cell holds the GUI thread, which is exactly when it would be needed.
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import struct
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

import numpy as np

#: Where the report goes when `--out` is not given, relative to the
#: current directory.
DEFAULT_OUT = "daubED-bench.txt"

DEFAULT_SIZES = (512, 2048, 4096)
QUICK_SIZE = 256

#: Every cell a report holds, in order, with its group. A cell timed per
#: image size is reported as `name@size`.
CELLS: tuple[tuple[str, str], ...] = (
    ("compute", "inpaint_core"),
    ("compute", "smart_fill_defaults"),
    ("compute", "smart_fill_area16"),
    ("compute", "smart_fill_large"),
    ("compute", "blur"),
    ("compute", "sharpen"),
    ("compute", "invert"),
    ("compute", "clone_content"),
    ("compute", "recomposite_full_1L"),
    ("compute", "recomposite_full_3L"),
    ("compute", "recomposite_rect"),
    ("compute", "scaled_smooth_900"),
    ("compute", "alloc_64mib"),
    ("io", "png_load_filter_none"),
    ("io", "png_load_filter_sub"),
    ("io", "png_load_filter_up"),
    ("io", "png_load_filter_average"),
    ("io", "png_load_filter_paeth"),
    ("io", "png_save_large"),
    ("io", "png_load_large"),
    ("io", "png_load_huge"),
    ("io", "atomic_writes"),
    ("window", "window_blur"),
    ("window", "window_blur_undo"),
    ("window", "window_fill16"),
    ("window", "window_fill_after_preview"),
    ("window", "window_full_redraw"),
    ("display", "repaint_fit"),
    ("display", "repaint_fit_selection"),
    ("display", "repaint_100"),
    ("display", "ants_load_pct"),
)

#: Platforms that never put a window on screen, so a repaint there paints
#: into memory and flushes nothing.
_HEADLESS_PLATFORMS = ("offscreen", "minimal")

#: A repaint of a large image at fit zoom faster than this cannot have drawn
#: anything to a screen.
_NO_FLUSH_MS = 0.1

#: The ants timer's rate: how many repaints a second a selection costs.
_ANTS_PER_SECOND = 8

_FILTER_NAMES = ("none", "sub", "up", "average", "paeth")


class _Report:
    """The lines measured so far, kept so a watchdog can print a partial run."""

    def __init__(self) -> None:
        self.env: list[tuple[str, str]] = []
        self.rows: list[tuple[str, float | None, float | None, str]] = []
        self.lock = threading.Lock()
        self._current = ""
        #: When the current cell started, so the watchdog times each cell alone.
        self.current_since = time.perf_counter()

    @property
    def current(self) -> str:
        return self._current

    @current.setter
    def current(self, cell: str) -> None:
        with self.lock:
            self._current = cell
            self.current_since = time.perf_counter()

    def add_env(self, key: str, value) -> None:
        with self.lock:
            self.env.append((key, str(value)))

    def add(self, cell: str, times_ms, note: str = "") -> None:
        if times_ms:
            median = statistics.median(times_ms)
            worst = max(times_ms)
        else:
            median = worst = None
        with self.lock:
            self.rows.append((cell, median, worst, note))
        print(_row_line(cell, median, worst, note), flush=True)

    def skip(self, cell: str, why: str) -> None:
        self.add(cell, None, why)

    def text(self) -> str:
        with self.lock:
            lines = [f"env: {key}={value}" for key, value in self.env]
            lines += [_row_line(*row) for row in self.rows]
        return "\n".join(lines) + "\n"

    def median(self, cell: str) -> float | None:
        with self.lock:
            for name, median, _worst, _note in self.rows:
                if name == cell:
                    return median
        return None


def _row_line(cell: str, median, worst, note: str) -> str:
    def number(value) -> str:
        return "-" if value is None else f"{value:.2f}"

    return f"{cell}\t{number(median)}\t{number(worst)}\t{note}"


def _time(fn, repeats: int) -> list[float]:
    out = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        out.append((time.perf_counter() - start) * 1000.0)
    return out


# ----------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------


def _image(size: int, seed: int = 7) -> np.ndarray:
    """Smooth ramps plus mild noise, never repeating. A repeating texture
    flatters Smart Fill: an exact match is always in reach."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    base = np.stack(
        [x * 255 // size, y * 255 // size, (x + y) * 255 // (2 * size), np.full_like(x, 255)],
        axis=2,
    ).astype(np.int16)
    base[:, :, :3] += rng.integers(-6, 7, size=(size, size, 3), dtype=np.int16)
    return np.clip(base, 0, 255).astype(np.uint8)


def _hole(size: int, quick: bool) -> int:
    return min(16 if quick else 64, size // 4)


def _selection_rect(size: int, quick: bool):
    from daubed.core.geometry import Rect

    side = _hole(size, quick)
    return Rect(size // 2 - side // 2, size // 2 - side // 2, side, side)


def _document(size: int, quick: bool, layers: int = 1, *, selected: bool = True):
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind
    from daubed.core.selection import Selection

    stack = []
    for index in range(layers):
        pixels = _image(size, seed=7 + index)
        if index:
            pixels[:, :, 3] = 128
        stack.append(Layer(pixels=pixels, name=f"Layer {index + 1}"))
    doc = Document(size=Size(size, size), kind=PixelKind.RGBA8, layers=stack, active_index=0)
    if selected:
        doc.selection = Selection.from_rect(_selection_rect(size, quick))
    return doc


def _operation(name: str):
    from daubed.ops import OPERATIONS

    found = OPERATIONS[name]
    return found() if isinstance(found, type) else found


def _fill_values(operation, area16: bool) -> dict:
    values = dict(operation.options)
    if area16:
        values["sample_area"] = 16
    return values


# ----------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------


def _ram() -> tuple[str, str]:
    if sys.platform.startswith("linux"):
        try:
            fields = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, _, rest = line.partition(":")
                fields[key] = rest.strip()
            return fields.get("MemTotal", "unknown"), fields.get("MemAvailable", "unknown")
        except OSError:
            return "unknown", "unknown"
    if sys.platform == "win32":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                mib = 1024 * 1024
                return (
                    f"{status.ullTotalPhys // mib} MiB",
                    f"{status.ullAvailPhys // mib} MiB",
                )
        except Exception:  # noqa: BLE001, an environment line is never fatal
            pass
    return "unknown", "unknown"


def _blas_name() -> str | None:
    try:
        config = np.show_config(mode="dicts")
        return str(config["Build Dependencies"]["blas"]["name"])
    except Exception:  # noqa: BLE001, older numpy or another layout: omitted
        return None


def defender_realtime() -> str:
    """Whether Windows Defender's real-time scanning is on: `True`, `False`,
    `unknown`, or `n/a` off Windows. Its PowerShell probe can take seconds."""
    if sys.platform != "win32":
        return "n/a"
    import subprocess

    try:
        done = subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "(Get-MpComputerStatus).RealTimeProtectionEnabled",
            ],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:  # noqa: BLE001, no PowerShell, a timeout, a policy block
        return "unknown"
    answer = done.stdout.strip()
    return answer if answer in ("True", "False") else "unknown"


def environment_pairs(app) -> list[tuple[str, object]]:
    """The machine and build, as (key, value) pairs: the bench's `env:`
    header and Perf Trace's `perf env` line. Leaves out `defender_realtime`,
    whose probe can take seconds; each caller fetches it in its own way."""
    from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR

    from daubed.core import bands
    from daubed.ops import kernel
    from daubed.render import band_pool

    pairs: list[tuple[str, object]] = [
        ("os", f"{platform.system()} {platform.release()} ({platform.version()})"),
        ("machine", platform.machine()),
        ("python", sys.version.split()[0]),
        ("numpy", np.__version__),
        ("pyqt5", PYQT_VERSION_STR),
        ("qt", QT_VERSION_STR),
        ("frozen", bool(getattr(sys, "frozen", False))),
        ("cpu_count", os.cpu_count()),
        ("pool_bands", bands.workers()),
        ("pool_kernel", kernel._default_workers()),
        ("pool_render", band_pool.workers()),
    ]
    total, available = _ram()
    pairs += [("ram_total", total), ("ram_available", available)]
    blas = _blas_name()
    if blas is not None:
        pairs.append(("blas", blas))
    pairs.append(("qt_platform", app.platformName()))
    screen = app.primaryScreen()
    if screen is not None:
        size = screen.size()
        pairs.append(("screen", f"{size.width()}x{size.height()}"))
        pairs.append(("device_pixel_ratio", screen.devicePixelRatio()))
    return pairs


def _environment(report: _Report, app) -> None:
    for key, value in environment_pairs(app):
        report.add_env(key, value)
    report.add_env("defender_realtime", defender_realtime())


# ----------------------------------------------------------------------
# compute
# ----------------------------------------------------------------------


def _compute(report: _Report, sizes, quick: bool, repeats: int) -> None:
    from PyQt5.QtCore import Qt

    from daubed.core.inpaint import inpaint
    from daubed.core.progress import NULL_PROGRESS
    from daubed.render.compositor import DocumentCompositor

    fill = _operation("smart_fill")
    for size in sizes:
        tag = f"@{size}"
        side = _hole(size, quick)
        low, high = size // 2 - side // 2, size // 2 - side // 2 + side

        report.current = "inpaint_core" + tag
        pixels = _image(size)
        hole = np.zeros((size, size), dtype=bool)
        hole[low:high, low:high] = True
        if quick:
            report.add(
                "inpaint_core" + tag,
                _time(lambda: inpaint(pixels.copy(), hole, ~hole, search_radius=16), 1),
                "core.inpaint.inpaint, search radius 16",
            )
        else:
            report.add(
                "inpaint_core" + tag,
                _time(lambda: inpaint(pixels.copy(), hole, ~hole), 1),
                "core.inpaint.inpaint at its defaults",
            )

        for cell, area16 in (("smart_fill_defaults", quick), ("smart_fill_area16", True)):
            report.current = cell + tag
            values = _fill_values(fill, area16)

            def run_fill(values=values):
                doc = _document(size, quick)
                start = time.perf_counter()
                fill.apply(doc, values, NULL_PROGRESS)
                return (time.perf_counter() - start) * 1000.0

            note = "SmartFillOperation.apply, " + (
                "Sample area 16" if area16 else "the app's defaults"
            )
            if quick and cell == "smart_fill_defaults":
                note += " (--quick narrows the defaults' Sample area)"
            report.add(cell + tag, [run_fill()], note)

        for name in ("blur", "sharpen", "invert"):
            report.current = name + tag
            op = _operation(name)

            def run_op(op=op):
                doc = _document(size, quick)
                values = dict(op.options)
                start = time.perf_counter()
                if op.long_running:
                    op.apply(doc, values, NULL_PROGRESS)
                else:
                    op.apply(doc, values)
                return (time.perf_counter() - start) * 1000.0

            report.add(
                name + tag, [run_op() for _ in range(repeats)],
                f"{type(op).__name__}.apply on a centred selection, with its undo record",
            )

        report.current = "clone_content" + tag
        layer = _document(size, quick, selected=False).layers[0]
        report.add(
            "clone_content" + tag, _time(layer.clone_content, repeats),
            "Layer.clone_content, one whole layer",
        )

        for layers in (1, 3):
            cell = f"recomposite_full_{layers}L" + tag
            report.current = cell
            stacked = _document(size, quick, layers, selected=False)
            compositor = DocumentCompositor(stacked)
            compositor.composite()

            def full(compositor=compositor):
                compositor.invalidate()
                compositor.composite()

            report.add(cell, _time(full, repeats), "DocumentCompositor.composite, everything dirty")
            if layers == 3:
                report.current = "recomposite_rect" + tag
                rect = _selection_rect(size, quick)

                def narrow(stacked=stacked, compositor=compositor, rect=rect):
                    target = stacked.layers[0]
                    target.touch()
                    compositor.invalidate(rect, accounts_for=target)
                    compositor.composite()

                report.add(
                    "recomposite_rect" + tag, _time(narrow, repeats),
                    "DocumentCompositor.composite, the selection's rect acknowledged, 3 layers",
                )
            else:
                report.current = "scaled_smooth_900" + tag
                image = compositor.composite()
                report.add(
                    "scaled_smooth_900" + tag,
                    _time(
                        lambda image=image: image.scaled(
                            900, 900, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
                        ),
                        repeats,
                    ),
                    "QImage.scaled, smooth, whole composite to 900x900",
                )

    _smart_fill_large(report, fill, quick)

    report.current = "alloc_64mib"
    report.add(
        "alloc_64mib",
        _time(lambda: np.ones(64 * 1024 * 1024, dtype=np.uint8), repeats),
        "numpy.ones, a fresh 64 MiB array; compare its ratio with clone_content's",
    )


class _CutAt:
    """A progress that raises `Cancelled` once `fraction` of the total is done,
    noting when the first step landed and how far the cut got."""

    def __init__(self, fraction: float) -> None:
        self.fraction = fraction
        self.first: tuple[float, int] | None = None
        self.cut: tuple[float, int] | None = None

    def report(self, done: int, total: int, note: str = "") -> None:
        from daubed.core.progress import Cancelled

        now = time.perf_counter()
        if self.first is None and done:
            self.first = (now, done)
        if done >= total * self.fraction:
            self.cut = (now, done)
            raise Cancelled


def _smart_fill_large(report: _Report, fill, quick: bool) -> None:
    """One size only: a large hole in a large image, the case a user felt.

    The fill is cut at 5% so the slow scans stay inside the per-cell deadline;
    the whole fill is projected from it as the time to the first step plus the
    rest at the cut's pixels-per-second, so one-off setup is not scaled up."""
    from daubed.core.geometry import Rect
    from daubed.core.progress import Cancelled
    from daubed.core.selection import Selection

    size, side = (QUICK_SIZE, 48) if quick else (5000, 300)
    report.current = "smart_fill_large"
    doc = _document(size, quick, selected=False)
    doc.selection = Selection.from_rect(
        Rect(size // 2 - side // 2, size // 2 - side // 2, side, side)
    )
    progress = _CutAt(0.05)
    start = time.perf_counter()
    try:
        fill.apply(doc, _fill_values(fill, False), progress)
    except Cancelled:
        pass
    if progress.first is None or progress.cut is None or progress.cut[1] <= progress.first[1]:
        report.skip("smart_fill_large", "skipped: the fill never reached its 5% cut")
        return
    (t_first, d_first), (t_cut, d_cut) = progress.first, progress.cut
    total = side * side
    projected = (t_first - start) + (t_cut - t_first) * (total - d_first) / (d_cut - d_first)
    report.add(
        "smart_fill_large", [projected * 1000.0],
        f"SmartFillOperation.apply at the app's defaults, {side}x{side} hole in {size}x{size}, "
        f"cut at 5% after {t_cut - start:.1f} s and projected to the whole fill",
    )


# ----------------------------------------------------------------------
# io
# ----------------------------------------------------------------------


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _filtered_pngs(size: int) -> dict[str, bytes]:
    """One RGBA PNG per scanline filter type, every row the same type."""
    from daubed.io.png_codec import _paeth_predictor, _shift_cols

    orig = _image(size, seed=3).reshape(size, size * 4).astype(np.int16)
    left = _shift_cols(orig, 4)
    up = np.zeros_like(orig)
    up[1:] = orig[:-1]
    up_left = _shift_cols(up, 4)
    residuals = (
        orig,
        orig - left,
        orig - up,
        orig - (left + up) // 2,
        orig - _paeth_predictor(left, up, up_left),
    )
    out = {}
    for ftype, (name, residual) in enumerate(zip(_FILTER_NAMES, residuals)):
        rows = np.empty((size, size * 4 + 1), dtype=np.uint8)
        rows[:, 0] = ftype
        rows[:, 1:] = residual.astype(np.uint8)
        out[name] = (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
            + _chunk(b"IEND", b"")
        )
    return out


def _write_paeth_png(path: Path, size: int, band: int = 256) -> None:
    """An RGBA PNG of `_image`'s ramps with every row Paeth, built and written
    one band of rows at a time (one IDAT each): a whole-image build at 5000x5000
    would peak past a gigabyte."""
    from daubed.io.png_codec import _paeth_predictor, _shift_cols

    rng = np.random.default_rng(5)
    xs = np.arange(size, dtype=np.int32)[None, :]
    compressor = zlib.compressobj(1)
    above = np.zeros(size * 4, dtype=np.int16)
    with open(path, "wb") as out:
        out.write(b"\x89PNG\r\n\x1a\n")
        out.write(_chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)))
        for top in range(0, size, band):
            rows = min(band, size - top)
            ys = np.arange(top, top + rows, dtype=np.int32)[:, None]
            base = np.empty((rows, size, 4), dtype=np.int16)
            base[:, :, 0] = xs * 255 // size
            base[:, :, 1] = ys * 255 // size
            base[:, :, 2] = (xs + ys) * 255 // (2 * size)
            base[:, :, 3] = 255
            base[:, :, :3] += rng.integers(-6, 7, size=(rows, size, 3), dtype=np.int16)
            orig = np.clip(base, 0, 255).reshape(rows, size * 4)
            left = _shift_cols(orig, 4)
            up = np.empty_like(orig)
            up[0] = above
            up[1:] = orig[:-1]
            filtered = np.empty((rows, size * 4 + 1), dtype=np.uint8)
            filtered[:, 0] = 4
            filtered[:, 1:] = (orig - _paeth_predictor(left, up, _shift_cols(up, 4))).astype(
                np.uint8
            )
            above = orig[-1].copy()
            data = compressor.compress(filtered.tobytes())
            if top + rows >= size:
                data += compressor.flush()
            if data:
                out.write(_chunk(b"IDAT", data))
        out.write(_chunk(b"IEND", b""))


def _io(report: _Report, quick: bool, io_repeats: int, directory: Path) -> None:
    from daubed.io import atomic, png_doc

    size = QUICK_SIZE if quick else 1024
    for name, data in _filtered_pngs(size).items():
        cell = f"png_load_filter_{name}"
        report.current = cell
        path = directory / f"filter_{name}.png"
        path.write_bytes(data)
        report.add(
            cell, _time(lambda path=path: png_doc.load(path), io_repeats),
            f"io.png_doc.load, {size}x{size} RGBA, every row filter {name}",
        )

    size = QUICK_SIZE if quick else 2048
    doc = _document(size, quick, selected=False)
    path = directory / "large.png"
    report.current = "png_save_large"
    report.add(
        "png_save_large", _time(lambda: png_doc.save(doc, path), io_repeats),
        f"io.png_doc.save, {size}x{size} RGBA, atomic",
    )
    report.current = "png_load_large"
    report.add(
        "png_load_large", _time(lambda: png_doc.load(path), io_repeats),
        f"io.png_doc.load of that file, {size}x{size} RGBA",
    )

    # Three repeats, not five: before Average and Paeth were vectorized one
    # open here took 16 s, which five repeats on slow hardware would push
    # past the per-cell deadline.
    size = QUICK_SIZE if quick else 5000
    report.current = "png_load_huge"
    path = directory / "huge.png"
    _write_paeth_png(path, size)
    report.add(
        "png_load_huge", _time(lambda: png_doc.load(path), min(3, io_repeats)),
        f"io.png_doc.load, {size}x{size} RGBA, every row filter paeth",
    )

    count = 20 if quick else 200
    payload = bytes(range(256)) * 256
    target = directory / "atomic.bin"
    report.current = "atomic_writes"
    before = atomic.replace_retries

    def writes():
        for _ in range(count):
            atomic.write_bytes(target, payload)

    times = _time(writes, io_repeats)
    retries = atomic.replace_retries - before
    report.add(
        "atomic_writes", times,
        f"io.atomic.write_bytes, {count} writes of 64 KiB per timing, {retries} replace retries",
    )


# ----------------------------------------------------------------------
# window and display
# ----------------------------------------------------------------------


def _make_app():
    """The running application, or a new one built the way `app.main` builds it."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    existing = QApplication.instance()
    if existing is not None:
        return existing, False
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(["daubED"])
    app.setApplicationName("daubED")
    app.setOrganizationName("daubED")
    from PyQt5.QtGui import QIcon

    from daubed.app import app_icon_path
    from daubed.ui.theme import apply_theme

    app.setWindowIcon(QIcon(str(app_icon_path())))
    apply_theme(app)
    return app, True


def _settle(app) -> None:
    for _ in range(3):
        app.processEvents()


def _force_composite(window, shown: bool) -> None:
    compositor = window.canvas.compositor
    if compositor is not None:
        compositor.composite()
    if shown:
        window.canvas.viewport().repaint()


class _PreviewThenAccept:
    """A stand-in for an operation's dialog: it pushes the preview for
    `values`, renders it to the end as a canvas paint would, and then
    accepts, so the window takes the same path the real OK takes."""

    def __init__(self, operation, document, values, *, preview, **_ignored) -> None:
        self._operation = operation
        self._document = document
        self._values = values
        self._preview = preview
        self.tiling_box = None
        self.accepted_at = None

    def windowTitle(self) -> str:  # noqa: N802, Qt's name
        return self._operation.title

    def setWindowTitle(self, _title) -> None:  # noqa: N802, Qt's name
        return None

    def exec_(self) -> int:
        from PyQt5.QtWidgets import QDialog

        from daubed.core.preview import preview_for

        spec = preview_for(self._operation, dict(self._values), self._document)
        self._preview(spec)
        if spec is not None and getattr(spec, "render", None) is not None:
            spec.render(self._document.rect)
        self.accepted_at = time.perf_counter()
        return QDialog.Accepted

    def values(self) -> dict:
        return dict(self._values)


def _window_cells(
    report: _Report, app, window, size: int, quick: bool, repeats: int, shown: bool
):
    window.show()
    _settle(app)
    doc = _document(size, quick, layers=3, selected=False)
    window._adopt_document(doc, None)
    _settle(app)
    from daubed.core.history import commands

    def select() -> None:
        from daubed.core.selection import Selection

        commands.set_selection(
            doc, Selection.from_rect(_selection_rect(size, quick)), description="Bench"
        )
        window._after_selection_change()
        _force_composite(window, shown)

    select()
    tag = f"@{size}"

    report.current = "window_blur"
    blur = _operation("blur")
    blur_values = dict(blur.options)
    applied, undone = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        window._apply_operation("blur", blur_values)
        _force_composite(window, shown)
        applied.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        window.undo()
        _force_composite(window, shown)
        undone.append((time.perf_counter() - start) * 1000.0)
        _settle(app)
    algorithm = report.median("blur" + tag)
    report.add(
        "window_blur", applied,
        f"MainWindow._apply_operation('blur') plus composite, 3 layers at {size}; "
        f"algorithm alone blur{tag} = {_ms(algorithm)}",
    )
    report.add(
        "window_blur_undo", undone,
        f"MainWindow.undo of that blur plus composite, 3 layers at {size}",
    )

    report.current = "window_fill16"
    fill = _operation("smart_fill")
    fill_values = _fill_values(fill, True)
    start = time.perf_counter()
    window._apply_operation("smart_fill", fill_values)
    _force_composite(window, shown)
    elapsed = (time.perf_counter() - start) * 1000.0
    window.undo()
    _force_composite(window, shown)
    _settle(app)
    algorithm = report.median("smart_fill_area16" + tag)
    report.add(
        "window_fill16", [elapsed],
        f"MainWindow._apply_operation('smart_fill'), Sample area 16, plus composite; "
        f"algorithm alone smart_fill_area16{tag} = {_ms(algorithm)}",
    )

    report.current = "window_fill_after_preview"
    stand_ins: list = []

    def dialog(operation, document, parent, *, preview, **extra):
        stand_in = _PreviewThenAccept(operation, document, fill_values, preview=preview)
        stand_ins.append(stand_in)
        return stand_in

    window.operation_dialog = dialog
    try:
        window._run_operation("smart_fill")
        _force_composite(window, shown)
        finished = time.perf_counter()
    finally:
        del window.operation_dialog
    accepted = stand_ins[0].accepted_at if stand_ins else None
    report.add(
        "window_fill_after_preview",
        [] if accepted is None else [(finished - accepted) * 1000.0],
        "MainWindow._run_operation('smart_fill') from OK to committed and composited, "
        "after the preview rendered to the end, Sample area 16",
    )
    _settle(app)

    report.current = "window_full_redraw"
    redraws = []
    for _ in range(repeats):
        start = time.perf_counter()
        window._after_history_change()
        _force_composite(window, shown)
        redraws.append((time.perf_counter() - start) * 1000.0)
        _settle(app)
    report.add(
        "window_full_redraw", redraws,
        f"MainWindow._after_history_change() with no rect plus composite, 3 layers at {size}: "
        "the refresh an operation gets when it cannot name the rect it wrote "
        "(compare window_fill_after_preview, which can)",
    )
    return window, doc, select


def _ms(value) -> str:
    return "-" if value is None else f"{value:.2f} ms"


def _display_cells(report: _Report, app, window, doc, select, repaints: int) -> None:
    from daubed.core.history import commands

    canvas = window.canvas
    viewport = canvas.viewport()
    dpr = viewport.devicePixelRatioF()
    report.add_env(
        "viewport",
        f"{round(viewport.width() * dpr)}x{round(viewport.height() * dpr)} device pixels",
    )

    def repaint_times() -> list[float]:
        _settle(app)
        return _time(viewport.repaint, repaints)

    commands.set_selection(doc, None, description="Bench")
    window._after_selection_change()
    canvas.zoom_fit()
    fit = repaint_times()
    note = "canvas viewport repaint at fit zoom, no selection"
    if statistics.median(fit) < _NO_FLUSH_MS:
        note += "; suspect: no flush"
    report.add("repaint_fit", fit, note)

    select()
    with_selection = repaint_times()
    report.add(
        "repaint_fit_selection", with_selection,
        "canvas viewport repaint at fit zoom, selection (ants) showing",
    )
    median = statistics.median(with_selection)
    report.add(
        "ants_load_pct", [median * _ANTS_PER_SECOND / 1000.0 * 100.0],
        f"percent of one core the ants repaint takes at {_ANTS_PER_SECOND} per second "
        "(not a time)",
    )

    canvas.zoom_actual()
    report.add(
        "repaint_100", repaint_times(), "canvas viewport repaint at 100% zoom, selection showing"
    )


def _gui(report: _Report, app, size: int, quick: bool, repeats: int, force_display: bool):
    from daubed.ui.main_window import MainWindow

    platform_name = app.platformName()
    shows = platform_name not in _HEADLESS_PLATFORMS or force_display
    # Made here, so a cell that raises still leaves a window to tear down.
    window = MainWindow()
    # `DAUBED_PERF_TRACE=1` measures the trace's own cost: the heartbeat and
    # the gc hook run too, as they would in a traced session.
    from daubed import perf_trace
    from daubed.ui import perf_watch

    traced = perf_trace.is_enabled()
    if traced:
        perf_watch.begin(window)
    try:
        _window, doc, select = _window_cells(report, app, window, size, quick, repeats, shows)
        if shows:
            _display_cells(report, app, window, doc, select, 5 if quick else 30)
        else:
            for _group, cell in CELLS:
                if _group == "display":
                    report.skip(cell, f"skipped: {platform_name}")
    finally:
        if traced:
            perf_watch.end()
        for entry in window._docset:
            entry.document.history.mark_clean()
        window.hide()
        window.deleteLater()
        _settle(app)


# ----------------------------------------------------------------------
# compare
# ----------------------------------------------------------------------


def _read_report(path: Path) -> dict[str, float | None]:
    cells: dict[str, float | None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("env:"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        try:
            cells[parts[0]] = None if parts[1] == "-" else float(parts[1])
        except ValueError:
            continue
    return cells


def compare(paths: list[str]) -> str:
    """Each cell's median in every report, and its ratio against the first."""
    reports = [(Path(path).name, _read_report(Path(path))) for path in paths]
    order: list[str] = []
    for _name, cells in reports:
        order += [cell for cell in cells if cell not in order]
    header = ["cell"] + [name for name, _ in reports]
    header += [f"{name}/{reports[0][0]}" for name, _ in reports[1:]]
    lines = ["\t".join(header)]
    for cell in order:
        values = [cells.get(cell) for _name, cells in reports]
        missing = [name for (name, cells) in reports if cell not in cells]
        row = [cell] + ["-" if value is None else f"{value:.2f}" for value in values]
        base = values[0]
        for value in values[1:]:
            if base and value is not None:
                row.append(f"{value / base:.2f}x")
            else:
                row.append("-")
        if missing:
            row.append("only in " + ", ".join(
                name for name, cells in reports if cell in cells
            ))
        lines.append("\t".join(row))
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="daubED --bench",
        description="Time a fixed set of operations and write a report to compare platforms.",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help=f"every cell once at {QUICK_SIZE}x{QUICK_SIZE}: proves it runs, measures little",
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"report file (default {DEFAULT_OUT})")
    parser.add_argument(
        "--sizes", default=None,
        help="image sizes for the compute cells, comma-separated (default 512,2048,4096)",
    )
    parser.add_argument(
        "--compare", nargs="+", metavar="REPORT",
        help="print each cell's ratio against the first report, then exit",
    )
    parser.add_argument(
        "--deadline", type=float, default=None, help=argparse.SUPPRESS,
    )
    parser.add_argument("--force-display", action="store_true", help=argparse.SUPPRESS)
    return parser


def _sizes(args) -> tuple[int, ...]:
    if args.quick:
        return (QUICK_SIZE,)
    if not args.sizes:
        return DEFAULT_SIZES
    return tuple(int(part) for part in args.sizes.replace(",", " ").split())


def _write_partial(report: _Report, out: Path, last_line: str) -> None:
    print(last_line, flush=True)
    try:
        out.write_text(report.text() + last_line + "\n", encoding="utf-8")
    except OSError:
        return
    print(f"Partial report written to {out}", flush=True)


def _watchdog(report: _Report, out: Path, seconds: float) -> threading.Event:
    """Start the watchdog thread; set the returned event to stop it.

    The deadline is per cell, restarted whenever `report.current` moves on,
    so a slow machine still reaches the display cells, which run last.
    """
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(0.5):
            with report.lock:
                cell, since = report.current, report.current_since
            if time.perf_counter() - since > seconds:
                _write_partial(
                    report, out, f"watchdog: {cell or 'setup'} still running after {seconds:.0f} s"
                )
                os._exit(3)

    threading.Thread(target=watch, name="bench-watchdog", daemon=True).start()
    return stop


def main(argv: list[str] | None = None) -> int:
    """Run the bench. `argv` excludes the program name."""
    args = _parser().parse_args(argv)
    if args.compare:
        if len(args.compare) < 2:
            print("--compare needs at least two reports", file=sys.stderr)
            return 2
        sys.stdout.write(compare(args.compare))
        return 0

    sizes = _sizes(args)
    repeats = 1 if args.quick else 3
    io_repeats = 1 if args.quick else 5
    out = Path(args.out).resolve()
    deadline = args.deadline or (60.0 if args.quick else 300.0)
    report = _Report()
    watchdog = _watchdog(report, out, deadline)
    try:
        app, _created = _make_app()
        _environment(report, app)
        report.add_env("sizes", ",".join(str(size) for size in sizes))
        report.add_env("quick", args.quick)
        for key, value in report.env:
            print(f"env: {key}={value}", flush=True)
        _compute(report, sizes, args.quick, repeats)
        with tempfile.TemporaryDirectory(prefix="daubed-bench-") as directory:
            _io(report, args.quick, io_repeats, Path(directory))
        _gui(report, app, max(sizes), args.quick, repeats, args.force_display)
    except BaseException as error:
        # Whatever was measured before the failure is still worth sending back.
        _write_partial(
            report, out,
            f"error: {report.current or 'setup'}: {type(error).__name__}: {error}",
        )
        raise
    finally:
        watchdog.set()
    out.write_text(report.text(), encoding="utf-8")
    print(f"Report written to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
