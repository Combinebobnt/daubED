"""PyInstaller's entry point, and the frozen build's own self-verification.

**Deliberately not `daubed/app.py`.** PyInstaller loads its entry script as
`__main__`, so pointing it at a package module would give every
`from daubed import ...` elsewhere a second copy of that module, with its own
globals. It also lives outside `daubed/` so that this file is not itself
bundled as application code.

**`--self-check` is the mode that matters.** `ui/licence.py`,
`ui/help_pages.py` and `addons.py` all fail soft on a missing path: a fallback
notice, a "Help Unavailable" page, an empty addon list. So a bundle missing
its data files starts, looks healthy, and is quietly missing content. Nothing
short of asserting through the app's own accessors catches that, which is what
this mode does. It runs before any `QApplication` exists, so it works with no
display at all, and it reports every failure rather than stopping at the
first, because one run should show the whole picture.

**`--smoke` goes one step further** and builds a real `QApplication` and
`MainWindow`, catching a missing or unloadable Qt platform plugin that
`--self-check` cannot see because it never touches Qt.

**`--bench`** runs `daubed/perf_bench.py`'s timing bench inside the bundle,
so a Windows machine with no Python install can produce a report to compare.
"""

from __future__ import annotations

import importlib
import os
import pkgutil
import sys
from pathlib import Path

#: What a real user's Qt loads on each platform, as opposed to the offscreen
#: plugin `--smoke` itself runs under.
_PLATFORM_PLUGIN_NAMES = {
    "linux": "libqxcb.so",
    "win32": "qwindows.dll",
    "darwin": "libqcocoa.dylib",
}

#: The image formats a user is entitled to assume work. Pillow finds its
#: plugin modules by scanning at runtime, which is the classic way a frozen
#: build loses them, and `io/formats.py`'s codecs import Pillow lazily inside
#: functions, so nothing earlier in this file would notice.
_REQUIRED_PIL_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "AVIF")

#: Every member `io/formats.py` dispatches through. A codec that imports but
#: is missing one of these is a load path that fails at the moment it is used.
_CODEC_MEMBERS = ("load", "FORMAT_NAME", "WRITABLE")

#: Only a writable codec has these, and a read-only one (DDS) must not: the
#: same split `tests/test_formats.py`'s contract walk makes.
_WRITE_MEMBERS = ("save", "losses")

#: How many help topics ship. Compared exactly rather than as a floor: a floor
#: passes a page that was added and then failed to bundle, which is the same
#: silent-content-loss failure this whole mode exists to catch. Bump it
#: deliberately when a page is added; `tests/test_help_pages.py` pins it.
_HELP_PAGE_COUNT = 11


def _bundle_dir() -> Path | None:
    """The directory PyInstaller unpacked into, or None outside a freeze."""
    meipass = getattr(sys, "_MEIPASS", None)
    return Path(meipass).resolve() if meipass else None


def _check(failures: list[str], label: str, body) -> None:
    """Run one check, recording either its `OK` line or its failure.

    Each check is wrapped separately and on purpose: an exception in an early
    one would otherwise take the rest of the run with it, and the value of
    this mode is showing everything that is wrong in a single pass.
    """
    try:
        detail = body()
    except Exception as error:  # noqa: BLE001
        failures.append(f"{label}: {error!r}")
        return
    if detail is None:
        failures.append(f"{label}: FAILED")
    else:
        print(f"OK  {label}: {detail}")


def _import_every_module(failures: list[str]) -> None:
    """Import every `daubed.*` module, reporting each failure.

    Safe with no `QApplication`, and surveyed rather than assumed: the only
    Qt objects built at module scope anywhere in the package are `QColor`
    literals, which are safe to construct before an application object
    exists. A module-scope `QPixmap`, `QIcon`, `QFont` or `QImage` added later
    would abort this process instead of failing cleanly here, which is the
    failure to watch for.
    """
    import daubed

    for _, name, _ in pkgutil.walk_packages(daubed.__path__, prefix="daubed."):
        try:
            importlib.import_module(name)
        except Exception as error:  # noqa: BLE001
            failures.append(f"import {name}: {error!r}")
    print(f"OK  imported every daubed.* module ({len(sys.modules)} modules loaded)")


def _check_help_pages(failures: list[str]) -> None:
    def body():
        from daubed.ui import help_pages

        pages = help_pages.load_pages()
        slugs = [page.slug for page in pages]
        if "missing" in slugs:
            return None
        if len(slugs) != _HELP_PAGE_COUNT:
            return None
        # A page whose picture did not ship shows a blank line where it was.
        directory = help_pages.help_directory()
        images = [
            (page.slug, path)
            for page in pages
            for _alt, path in help_pages.image_references(page)
        ]
        missing = [f"{slug}: {path}" for slug, path in images if not (directory / path).is_file()]
        if missing:
            raise FileNotFoundError(f"help images missing from the bundle: {', '.join(missing)}")
        return f"{len(slugs)} pages, {slugs[0]} .. {slugs[-1]}, {len(images)} images"

    _check(failures, "help_pages.load_pages()", body)


def _check_licence(failures: list[str]) -> None:
    def body():
        from daubed.ui import licence

        text = licence.licence_text()
        if text == licence.MISSING_LICENCE_NOTICE:
            return None
        if "GNU GENERAL PUBLIC LICENSE" not in text:
            return None
        return f"{len(text)} characters from {licence.licence_path()}"

    _check(failures, "licence.licence_text()", body)


def _check_addon_root(failures: list[str]) -> None:
    """The addon directory must be somewhere a user can write.

    This is the assertion that catches a regression of the frozen branch in
    `addons.addon_root`: inside the bundle it would be read-only in an
    AppImage and thrown away on some layouts, so an addon could never be
    installed and nothing would say why.
    """
    def body():
        from daubed import addons

        root = addons.addon_root().resolve()
        bundle = _bundle_dir()
        if bundle is None:
            return f"{root} (not frozen, nothing to compare against)"
        # Both sides resolved: dist/ is often reached through a symlink, and
        # comparing a resolved path against an unresolved one would let this
        # pass while the root really is inside the bundle.
        if root == bundle or bundle in root.parents:
            return None
        return str(root)

    _check(failures, "addons.addon_root() is outside the bundle", body)


def _check_pillow_codecs(failures: list[str]) -> None:
    """Every import here is inside a checked body, deliberately.

    Dropping Pillow from the bundle entirely is a real failure mode, and an
    import at this function's own scope would raise straight out of the run
    and take every later check with it, replacing a report with a traceback.
    Measured: excluding PIL from the spec did exactly that.

    The FreeType check alongside the format loop is the same failure mode
    one binding narrower: `PIL._imagingft` is a C extension Analysis cannot
    see from `ImageFont`'s pure-Python import, so a spec missing the
    `daubed.spec` `hiddenimports` entry ships a Text tool silently degraded
    to `ImageFont.load_default()`'s 8px bitmap fallback rather than one that
    fails loudly.
    """
    for name in _REQUIRED_PIL_FORMATS:
        def body(name=name):
            from PIL import Image

            Image.init()
            if name not in Image.OPEN or name not in Image.SAVE:
                return None
            return "open and save"

        _check(failures, f"PIL plugin {name}", body)

    def freetype_body():
        from PIL import features

        if not features.check("freetype2"):
            return None
        return "available"

    _check(failures, "PIL freetype2 (PIL._imagingft)", freetype_body)


def _check_svg_renderer(failures: list[str]) -> None:
    """SVG import renders through `resvg_py`, a native extension imported
    lazily, so a bundle without it opens fine and fails only on the first
    `.svg`. Rendering a tiny drawing proves the extension loads and works."""
    def body():
        import resvg_py

        png = bytes(resvg_py.svg_to_bytes(
            svg_string='<svg xmlns="http://www.w3.org/2000/svg" width="2" height="1"/>',
            dpi=96,
        ))
        if not png.startswith(b"\x89PNG"):
            return None
        return "renders"

    _check(failures, "resvg_py", body)


def _check_daubed_codecs(failures: list[str]) -> None:
    def body():
        from daubed.io import formats

        return sorted(formats.CODECS.items())

    _check(failures, "io.formats.CODECS", lambda: f"{len(body())} extensions")

    try:
        entries = body()
    except Exception:  # noqa: BLE001 -- already reported by the line above
        return

    for extension, codec in entries:
        def one(codec=codec):
            if any(not hasattr(codec, m) for m in _CODEC_MEMBERS):
                return None
            if any(hasattr(codec, m) != codec.WRITABLE for m in _WRITE_MEMBERS):
                return None
            return codec.FORMAT_NAME

        _check(failures, f"codec {extension}", one)


def _check_nothing_leaked(failures: list[str]) -> None:
    """No user addon directory and no private planning document in the bundle.

    A directory named `addons`, not the substring: `daubed/addons.py` is the
    loader and belongs in the bundle. What must never ship is the developer's
    own `addons/` folder of user units, which the explicit `datas` list in the
    spec is what keeps out.
    """
    bundle = _bundle_dir()

    def body():
        if bundle is None:
            return "skipped (running from a source tree, there is no bundle)"
        leaked = [
            path
            for path in bundle.rglob("*")
            if (path.is_dir() and path.name == "addons") or "maintainer" in path.parts
        ]
        if leaked:
            print("    leaked: " + ", ".join(str(p) for p in leaked[:5]))
            return None
        return "no addons or maintainer directory in the bundle"

    _check(failures, "bundle hygiene", body)


def _self_check() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    failures: list[str] = []
    _import_every_module(failures)
    _check_help_pages(failures)
    _check_licence(failures)
    _check_addon_root(failures)
    _check_pillow_codecs(failures)
    _check_svg_renderer(failures)
    _check_daubed_codecs(failures)
    _check_nothing_leaked(failures)

    if failures:
        print("\nSELF-CHECK FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        sys.stdout.flush()
        return 1

    print("\nSELF-CHECK PASSED")
    sys.stdout.flush()
    return 0


def _smoke() -> int:
    # Before importing PyQt5: Qt picks its platform plugin the first time the
    # library loads and the choice is permanent. `setdefault` rather than
    # assignment, so a run against a real X server can override it with xcb.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    failures: list[str] = []

    if getattr(sys, "frozen", False):
        plugin = _PLATFORM_PLUGIN_NAMES.get(sys.platform)
        if plugin is None:
            failures.append(f"no known platform-plugin filename for {sys.platform!r}")
        else:
            directories = list(Path(sys._MEIPASS).rglob("platforms"))
            if not any((d / plugin).exists() for d in directories):
                failures.append(f"missing bundled platform plugin: {plugin}")
            else:
                print(f"OK  platform plugin present: {plugin}")
    else:
        print("OK  platform-plugin check skipped (running from a source tree)")

    from PyQt5.QtGui import QIcon
    from PyQt5.QtWidgets import QApplication

    from daubed.app import _delete_widgets_before_application, app_icon_path
    from daubed.ui.main_window import MainWindow
    from daubed.ui.theme import apply_theme

    app = QApplication(sys.argv[:1])
    app.setApplicationName("daubED")
    app.setOrganizationName("daubED")
    app.setWindowIcon(QIcon(str(app_icon_path())))
    apply_theme(app)

    # No settings object, deliberately: `MainWindow(settings=None)` persists
    # nothing, so running the verifier never touches the user's real config.
    window = MainWindow()
    window.show()
    app.processEvents()
    app.processEvents()

    # Asserted here rather than from a screenshot: a bare Xvfb runs no window
    # manager, so a capture has no titlebar to carry an icon and checking it
    # from pixels would be checking a property the image cannot show.
    # isNull() stays False for a QIcon over a missing file; availableSizes() is empty.
    if not QApplication.windowIcon().availableSizes():
        failures.append("QApplication.windowIcon() has no sizes (app_icon.png not bundled?)")
    else:
        print("OK  application window icon loaded")

    # As main() does: returning frees `app` before `window`, and PyQt5 then
    # deletes the window from inside the dying QApplication (a segfault on Windows).
    _delete_widgets_before_application(app, window)

    if failures:
        print("\nSMOKE FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        sys.stdout.flush()
        return 1

    print("\nSMOKE PASSED")
    sys.stdout.flush()
    return 0


def reconfigure_check_output() -> None:
    """UTF-8 with escapes for the check modes' output. A frozen Windows exe
    writing to a pipe would otherwise use the ANSI code page, and one
    character it cannot encode (in a help-page title or a path) would crash a
    check instead of letting it report. A stream without `reconfigure`, or
    none at all, is left alone."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def main() -> None:
    if "--self-check" in sys.argv:
        reconfigure_check_output()
        sys.exit(_self_check())
    if "--smoke" in sys.argv:
        reconfigure_check_output()
        sys.exit(_smoke())
    if "--bench" in sys.argv:
        # No platform default here, unlike the two modes above: a bench run on
        # a real desktop must time real repaints. A literal import, so the
        # bundle carries the module.
        reconfigure_check_output()
        from daubed.perf_bench import main as bench_main

        sys.exit(bench_main([arg for arg in sys.argv[1:] if arg != "--bench"]))

    from daubed.app import main as app_main

    sys.exit(app_main())


if __name__ == "__main__":
    main()
