# PyInstaller build spec. Run it with:
#   .venv/bin/python3 -m PyInstaller packaging/daubed.spec --noconfirm
#
# onedir rather than onefile, so the bundled data files stay individually
# inspectable (which is what makes tools/verify_frozen_build.py's failures
# diagnosable) and startup skips onefile's self-extraction cost.
import sys
import sysconfig
from pathlib import Path

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))

from tools.collect_licenses import bundle_gaps, collect_for_bundle  # noqa: E402
from tools.host_licences import (  # noqa: E402
    msvc_runtime_errors,
    plan_host_licences,
    write_host_licences,
)
from tools.host_runtime import without_host_provided  # noqa: E402
from tools.qt_notices import checked_in_repos, qt_binary_gaps, qt_toc_names  # noqa: E402

SITE_PACKAGES = Path(sysconfig.get_paths()["purelib"])
WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"


def _stop_on_licence_gaps(gaps, when):
    if gaps:
        for gap in gaps:
            print(f"daubed.spec: {gap}")
        print(f"daubed.spec: build stopped {when}: a bundled dependency's licence is missing")
        raise SystemExit(1)


# Checked before Analysis, so a missing crate notice stops the build in
# seconds rather than after it, and leaves no dist/daubED behind.
_stop_on_licence_gaps(bundle_gaps(SITE_PACKAGES), "before analysis")

#: Every non-`.py` file the program reads at runtime, listed explicitly.
#: The third-party licence texts are not among them: they are written into
#: the finished bundle after `COLLECT`, at the end of this file (on macOS,
#: into the TOC before it; the macOS section below has why).
#:
#: Explicit rather than a collect-everything sweep, because the two things
#: that must never ship are a directory away: the developer's own `addons/`
#: folder of user units, and the private planning repo. `CHANGELOG.md` is
#: also left out deliberately; it is a repository document, and nothing in
#: `daubed/` reads it.
datas = [
    # The help pages. `ui/help_pages.py` finds them through
    # `importlib.resources.files("daubed") / "help"`, and falls back to a
    # single "Help Unavailable" page if they are missing, so leaving them out
    # produces a build that runs and quietly has no help in it.
    (str(ROOT / "daubed" / "help"), "daubed/help"),
    (str(ROOT / "daubed" / "app_icon.png"), "daubed"),
    # At the bundle root, not under daubed/: `ui/licence.py` reads
    # `parents[2] / "LICENSE"`, which from daubed/ui/ is the bundle root.
    (str(ROOT / "LICENSE"), "."),
]

a = Analysis(
    [str(ROOT / "packaging" / "entry_frozen.py")],
    pathex=[str(ROOT)],
    datas=datas,
    # Checked, and one entry: every registry (`ops/__init__.py`,
    # `tools/__init__.py`) is populated by literal imports, and every lazy
    # import inside `daubed/` is a literal `from daubed.x import y` that
    # Analysis follows. The addon loader's dynamic import is about *user*
    # files read at runtime, which are not bundled at all, so it needs
    # nothing here either. `PIL._imagingft` is the one exception: Pillow
    # loads its FreeType binding as a C extension Analysis cannot see from
    # the pure-Python `ImageFont` import alone, so a frozen build without
    # this line silently ships `ImageFont.load_default()`'s 8px bitmap
    # fallback and fails `truetype()` outright, the same gap
    # `entry_frozen.py`'s startup self-check exists to catch. `resvg_py` is
    # listed for safety rather than need: `svg_doc` imports it inside a
    # function, and the self-check renders through it either way.
    hiddenimports=["PIL._imagingft", "resvg_py"],
    # tkinter is used only by bootstrap.py's splash, which has no role in a
    # frozen build; it is also a common freeze headache and dropping it drops
    # the python3-tk dependency with it.
    # On macOS, python.org's readline and curses modules link the install's
    # own ncurses dylib, and a GUI app has no terminal for either to drive.
    excludes=["tkinter", "pytest", "hypothesis"]
    + (["readline", "curses", "_curses", "_curses_panel"] if MACOS else []),
)
# Linux leaves these for the target system to supply, which keeps the glibc
# floor at 2.35 rather than the build host's own; Windows leaves out Qt's
# unused OpenGL fallbacks and the Universal CRT. tools/host_runtime.py has why.
a.binaries = without_host_provided(a.binaries)
a.datas = without_host_provided(a.datas)
# The host libraries are only known once Analysis has resolved them, so their
# licence check sits here, still before anything is assembled. Each bundled Qt
# binary needs a repository the checked-in Qt notices cover. Both lists are
# reported before stopping, so one failed build shows every gap.
host_licences = plan_host_licences(a.binaries, SITE_PACKAGES)
_stop_on_licence_gaps(
    host_licences.gaps
    + qt_binary_gaps(qt_toc_names(a.binaries), checked_in_repos(SITE_PACKAGES)),
    "after analysis",
)

# BUNDLE assembles the .app from the TOC, not from COLLECT's directory, and
# writing into the .app afterwards would break the ad-hoc signature BUNDLE
# applies. So on macOS the texts are written into the work directory now and
# join a.datas, which carries them into both the onedir and the .app.
macos_floor = None
if MACOS:
    import tempfile

    from tools.macho import floor, is_macho

    # The .app declares the highest minimum any bundled binary does; a wheel's
    # platform tag can understate it.
    macos_floor, _floor_lines = floor(
        Path(src) for _, src, kind in a.binaries if kind != "SYMLINK" and is_macho(Path(src))
    )
    print("daubed.spec: macOS minimum of each bundled binary's arm64 slice:")
    for _line in _floor_lines:
        print(f"daubed.spec:   {_line}")
    _no_arm64 = [line for line in _floor_lines if line.startswith("no arm64")]
    if macos_floor is None or _no_arm64:
        print("daubed.spec: build stopped: a binary has no arm64 slice, or none declares a minimum")
        raise SystemExit(1)
    Path(workpath).mkdir(parents=True, exist_ok=True)
    # A fresh directory per build, so no earlier build's text can ride along.
    _texts = Path(tempfile.mkdtemp(prefix="third-party-", dir=workpath))
    _stop_on_licence_gaps(
        collect_for_bundle(SITE_PACKAGES, _texts) + write_host_licences(host_licences, _texts),
        "before collection",
    )
    a.datas += [
        (f"third-party/{path.relative_to(_texts).as_posix()}", str(path), "DATA")
        for path in sorted(_texts.rglob("*"))
        if path.is_file()
    ]

platform_options = {}
if WINDOWS:
    from PyInstaller.utils.win32 import versioninfo

    from daubed import __version__
    from tools.gen_app_icon import write_ico
    from tools.win_version import file_version

    ICON = Path(workpath) / "daubED.ico"
    ICON.parent.mkdir(parents=True, exist_ok=True)
    write_ico(ICON)
    _numbers = file_version(__version__)
    # No CompanyName: no person's name goes into the binary.
    _strings = [
        versioninfo.StringStruct("FileDescription", "daubED"),
        versioninfo.StringStruct("FileVersion", __version__),
        versioninfo.StringStruct("InternalName", "daubED"),
        versioninfo.StringStruct("LegalCopyright", "GNU GPL v3 or later"),
        versioninfo.StringStruct("OriginalFilename", "daubED.exe"),
        versioninfo.StringStruct("ProductName", "daubED"),
        versioninfo.StringStruct("ProductVersion", __version__),
    ]
    platform_options = {
        "icon": str(ICON),
        "version": versioninfo.VSVersionInfo(
            ffi=versioninfo.FixedFileInfo(filevers=_numbers, prodvers=_numbers),
            kids=[
                versioninfo.StringFileInfo([versioninfo.StringTable("040904B0", _strings)]),
                versioninfo.VarFileInfo([versioninfo.VarStruct("Translation", [1033, 1200])]),
            ],
        ),
        # Hides the console window when the program owns it (a double-click),
        # while a run from a terminal or a pipe keeps its stdout.
        "hide_console": "hide-early",
    }
elif MACOS:
    # Argv emulation would consume the "Open With" Apple event before Qt
    # turns it into the QFileOpenEvent ui/file_open_relay.py handles.
    platform_options = {"argv_emulation": False, "target_arch": "arm64"}

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="daubED",
    # True on Linux and Windows rather than the GUI convention of False, so
    # that `--self-check`'s stdout is reliably captured: the self-check is the
    # only thing that catches a bundle whose content is silently missing, and
    # a Windows GUI-subsystem build detaches stdout, so it would report
    # nothing at all. On Windows `hide_console` above keeps a double-clicked
    # launch free of a console. On macOS True would mark the .app
    # background-only (`LSBackgroundOnly`: no Dock icon, no menu bar), and a
    # process started from a shell keeps its stdout there either way.
    console=not MACOS,
    **platform_options,
)
coll = COLLECT(exe, a.binaries, a.datas, name="daubED")

if MACOS:
    from daubed import __version__
    from tools.gen_app_icon import write_icns

    ICON = Path(workpath) / "daubED.icns"
    write_icns(ICON)
    app = BUNDLE(
        coll,
        name="daubED.app",
        icon=str(ICON),
        bundle_identifier="io.github.combinebobnt.daubed",
        version=__version__,
        info_plist={
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,
            "LSMinimumSystemVersion": macos_floor,
            # Lists daubED under Finder's "Open With" for the common image
            # types, without claiming to be their default editor.
            "CFBundleDocumentTypes": [
                {
                    "CFBundleTypeName": "Image",
                    "CFBundleTypeRole": "Editor",
                    "LSHandlerRank": "Alternate",
                    "LSItemContentTypes": [
                        "public.png",
                        "public.jpeg",
                        "com.microsoft.bmp",
                        "com.compuserve.gif",
                        "public.tiff",
                        "org.webmproject.webp",
                        "com.truevision.tga-image",
                        "com.microsoft.ico",
                    ],
                }
            ],
        },
    )
else:
    # COLLECT assembles into a freshly emptied directory on every build, so
    # the texts written here never mix with a previous build's. Beside LICENSE.
    THIRD_PARTY = Path(coll.name) / (coll.contents_directory or "") / "third-party"
    _stop_on_licence_gaps(collect_for_bundle(SITE_PACKAGES, THIRD_PARTY), "after collection")
    # Reuses the post-Analysis ownership result rather than querying dpkg again.
    _stop_on_licence_gaps(write_host_licences(host_licences, THIRD_PARTY), "after collection")
    if WINDOWS:
        # numpy's wheel carries its own copy of Microsoft's C++ runtime.
        _stop_on_licence_gaps(msvc_runtime_errors(THIRD_PARTY.parent), "after collection")
