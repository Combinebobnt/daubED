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
from tools.host_licences import plan_host_licences, write_host_licences  # noqa: E402
from tools.host_runtime import without_host_provided  # noqa: E402
from tools.qt_notices import checked_in_repos, qt_binary_gaps, qt_toc_names  # noqa: E402

SITE_PACKAGES = Path(sysconfig.get_paths()["purelib"])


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
#: the finished bundle after `COLLECT`, at the end of this file.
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
    excludes=["tkinter", "pytest", "hypothesis"],
)
# Left for the target system to supply, which keeps the glibc floor at 2.35
# rather than the build host's own; tools/host_runtime.py has the measurement.
a.binaries = without_host_provided(a.binaries)
a.datas = without_host_provided(a.datas)
# The host libraries are only known once Analysis has resolved them, so their
# licence check sits here, still before anything is assembled.
host_licences = plan_host_licences(a.binaries, SITE_PACKAGES)
_stop_on_licence_gaps(host_licences.gaps, "after analysis")
# Each bundled Qt binary needs a repository the checked-in Qt notices cover.
_stop_on_licence_gaps(
    qt_binary_gaps(qt_toc_names(a.binaries), checked_in_repos(SITE_PACKAGES)), "after analysis"
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="daubED",
    # True rather than the GUI convention of False, so that `--self-check`'s
    # stdout is reliably captured on every platform. The self-check is the
    # only thing that catches a bundle whose content is silently missing, and
    # a build that detaches stdout would report nothing at all.
    console=True,
)
coll = COLLECT(exe, a.binaries, a.datas, name="daubED")

# COLLECT assembles into a freshly emptied directory on every build, so the
# texts written here never mix with a previous build's. Beside LICENSE.
THIRD_PARTY = Path(coll.name) / (coll.contents_directory or "") / "third-party"
_stop_on_licence_gaps(collect_for_bundle(SITE_PACKAGES, THIRD_PARTY), "after collection")
# Reuses the post-Analysis ownership result rather than querying dpkg again.
_stop_on_licence_gaps(write_host_licences(host_licences, THIRD_PARTY), "after collection")
