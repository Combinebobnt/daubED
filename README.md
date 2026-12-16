# <img src="daubed/app_icon.png" alt="" width="48" height="48"> daubED

daubED is a general-purpose image editor for pictures, pixel art, sprites
and textures. It's Linux-friendly and fits alongside other editors such as
GIMP, Krita and Paint.NET.

Indexed (palette) images are first-class: a file is saved back with the
palette, bit depth and ancillary chunks it arrived with. Written in Python
with PyQt5 and numpy.

An indexed PNG can look unchanged after saving even if it has lost its
palette or the `grAb` sprite offsets some game engines read.
daubED exists to round-trip those files without damage, in a compact
interface with a real menu bar and saving that works every time
([docs/DESIGN.md](docs/DESIGN.md) has the longer version).

![The daubED window](daubed/help/images/01-getting-started-window.png)

Highlights below; [docs/FEATURES.md](docs/FEATURES.md) describes the main
features in more detail, and [CHANGELOG.md](CHANGELOG.md) is the full
inventory.

- **Drawing:** pencil, brush, eraser, fill, shapes, line and curve, gradient, text, clone stamp, smudge and liquify
- **Selections:** rectangle, ellipse, lasso and magic wand; move, resize and rotate the pixels or only the outline
- **Layers and undo:** opacity and twelve blend modes on truecolour images, and every edit can be undone
- **Adjustments and effects:** Curves, Levels, Hue/Saturation, Gradient Map, blur, glow, outline, drop shadow and many more, with macros and batch runs across open images
- **Indexed images:** palette indices are never requantised; recolour a palette entry, or convert to truecolour and back exactly
- **File formats:** PNG, BMP, TGA, PCX, TIFF, GIF, APNG, WebP, JPEG, AVIF, ICO, OpenRaster and the layered `.daub`; opens DDS, SVG, Quake sprites and Build Engine tiles
- **Animation:** GIF, APNG and WebP frames as layers, with a frame view, onion skin and playback
- **Game graphics:** `grAb` sprite offsets, Doom pictures and flats, Quake textures, Sprite Check and an aspect-corrected view
- **Workflow:** several images open at once, Find Command, rebindable keys, a Reference panel, addons, and scripts that run without a window

## Download

Prebuilt builds for Linux x86_64, 64-bit Windows and Apple Silicon Macs are
attached to each release on the
[Releases](https://github.com/Combinebobnt/daubED/releases) page, and are the
easiest way to get the program: no Python install needed. Anything else runs
from source, below.

**Windows:** Windows 10 or 11, 64-bit. Download
`daubED-<version>-windows-x86_64.zip`, right-click it and choose Extract All,
then run `daubED.exe` inside the extracted `daubED` folder. Don't run it from
inside the zip: Windows would start it without the files beside it. The
program is not code-signed, so the first start shows "Windows protected your
PC"; choose More info, then Run anyway. Antivirus software may scan it on
first start, which can take a few seconds.

**macOS (UNTESTED!):** Apple Silicon (M1 or later), macOS 14 or later.
Download `daubED-<version>-macos-arm64.zip`, open it to unzip `daubED.app`,
and move the app to Applications. The app is not notarized by Apple, so
macOS blocks the first start. On macOS 15, try to open it once, then go to
System Settings > Privacy & Security and choose Open Anyway. On macOS 14,
Control-click the app and choose Open. Or, in Terminal:
`xattr -dr com.apple.quarantine /Applications/daubED.app`. Intel Macs:
run it from source, below.

## Run from source

Get the source:

```
git clone https://github.com/Combinebobnt/daubED.git
cd daubED
```

### Quickest way to run it

Once you have the source (GitHub's Download ZIP works too), no command line
is needed beyond installing Python itself. Double-click:
- **Windows:** `LAUNCH_daubED_Windows.bat` (UNTESTED!)
- **Linux:** `LAUNCH_daubED_LinuxMac.sh` (from a terminal:
  `./LAUNCH_daubED_LinuxMac.sh`)
- **macOS:** `LAUNCH_daubED_LinuxMac.sh`, but run it from Terminal
  (`./LAUNCH_daubED_LinuxMac.sh`). Finder usually opens a plain `.sh` file in
  a text editor instead of running it on double-click; renaming a copy to
  `LAUNCH_daubED_LinuxMac.command` makes Finder execute it instead, if you
  want double-click to work there too. (UNTESTED!)

The only prerequisite is Python 3 itself: get it from
[python.org](https://www.python.org/downloads/) if `python3 --version` (or,
on Windows, `python --version`) doesn't already work in a terminal (Windows:
check "Add python.exe to PATH" during install). The launcher hands off to
`bootstrap.py`, which handles everything downstream automatically, every time
you run it: creating the `.venv` virtual environment the first time,
installing/updating the runtime dependencies in `requirements.txt`, and then
starting the program. If something goes wrong, the window it opens stays open
with an error message instead of just vanishing.

Because a double-click launch has no terminal attached, `bootstrap.py` shows a
small status window (via `tkinter`, part of the Python standard library)
while it works, so it doesn't look like nothing is happening. Otherwise the
first launch in particular (creating the venv and downloading dependencies)
can take a while with no visible sign of it. If `tkinter` isn't available
(Debian/Ubuntu can split it into a separate `python3-tk` package, the same
way they split `venv`, see below) it falls back to a console instead,
opening one itself if none is already attached.

### Manual setup

Only needed if you'd rather not use the launcher script above, or it doesn't
work for you (that's worth reporting as a real gap, not user error): same
end result either way, just done by hand.

**If `python3 -m venv` fails** with `ensurepip is not available` (a real
error hit on Debian): Debian/Ubuntu split the `venv` module out of the base
`python3` package into a separate one. The error message names the exact
package for your Python version: install that with
`sudo apt install python3.11-venv` (or whatever version it names) and re-run
the venv command.

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

That covers running the program. `ruff` is not packaged for Debian 12
(bookworm) as of this writing, so contributing to this repo needs the dev
dependencies too, into the same venv:

```
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check .
.venv/bin/python -m pytest
```

Run the suite through the venv's Python as above, not a bare `pytest`: a
system interpreter with a different Pillow can report failures this project
does not have. [Development](#development) says what the suite covers.

## Usage

The easiest way to start the GUI is `LAUNCH_daubED_LinuxMac.sh` /
`LAUNCH_daubED_Windows.bat` (see "Quickest way to run it" above): it doesn't
need a venv already set up. Once one exists, it can also be run directly
from the repo root as a module: `.venv/bin/python3 -m daubed.app`. Running
`daubed/app.py` by file path fails with `No module named 'daubed'`.

A first try that risks nothing: open a copy of an indexed PNG (`Ctrl+O`, or
drop it on the window), draw on it with a colour from the Palette panel,
choose `File > Save As...` and give it a new name, then open the result. The
palette, bit depth, transparency and any `grAb` offsets are what the original
had, with only your pixels changed. A PNG holds a single image, so once you
add layers, save as `.daub`, daubED's own format, to keep them.

To run a script over files with no window, use
`.venv/bin/python -m daubed.app --run-script fix.py --output out/ *.png`
(details on the Scripts help page).

Start a new image with `Ctrl+N`, or open a PNG, BMP or `.daub` with `Ctrl+O` or by
dragging the file onto the window from the file manager. Pick a colour (the
Palette panel on an indexed image, the Colours panel on a truecolour one),
draw with the left mouse button, and save with `Ctrl+S`. Brush size and
spacing are in the strip under the toolbar. The middle mouse button pans.
The wheel scrolls vertically, `Ctrl` + wheel zooms, `Shift` + wheel
scrolls horizontally and `Alt` + wheel changes the tool size; all four can be
changed in **Preferences > Keybinds**.

Tools have single-key shortcuts: `P` pencil, `B` brush, `E` eraser, `F` fill,
`R` recolour, `D` shapes, `L` line, `T` text, `G` gradient, `K` colour picker,
`C` clone stamp, `U` smudge, `W` liquify, `A` spray; `O` opens the Sprite
Offsets dialog. Three keys reach a family rather than one tool,
cycling on each press: `S` walks the four selections (rectangle, ellipse, lasso, wand),
`J` walks the effect brush and the smart fill brush, and `M` walks the two moves.
The two moves both drag, resize and rotate through the same handle frame; what
differs is what they carry. Move Selection picks up the pixels under the
outline, so resizing or turning the frame resamples them. Move Selection Bounds moves
the outline over pixels that stay exactly where they are. Every shortcut
in the program can be changed in `Edit > Preferences...`.

Either tool rotates by the round grip above the selection or, more easily, by
dragging with the **right mouse button** anywhere on the frame. Hold Shift
while rotating to snap to 15 degrees, or while dragging a corner to keep the
aspect ratio. The toolbar's Sampling option picks the resampling; on an
indexed image it offers Nearest Neighbor and RotSprite, the two that only
copy existing pixels and so are correct on a palette index.

`Ctrl+Shift+P` (`Help > Find Command...`) searches every command, effect,
adjustment and tool by name, and shows where each one lives in the menus.

More detail is in the program itself: `Help > Help Contents` walks through
each of the above topic by topic, and `Help > Keyboard Shortcuts` lists
every command's current key, filterable by name or key.

## What is tested

- **Linux:** developed and tested on Debian 12 with Python 3.11. It has also
  been started on a Wayland desktop from the launcher.
- **Windows:** the test suite runs on Windows Server 2025 in CI, and the
  Windows bundle is built and start-up checked there. The bundle has also
  been run by hand on Windows 10, opening files and saving them, including
  over a file Explorer is previewing and into a network share. A save to a
  path within about 14 characters of Windows'
  260-character limit fails with an error naming a temporary file, leaving
  any existing file untouched.
  Windows 11 and `LAUNCH_daubED_Windows.bat` have not been run by a person
  yet, so treat the launcher as untested.
- **macOS:** the Apple Silicon app is built and start-up checked on a
  hosted macOS 15 runner in CI, but has never been run by a person. Until it
  has, treat the macOS download and `LAUNCH_daubED_LinuxMac.sh` on macOS as
  untested.

Reports from Windows or macOS are welcome, even ones that only say what
happened on first launch.

## Development

`CONTRIBUTING.md` says how to report a bug and what a pull request needs.
`AGENTS.md` holds the rules the code is written to (indices are
authoritative, saves are atomic, `core/` and `io/` never import Qt) and how
the test suite is laid out; `docs/DESIGN.md` says why the program exists and
the decisions it rests on, and `docs/CODECS.md` explains each file format's
fidelity tier.

The whole test suite runs from this repo alone: the round-trip corpus and
the awkward hard-case PNGs are generated by `tools/make_corpus.py`, nothing
downloaded. The one optional extra is a Doom WAD (a Freedoom IWAD serves)
for the real-lump tests, which CI fetches itself; `AGENTS.md`, "Testing",
says how to point the suite at one.

The roadmap and working notes live in a separate private repo, so they are
not part of this checkout.

## Building a standalone bundle

The packaging scripts build what a release will carry. This section covers
building on Linux x86_64: a self-contained folder and an AppImage, neither
needing a Python install on the machine that runs it. The Windows bundle is
built by the `build` workflow on a hosted Windows runner
(`.github/workflows/build-leg.yml` has the steps); its licence texts for the
Python runtime come from a checked-in table rather than a package database.
The macOS app is built the same way on a hosted macOS runner, from the
python.org Python framework, and is ad-hoc signed only.

Both need glibc 2.35 or newer where they run: Ubuntu 22.04, Debian 12, or a
later release of either (or of most other current distributions). RHEL 9 and
its rebuilds (glibc 2.34) and Debian 11 are too old: on those, either build
stops at startup with an error that a `GLIBC_2.3x` version was not found. The
C++ runtime (`libstdc++`, `libgcc_s`) and `libexpat` come from the system,
not the bundle.

- **A folder:** `dist/daubED/`, which can be moved anywhere; run the
  `daubED` program inside it. Nothing else is installed and nothing is
  written outside your own config and data directories.
- **A single file:** the `.AppImage`, also in `dist/`. Make it executable (`chmod +x`) and run
  it. It needs `libfuse2`, which some distributions no longer install by
  default; if it refuses to mount, run it as
  `./daubED-*.AppImage --appimage-extract-and-run` instead, which unpacks to a
  temporary directory and needs no FUSE at all.

A bundle looks for addons in your own data directory rather than
beside the program, since nothing inside the bundle is writable:
`~/.local/share/daubED/addons` on Linux. An addon there can import numpy,
Pillow and daubED's own modules, which are what the bundle ships, and nothing
else; an addon needing a further library wants a source checkout.

To build both, from a source checkout with its venv:

```
.venv/bin/pip install -r packaging/requirements-build.txt
.venv/bin/python3 -m PyInstaller packaging/daubed.spec --noconfirm
.venv/bin/python3 tools/verify_frozen_build.py
bash packaging/build_appimage.sh
```

Once the build requirements are installed, `bash packaging/rebuild_appimage.sh`
runs the last three steps in one go, first moving the previous staging
directory and AppImage to the trash; add `--run` to launch the result.

The build takes the licence texts of the Python runtime and system libraries
it bundles from the host's package database, so it needs a Debian-family
host (`dpkg`) and a venv made from the distribution's own Python; anywhere
else it stops and names what it could not find. The glibc 2.35 floor above
holds for a Debian 12 build host: the bundled libraries come from the build
machine, so a newer one raises it, and `build_appimage.sh` stops rather than
package a build above 2.35. On any other host,
`bash packaging/build_linux_container.sh` runs the same build inside a pinned
Debian 12 image (podman, or `CONTAINER_RUNTIME=docker`) with the dependency
versions `constraints.txt` pins.

## Licence

GPL-3.0-or-later; see `LICENSE`. PyQt5 is GPLv3, so this is the consistent
choice.

Where code or data came from elsewhere:

- Color Balance's Tonal ranges method is adapted from GIMP, which is
  GPL-3.0-or-later, and keeps GIMP's copyright line
  (`daubed/core/color_balance.py`). Its Simple method was written to match
  the recorded output of BoltBait's Color Balance script for Paint.NET (the
  CodeLab source from the Paint.NET forum), and uses none of its code.
- Extremes Gradient and part of Add Noise are ported from the author's own
  Paint.NET plugin scripts, which are dedicated to the public domain under
  CC0-1.0 and are not published separately.
- Feather Alpha and Auto Level are modelled on Pinta's effects of the same
  names (the fraction Auto Level clips and its gamma formula are Pinta's)
  and reuse none of its code.
- These follow MIT-licensed work and carry its copyright and permission
  notice where they stand: the Solarized themes' colours (Ethan
  Schoonover's Solarized, `daubed/ui/themes.py`), Gradient Map's channel
  positions (pyrochild's Gradient Mapping plugin for Paint.NET,
  `daubed/core/gradient_map.py`), and two test oracles ported from that
  plugin and from Pinta (`tests/test_gradient_map.py`, `tests/test_ops.py`).
- The Doom picture writer and patch detection follow SLADE (GPL-2.0-or-later,
  Simon Judd) and UZDoom (GPL-3.0-or-later), and ZDoom `Translation`
  arithmetic follows Zandronum's (BSD-3-Clause, Randy Heit) and UZDoom's,
  and the computed light table follows UZDoom's.
  Each file carries the upstream copyright notice where the code stands
  (`daubed/io/doom_codec.py`, `daubed/core/translation.py`,
  `daubed/core/palette_view.py`).
- The DawnBringer 32 favourites set is the 32-colour palette by the pixel
  artist DawnBringer.

A standalone bundle carries the licence texts of the libraries bundled in it,
including the Python runtime and the system libraries bundled with it, in
`daubED/_internal/third-party/`, and the AppImage also under
`usr/share/doc/daubED/third-party/`. There, `HOST-LIBRARIES.txt` says which
text covers each of the system libraries, `pyqt5_qt5-QT-THIRD-PARTY.txt`
holds the notices for the third-party code built into the Qt libraries, and
`pyqt5_qt5-ICU-56.1-license.html` is ICU's licence. The MIT and BSD notices listed
above live in source comments, which a bundle's compiled code does not
carry, and the packaging scripts do not collect them yet: include them if you
pass a bundle on.
