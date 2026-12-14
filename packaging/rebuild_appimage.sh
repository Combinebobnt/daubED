#!/usr/bin/env bash
# One command from a source checkout to a fresh dist/daubED-<version>-x86_64.AppImage:
# moves the previous staging (build/AppDir) and AppImage to the desktop trash,
# rebuilds the onedir, verifies it, then runs build_appimage.sh on the result.
# Always refreezing is the point: build_appimage.sh packages whatever onedir is
# in dist/, and a stale one gives mismatched icons and licence texts.
#
#   bash packaging/rebuild_appimage.sh          # build only
#   bash packaging/rebuild_appimage.sh --run    # build, then launch the AppImage
#
# Needs packaging/requirements-build.txt installed into the venv, and network
# access the first time (build_appimage.sh downloads appimagetool and its
# runtime into build/).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN=0
case "${1:-}" in
    "") ;;
    --run) RUN=1 ;;
    -h|--help) sed -n '2,13p' "$ROOT/packaging/rebuild_appimage.sh"; exit 0 ;;
    *) echo "error: unknown argument: $1 (try --help)" >&2; exit 2 ;;
esac

PY="${PYTHON:-.venv/bin/python3}"
APPDIR="build/AppDir"

if [ ! -x "$PY" ]; then
    echo "error: $PY not found. Create the venv first (see README, Run from source)." >&2
    exit 1
fi
if ! "$PY" -c 'import PyInstaller' 2>/dev/null; then
    echo "error: PyInstaller is not installed in $PY's environment:" >&2
    echo "  cd \"$ROOT\" && .venv/bin/pip install -r packaging/requirements-build.txt" >&2
    exit 1
fi

VERSION="$("$PY" -c 'import daubed; print(daubed.__version__)')"
OUT="dist/daubED-${VERSION}-x86_64.AppImage"

# Trash rather than delete, so a previous build stays recoverable.
for old in "$APPDIR" "$OUT"; do
    if [ -e "$old" ]; then
        if command -v gio >/dev/null 2>&1 && gio trash "$old"; then
            echo "==> moved the previous $old to the trash"
        else
            echo "error: gio could not move $old to the trash. Remove it and run again." >&2
            exit 1
        fi
    fi
done

echo "==> freezing the onedir (dist/daubED/)"
"$PY" -m PyInstaller packaging/daubed.spec --noconfirm

echo "==> verifying the frozen build"
"$PY" tools/verify_frozen_build.py

# A library this build gained or lost shows up here, on the machine that can
# read the difference, rather than on the next hosted build.
echo "==> comparing the bundled host libraries against the expected list"
"$PY" tools/check_host_libraries.py

echo "==> packaging the AppImage"
PYTHON="$PY" bash packaging/build_appimage.sh

chmod +x "$OUT"
echo "==> ready: $ROOT/$OUT"

if [ "$RUN" = 1 ]; then
    exec "./$OUT"
fi
