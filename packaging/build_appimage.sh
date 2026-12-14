#!/usr/bin/env bash
# Wraps the frozen onedir bundle (dist/daubED/) into a single portable
# daubED-<version>-x86_64.AppImage with desktop integration. Build the onedir
# first:
#   .venv/bin/python3 -m PyInstaller packaging/daubed.spec --noconfirm
#
# **Always rebuild the onedir before running this.** Repackaging a stale
# dist/ produces an AppImage whose titlebar icon and desktop icon disagree,
# and that reads as an icon bug rather than as a stale build. The third-party
# licence texts are copied from the onedir too (the spec collects them), so a
# stale onedir also means stale licence texts. For the same
# reason this script refuses to stage on top of an existing build/AppDir
# rather than merging into one: leftovers from a previous run would be
# packaged silently. Remove it yourself and run again.
#
# Needs a real chmod (for AppRun and for the downloaded appimagetool) and
# network access to fetch appimagetool and its runtime, so it is meant to be
# run by hand rather than from a sandboxed environment. The structural half of
# what it does is checkable without either: tools/verify_appdir.py runs against
# the staged AppDir on its own.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-.venv/bin/python3}"
DIST_EXE="dist/daubED/daubED"
DIST_THIRD_PARTY="dist/daubED/_internal/third-party"
APPDIR="build/AppDir"
APPIMAGETOOL="build/appimagetool-x86_64.AppImage"
# Pinned to a release rather than the moving `continuous` tag, so a build run
# today and one run in a year use the same appimagetool, and checksummed
# because this program writes every AppImage built.
APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage"
APPIMAGETOOL_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
# The runtime is fetched here and passed in, rather than left to appimagetool,
# whose own download has failed on a GitHub redirect status that curl follows.
# Pinned for the same reason as appimagetool, and checksummed because this file
# becomes the first bytes of every AppImage built.
RUNTIME_TAG="20251108"
RUNTIME="build/runtime-x86_64-${RUNTIME_TAG}"
RUNTIME_URL="https://github.com/AppImage/type2-runtime/releases/download/${RUNTIME_TAG}/runtime-x86_64"
RUNTIME_SHA256="2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d"
VERSION="$("$PY" -c 'import daubed; print(daubed.__version__)')"
OUT="dist/daubED-${VERSION}-x86_64.AppImage"

if [ ! -e "$DIST_EXE" ]; then
    echo "error: $DIST_EXE not found. Build the onedir bundle first:" >&2
    echo "  cd \"$ROOT\" && .venv/bin/python3 -m PyInstaller packaging/daubed.spec --noconfirm" >&2
    exit 1
fi

if [ ! -d "$DIST_THIRD_PARTY" ]; then
    echo "error: $DIST_THIRD_PARTY not found. The onedir predates its licence texts;" >&2
    echo "rebuild it first:" >&2
    echo "  cd \"$ROOT\" && .venv/bin/python3 -m PyInstaller packaging/daubed.spec --noconfirm" >&2
    exit 1
fi

if [ -e "$APPDIR" ]; then
    echo "error: $APPDIR already exists. Remove it and run again, so that" >&2
    echo "nothing left over from a previous staging run is packaged." >&2
    exit 1
fi

# Both downloads come before staging, so a failed fetch leaves no AppDir
# behind and a plain rerun of this script retries it.
mkdir -p build
if [ ! -x "$APPIMAGETOOL" ]; then
    echo "==> downloading appimagetool"
    curl -fL -o "$APPIMAGETOOL" "$APPIMAGETOOL_URL"
    chmod +x "$APPIMAGETOOL"
fi
if ! echo "$APPIMAGETOOL_SHA256  $APPIMAGETOOL" | sha256sum -c --quiet -; then
    echo "error: $APPIMAGETOOL does not match its pinned checksum. Remove it and run" >&2
    echo "again; if it still differs, the 1.9.1 release was replaced upstream." >&2
    exit 1
fi

if [ ! -f "$RUNTIME" ]; then
    echo "==> downloading the AppImage runtime ($RUNTIME_TAG)"
    curl -fL -o "$RUNTIME.part" "$RUNTIME_URL"
    mv "$RUNTIME.part" "$RUNTIME"
fi
if ! echo "$RUNTIME_SHA256  $RUNTIME" | sha256sum -c --quiet -; then
    echo "error: $RUNTIME does not match its pinned checksum. Remove it and run" >&2
    echo "again; if it still differs, the $RUNTIME_TAG release was replaced upstream." >&2
    exit 1
fi

echo "==> staging $APPDIR"
mkdir -p "$APPDIR/usr/bin" \
         "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/256x256/apps" \
         "$APPDIR/usr/share/doc/daubED"

cp -a "dist/daubED" "$APPDIR/usr/bin/daubED"
cp "packaging/AppRun" "$APPDIR/AppRun"
chmod +x "$APPDIR/AppRun"
cp "packaging/daubED.desktop" "$APPDIR/daubED.desktop"
cp "packaging/daubED.desktop" "$APPDIR/usr/share/applications/daubED.desktop"
cp "daubed/app_icon.png" "$APPDIR/.DirIcon"
cp "daubed/app_icon.png" "$APPDIR/daubED.png"
cp "daubed/app_icon.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/daubED.png"

echo "==> copying the onedir's third-party licence texts"
cp -a "$DIST_THIRD_PARTY" "$APPDIR/usr/share/doc/daubED/third-party"
cp "LICENSE" "$APPDIR/usr/share/doc/daubED/LICENSE"

# The scans below are the only measurement of the artifact's portability
# contract: the highest glibc symbol version anything in the bundle imports
# is the oldest distribution it can run on, the C++ runtime maxima are what
# the host's own libstdc++ and libgcc_s must provide since neither is bundled,
# and libqxcb.so's NEEDED list is what the host has to supply.
#
# The floor README promises is GLIBC_FLOOR, and a build above it stops here:
# it is set by the build host's own libraries (libpython among them), so a
# newer build host raises it with every other check still passing. A Debian 12
# host gives 2.35 once tools/host_runtime.py's libraries are left out.
GLIBC_FLOOR=2.35
if command -v objdump >/dev/null 2>&1; then
    IMPORTS="$(find "$APPDIR/usr/bin/daubED" -type f \( -name '*.so' -o -name '*.so.*' -o -perm -u+x \) -print0 \
        | xargs -0 -r objdump -T 2>/dev/null | grep '\*UND\*' || true)"
    GLIBC_VERSIONS="$(grep -oE 'GLIBC_[0-9]+(\.[0-9]+)*' <<<"$IMPORTS" | sort -V || true)"
    if [ -z "$GLIBC_VERSIONS" ]; then
        echo "error: the glibc-floor scan found no GLIBC_ imports at all, so it is not" >&2
        echo "reading this objdump's output; fix the scan before trusting the floor." >&2
        exit 1
    fi
    echo "==> glibc floor (highest symbol versions imported by any bundled binary)"
    uniq -c <<<"$GLIBC_VERSIONS" | tail -5
    HIGHEST="${GLIBC_VERSIONS##*$'\n'}"
    if [ "$(printf '%s\n' "GLIBC_$GLIBC_FLOOR" "$HIGHEST" | sort -V | tail -1)" != "GLIBC_$GLIBC_FLOOR" ]; then
        echo "error: the bundle imports $HIGHEST, above the GLIBC_$GLIBC_FLOOR floor README" >&2
        echo "promises. Build on a host whose libraries are no newer (Debian 12), or" >&2
        echo "raise the floor here and in README together." >&2
        exit 1
    fi
    echo "==> C++ runtime the host must provide (highest imported version of each)"
    for prefix in GLIBCXX CXXABI GCC; do
        { grep -oE "${prefix}_[0-9]+(\.[0-9]+)*" <<<"$IMPORTS" || echo "${prefix}: none"; } | sort -V | tail -1
    done

    echo "==> libqxcb.so NEEDED (what the host must provide)"
    QXCB="$APPDIR/usr/bin/daubED/_internal/PyQt5/Qt5/plugins/platforms/libqxcb.so"
    if [ -f "$QXCB" ]; then
        objdump -p "$QXCB" | grep NEEDED
    else
        echo "warning: $QXCB not found, skipping" >&2
    fi
else
    echo "warning: objdump not found, skipping the glibc-floor and libqxcb scans" >&2
fi

echo "==> verifying AppDir structure"
"$PY" tools/verify_appdir.py "$APPDIR"

echo "==> building $OUT"
ARCH=x86_64 "$APPIMAGETOOL" --appimage-extract-and-run --runtime-file "$RUNTIME" "$APPDIR" "$OUT"

echo "==> done: $OUT"
