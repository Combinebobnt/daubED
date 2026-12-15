#!/usr/bin/env bash
# Gathers the macOS release files into one flat folder, release/, and checks
# the final archive rather than the build tree it was made from:
#
#   PYTHON=build-venv/bin/python bash packaging/collect_release_macos.sh macos-arm64
#
# Runs on a macOS runner, after the spec has built dist/daubED.app and the
# onedir beside it. Zips with ditto, which keeps the .app's symlinks and its
# ad-hoc signature: an archiver that flattens symlinks breaks the signature,
# and macOS then reports the app as damaged, which no Gatekeeper override
# gets past. Writes
#
#   release/daubED-<version>-<label>.zip              daubED.app
#   release/daubED-<version>-<label>.build-info.txt
#   release/SHA256SUMS-<label>
#
# The checks unpack the zip somewhere else and require that it holds the .app
# as built, with as many symlinks, that its signature verifies, that the
# unpacked program passes its self-check, and that it carries the host
# library manifest, the Python licence and the program's own licence. Before
# zipping, the app's licence texts must equal the onedir's, which
# verify_frozen_build.py checked in full.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LABEL="${1:?usage: collect_release_macos.sh <label>, as in macos-arm64}"
PY="${PYTHON:-python3}"
VERSION="$("$PY" -c 'import daubed; print(daubed.__version__)')"
ZIP="daubED-${VERSION}-${LABEL}.zip"
INFO="daubED-${VERSION}-${LABEL}.build-info.txt"
OUT="release"
APP="dist/daubED.app"
RESOURCES="Contents/Resources"
TEXTS_IN_APP="$RESOURCES/third-party"

fail() {
    echo "error: $*" >&2
    exit 1
}

[ -x "$APP/Contents/MacOS/daubED" ] || fail "$APP/Contents/MacOS/daubED not found. Build the app first."
[ -d dist/daubED/_internal ] || fail "dist/daubED/_internal not found. The spec writes it beside the app."
[ ! -e "$OUT" ] || fail "$OUT already exists. Remove it and run again."
for name in HOST-LIBRARIES.txt python-LICENSE.txt; do
    [ -s "$APP/$TEXTS_IN_APP/$name" ] || fail "$APP/$TEXTS_IN_APP/$name is missing or empty"
done
# The full set is checked in the onedir, so the app must hold the same texts.
diff -r dist/daubED/_internal/third-party "$APP/$TEXTS_IN_APP" \
    || fail "$APP/$TEXTS_IN_APP differs from the onedir's checked licence texts"

echo "==> collecting into $OUT/"
mkdir "$OUT"
# --keepParent puts daubED.app/ at the top, so a double-click gives the app.
ditto -c -k --keepParent "$APP" "$OUT/$ZIP"

{
    echo "daubED $VERSION, $LABEL"
    echo
    echo "== interpreter"
    "$PY" -c 'import sys; print(sys.version); print("base prefix:", sys.base_prefix)'
    echo
    echo "== runner image"
    echo "${ImageOS:-unknown} ${ImageVersion:-unknown}"
    sw_vers
    echo
    echo "== minimum macOS of each bundled binary (arm64), and the floor Info.plist declares"
    "$PY" -m tools.macho dist/daubED/_internal
    "$PY" -c 'import plistlib, sys; print("Info.plist LSMinimumSystemVersion:", plistlib.load(open(sys.argv[1], "rb"))["LSMinimumSystemVersion"])' \
        "$APP/Contents/Info.plist"
    echo
    echo "== build environment (pip freeze)"
    "$PY" -m pip freeze --all
    echo
    echo "== files from the Python install ($TEXTS_IN_APP/HOST-LIBRARIES.txt)"
    grep -v '^#' "$APP/$TEXTS_IN_APP/HOST-LIBRARIES.txt" || true
} > "$OUT/$INFO"

# Left in place afterwards: a runner's temporary directory goes with the
# runner, and locally it is there to look at when a check below fails.
SCRATCH="$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/daubed-release-check.XXXXXX")"
UNPACKED="$SCRATCH/daubED.app"
echo "==> checking the final archive (unpacked in $SCRATCH)"
ditto -x -k "$OUT/$ZIP" "$SCRATCH"

# diff follows symlinks, so it passes on a flattened copy too; the count and
# the signature below are what catch one.
diff -r "$APP" "$UNPACKED" || fail "the zip does not hold the app as built"
built_links="$(find "$APP" -type l | wc -l | tr -d ' ')"
zipped_links="$(find "$UNPACKED" -type l | wc -l | tr -d ' ')"
[ "$built_links" = "$zipped_links" ] \
    || fail "the app has $built_links symlinks and the unpacked zip $zipped_links"
echo "OK  the zip holds the app as built, with its $built_links symlinks"

codesign --verify --deep --strict --verbose=2 "$UNPACKED" \
    || fail "the unpacked app's signature does not verify"
echo "OK  the unpacked app's ad-hoc signature verifies"

"$UNPACKED/Contents/MacOS/daubED" --self-check > "$SCRATCH/self-check.log" 2>&1 \
    || { cat "$SCRATCH/self-check.log" >&2; fail "the unpacked app failed its self-check"; }
echo "OK  the unpacked app passes its self-check"

for name in HOST-LIBRARIES.txt python-LICENSE.txt; do
    [ -s "$UNPACKED/$TEXTS_IN_APP/$name" ] || fail "the zip's $TEXTS_IN_APP/$name is missing or empty"
done
cmp -s LICENSE "$UNPACKED/$RESOURCES/LICENSE" \
    || fail "the zip's $RESOURCES/LICENSE is not this tree's LICENSE"
echo "OK  the zip holds the host library manifest, the Python licence and LICENSE"

(cd "$OUT" && shasum -a 256 "$ZIP" "$INFO" > "SHA256SUMS-${LABEL}")
echo "==> done: $OUT/"
ls -l "$OUT"
