#!/usr/bin/env bash
# Gathers the Windows release files into one flat folder, release/, and checks
# the final archive rather than the build tree it was made from:
#
#   PYTHON=build-venv/Scripts/python bash packaging/collect_release_windows.sh windows-x86_64
#
# Runs under Git Bash on a Windows runner, after the spec has frozen
# dist/daubED/ there. Archives with the interpreter's own zipfile module, not
# an outside zip tool, so it runs anywhere Python does. Writes
#
#   release/daubED-<version>-<label>.zip              the onedir bundle
#   release/daubED-<version>-<label>.build-info.txt
#   release/SHA256SUMS-<label>
#
# The checks unpack the zip somewhere else and require that it holds the
# onedir file for file, that the unpacked program passes its self-check, and
# that it carries the host library manifest, the Python licence, the
# Microsoft C++ runtime statement and the program's own licence.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LABEL="${1:?usage: collect_release_windows.sh <label>, as in windows-x86_64}"
PY="${PYTHON:-python}"
VERSION="$("$PY" -c 'import daubed; print(daubed.__version__)')"
ZIP="daubED-${VERSION}-${LABEL}.zip"
INFO="daubED-${VERSION}-${LABEL}.build-info.txt"
OUT="release"
TEXTS_IN_BUNDLE="_internal/third-party"

fail() {
    echo "error: $*" >&2
    exit 1
}

[ -e dist/daubED/daubED.exe ] || fail "dist/daubED/daubED.exe not found. Freeze the bundle first."
[ ! -e "$OUT" ] || fail "$OUT already exists. Remove it and run again."
for name in HOST-LIBRARIES.txt python-LICENSE.txt MSVC-RUNTIME.txt; do
    [ -s "dist/daubED/$TEXTS_IN_BUNDLE/$name" ] \
        || fail "dist/daubED/$TEXTS_IN_BUNDLE/$name is missing or empty"
done

echo "==> collecting into $OUT/"
mkdir "$OUT"
# The archive's top folder is daubED/, so Extract All gives daubED\daubED.exe.
"$PY" -m zipfile -c "$OUT/$ZIP" dist/daubED

{
    echo "daubED $VERSION, $LABEL"
    echo
    echo "== interpreter"
    "$PY" -c 'import sys; print(sys.version); print("base prefix:", sys.base_prefix)'
    echo
    echo "== runner image"
    echo "${ImageOS:-unknown} ${ImageVersion:-unknown}"
    echo
    echo "== build environment (pip freeze)"
    "$PY" -m pip freeze --all
    echo
    echo "== files from the Python install ($TEXTS_IN_BUNDLE/HOST-LIBRARIES.txt)"
    grep -v '^#' "dist/daubED/$TEXTS_IN_BUNDLE/HOST-LIBRARIES.txt" || true
} > "$OUT/$INFO"

# Left in place afterwards: a runner's temporary directory goes with the
# runner, and locally it is there to look at when a check below fails.
SCRATCH="$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/daubed-release-check.XXXXXX")"
echo "==> checking the final archive (unpacked in $SCRATCH)"
# Restores each member's mode where the archive recorded one, so a POSIX run
# of this script can execute what it unpacked; Windows ignores it.
"$PY" - "$OUT/$ZIP" "$SCRATCH" <<'EOF'
import os
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as archive:
    for info in archive.infolist():
        path = archive.extract(info, sys.argv[2])
        mode = (info.external_attr >> 16) & 0o777
        if mode:
            os.chmod(path, mode)
EOF

diff -r dist/daubED "$SCRATCH/daubED" || fail "the zip does not hold the onedir as built"
echo "OK  the zip holds the onedir as built"

"$SCRATCH/daubED/daubED.exe" --self-check > "$SCRATCH/self-check.log" 2>&1 \
    || { cat "$SCRATCH/self-check.log" >&2; fail "the unpacked zip failed its self-check"; }
echo "OK  the unpacked zip passes its self-check"

for name in HOST-LIBRARIES.txt python-LICENSE.txt MSVC-RUNTIME.txt; do
    [ -s "$SCRATCH/daubED/$TEXTS_IN_BUNDLE/$name" ] \
        || fail "the zip's $TEXTS_IN_BUNDLE/$name is missing or empty"
done
cmp -s LICENSE "$SCRATCH/daubED/_internal/LICENSE" \
    || fail "the zip's _internal/LICENSE is not this tree's LICENSE"
echo "OK  the zip holds the host library manifest, the Python licence, the MSVC statement and LICENSE"

(cd "$OUT" && sha256sum "$ZIP" "$INFO" > "SHA256SUMS-${LABEL}")
echo "==> done: $OUT/"
ls -l "$OUT"
