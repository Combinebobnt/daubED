#!/usr/bin/env bash
# Gathers what a release offers into one flat folder, release/, and checks
# the final archives rather than the build tree they were made from:
#
#   bash packaging/collect_release.sh linux-x86_64
#
# Needs a finished build in dist/ (packaging/build_linux_container.sh): the
# onedir, the AppImage and the build-info file. Writes
#
#   release/daubED-<version>-<label>.tar.gz           the onedir bundle
#   release/daubED-<version>-x86_64.AppImage
#   release/daubED-<version>-<label>.build-info.txt
#   release/SHA256SUMS-<label>
#
# The checks unpack both archives somewhere else and require that the two
# hold the same bundle file for file, that the unpacked onedir passes its
# self-check, that the AppImage and the tarball carry the same third-party
# licence texts, and that each holds the host library manifest, the Python
# licence and the program's own licence.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LABEL="${1:?usage: collect_release.sh <label>, as in linux-x86_64}"
PY="${PYTHON:-python3}"
VERSION="$("$PY" -c 'import daubed; print(daubed.__version__)')"
APPIMAGE="daubED-${VERSION}-x86_64.AppImage"
INFO="daubED-${VERSION}-${LABEL}.build-info.txt"
TARBALL="daubED-${VERSION}-${LABEL}.tar.gz"
OUT="release"

fail() {
    echo "error: $*" >&2
    exit 1
}

for needed in dist/daubED/daubED "dist/$APPIMAGE" "dist/$INFO"; do
    [ -e "$needed" ] || fail "$needed not found. Run packaging/build_linux_container.sh first."
done
[ ! -e "$OUT" ] || fail "$OUT already exists. Remove it and run again."

echo "==> collecting into $OUT/"
mkdir "$OUT"
tar -czf "$OUT/$TARBALL" -C dist daubED
cp "dist/$APPIMAGE" "dist/$INFO" "$OUT/"

# Left in place afterwards: a runner's temporary directory goes with the
# runner, and locally it is there to look at when a check below fails.
SCRATCH="$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/daubed-release-check.XXXXXX")"
echo "==> checking the final archives (unpacked in $SCRATCH)"
tar -xzf "$OUT/$TARBALL" -C "$SCRATCH"
(cd "$SCRATCH" && "$ROOT/$OUT/$APPIMAGE" --appimage-extract > /dev/null)

# Before anything below runs the unpacked program: the AppImage was packed
# from dist/ at build time and the tarball just now, so a difference means
# something changed the onedir in between, or the AppImage is another build's.
diff -r "$SCRATCH/daubED" "$SCRATCH/squashfs-root/usr/bin/daubED" \
    || fail "the tarball and the AppImage do not hold the same bundle"
echo "OK  the tarball and the AppImage hold the same bundle"

"$SCRATCH/daubED/daubED" --self-check > "$SCRATCH/self-check.log" 2>&1 \
    || { cat "$SCRATCH/self-check.log" >&2; fail "the unpacked tarball failed its self-check"; }
echo "OK  the unpacked tarball passes its self-check"

TARBALL_TEXTS="$SCRATCH/daubED/_internal/third-party"
APPIMAGE_TEXTS="$SCRATCH/squashfs-root/usr/share/doc/daubED/third-party"
diff -r "$TARBALL_TEXTS" "$APPIMAGE_TEXTS" \
    || fail "the AppImage and the tarball carry different third-party licence texts"
echo "OK  the AppImage and the tarball carry the same third-party licence texts"

for texts in "$TARBALL_TEXTS" "$APPIMAGE_TEXTS"; do
    for name in HOST-LIBRARIES.txt python-LICENSE.txt; do
        [ -s "$texts/$name" ] || fail "$texts/$name is missing or empty"
    done
done
for licence in "$SCRATCH/daubED/_internal/LICENSE" \
               "$SCRATCH/squashfs-root/usr/share/doc/daubED/LICENSE"; do
    cmp -s LICENSE "$licence" || fail "$licence is not this tree's LICENSE"
done
echo "OK  both archives hold the host library manifest, the Python licence and LICENSE"

(cd "$OUT" && sha256sum "$TARBALL" "$APPIMAGE" "$INFO" > "SHA256SUMS-${LABEL}")
echo "==> done: $OUT/"
ls -l "$OUT"
