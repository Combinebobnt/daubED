#!/usr/bin/env bash
# Builds the Linux onedir bundle and the AppImage inside a pinned Debian 12
# image instead of on whatever this machine has installed. The same script
# runs locally (podman) and on the hosted runner (CONTAINER_RUNTIME=docker):
#
#   bash packaging/build_linux_container.sh
#
# Output lands where a local build puts it: dist/daubED/, the AppImage
# dist/daubED-<version>-x86_64.AppImage, plus a build-info file recording the
# image and every package version the bundles were built from.
#
# Why Debian 12, and why a container at all: the bundle carries libraries
# from the build system (libpython among them), and their licence texts are
# read from that system's package database, so the build host has to be a
# Debian whose interpreter is a package. Debian 12 is also what gives the
# glibc 2.35 floor README promises. packaging/rebuild_appimage.sh remains the
# quick local build from the working .venv.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONTAINER_RUNTIME="${CONTAINER_RUNTIME:-podman}"
# debian:12.15, pinned by digest so that a build today and one in a year start
# from the same image; the packages installed on top are recorded in the
# build-info file. The full image, never a -slim one: slim strips
# /usr/share/doc down to files named `copyright` and drops the symlinked doc
# directories (libpython3.11's is one), which are where the licence collector
# reads a package's copyright file from. To move the pin, take the digest of
# the newer `12.x` tag and update the tag named in this comment with it.
# DAUBED_BUILD_IMAGE overrides it for a trial; a name this specific, so that
# an IMAGE some other tool left in the environment cannot swap the image.
IMAGE="${DAUBED_BUILD_IMAGE:-docker.io/library/debian@sha256:1d04200c2ece1d4d75a2a6f8e11ebce7d86a2ae28b34bb2c9cbb3ee9f4953e75}"

# Checked here, before the minutes the container spends installing and
# freezing: build_appimage.sh refuses to stage over an existing AppDir, and an
# AppImage left from an earlier build could be mistaken for this one's.
for old in build/AppDir dist/daubED-*-x86_64.AppImage; do
    if [ -e "$old" ]; then
        echo "error: $old already exists. Remove it and run again, so that" >&2
        echo "nothing left over from a previous build is packaged or kept." >&2
        exit 1
    fi
done

if ! command -v "$CONTAINER_RUNTIME" >/dev/null 2>&1; then
    echo "error: $CONTAINER_RUNTIME not found. Install podman, or set" >&2
    echo "CONTAINER_RUNTIME=docker." >&2
    exit 1
fi

# Rootless podman already maps the container's root to the invoking user; a
# chown to HOST_UID there would hand build/ and dist/ to a subordinate uid.
# Asked of the program itself, so a podman behind a `docker` shim is caught.
OWNER_ENV=()
if ! "$CONTAINER_RUNTIME" --version 2>/dev/null | grep -qi podman; then
    OWNER_ENV=(-e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)")
fi

# For the build-info file: which tree these bundles are, said honestly when
# the checkout holds changes no commit records.
SOURCE_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
    SOURCE_COMMIT="$SOURCE_COMMIT, plus uncommitted changes"
fi

"$CONTAINER_RUNTIME" run --rm -v "$ROOT:/src:Z" -w /src \
    -e IMAGE_REF="$IMAGE" -e SOURCE_COMMIT="$SOURCE_COMMIT" \
    "${OWNER_ENV[@]}" \
    "$IMAGE" bash packaging/container_build.sh
