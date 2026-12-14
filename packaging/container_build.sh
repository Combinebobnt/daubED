#!/usr/bin/env bash
# Runs INSIDE the pinned Debian 12 image; started by
# packaging/build_linux_container.sh and not meant to be run on a host.
# Installs the build system, freezes the onedir bundle, runs every verifier,
# then hands over to build_appimage.sh.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Outside the bind-mounted checkout, so the host's own .venv is never touched
# and no file made here outlives the container except build/ and dist/.
VENV=/opt/venv
WORK=/tmp/pyi-work
export PYTHONPYCACHEPREFIX=/tmp/pycache
# The bundle carries pip's own licence texts, so pip is part of what is
# conveyed and gets a pin like everything else.
PIP_VERSION=26.2.1

# Under docker the container's root writes root-owned files into the bind
# mount; hand them back on any exit, a failed build included. Rootless podman
# maps root to the invoking user already, so HOST_UID is not set there.
give_back() {
    if [ -n "${HOST_UID:-}" ]; then
        chown -R "$HOST_UID:${HOST_GID:-$HOST_UID}" build dist 2>/dev/null || true
    fi
}
trap give_back EXIT

export DEBIAN_FRONTEND=noninteractive
echo "==> installing the build tools"
apt-get update
# libgl1 and libegl1 are needed to load Qt here for the frozen self-check;
# neither is bundled. python3 comes first because the package list below is
# printed by a Python script.
apt-get install -y --no-install-recommends \
    python3 python3-venv binutils curl file ca-certificates libgl1 libegl1

# The packages a correct bundle takes its host libraries from, and nothing
# else: one list, shared with the check that runs after the freeze.
echo "==> installing the packages the bundle carries libraries from"
mapfile -t HOST_PACKAGES < <(python3 tools/check_host_libraries.py --packages)
if [ "${#HOST_PACKAGES[@]}" -eq 0 ]; then
    echo "error: tools/check_host_libraries.py printed no packages." >&2
    exit 1
fi
apt-get install -y --no-install-recommends "${HOST_PACKAGES[@]}"

# Two stops before any build time is spent. A -slim image has no symlinked
# doc directories, and the licence collector would report libpython3.11 as
# having no copyright file only after the freeze. build_appimage.sh merely
# warns and skips its glibc floor scan when objdump is missing.
if [ ! -f /usr/share/doc/libpython3.11/copyright ]; then
    echo "error: /usr/share/doc/libpython3.11/copyright is missing. This image" >&2
    echo "strips package documentation (a -slim image does); use the full one." >&2
    exit 1
fi
if ! command -v objdump >/dev/null 2>&1; then
    echo "error: objdump not found, so the glibc floor could not be measured." >&2
    exit 1
fi

echo "==> creating the build environment"
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade "pip==$PIP_VERSION"
# Wheels only: a source build would compile against this image's headers and
# produce a binary nobody has read the licence notices for.
"$VENV/bin/python" -m pip install --only-binary :all: -c constraints.txt \
    -r requirements.txt -r packaging/requirements-build.txt

# A work path of its own keeps this build's analysis cache apart from the one
# a host build leaves in the mounted build/daubed/.
echo "==> freezing the onedir (dist/daubED/)"
"$VENV/bin/python" -m PyInstaller packaging/daubed.spec --noconfirm --workpath "$WORK"

echo "==> verifying the frozen build"
"$VENV/bin/python" tools/verify_frozen_build.py

echo "==> comparing the bundled host libraries against the expected list"
"$VENV/bin/python" tools/check_host_libraries.py

# Not rebuild_appimage.sh: it freezes into the default work path and moves
# old output to a desktop trash this image does not have.
echo "==> packaging the AppImage"
PYTHON="$VENV/bin/python3" bash packaging/build_appimage.sh

VERSION="$("$VENV/bin/python" -c 'import daubed; print(daubed.__version__)')"
INFO="dist/daubED-${VERSION}-linux-x86_64.build-info.txt"
echo "==> recording what the bundles were built from in $INFO"
{
    echo "daubED ${VERSION}, Linux x86_64 bundles: what they were built from"
    echo
    echo "Source commit: ${SOURCE_COMMIT:-unknown}"
    echo "Container image: ${IMAGE_REF:-unknown}"
    echo "Debian release: $(cat /etc/debian_version)"
    echo "Python: $("$VENV/bin/python" -VV)"
    echo
    echo "Python packages in the build environment (pip freeze, all):"
    "$VENV/bin/python" -m pip freeze --all
    echo
    echo "Debian packages the bundles carry libraries from:"
    dpkg-query -W -f '${Package} ${Version}\n' "${HOST_PACKAGES[@]}"
} > "$INFO"

echo "==> container build done"
