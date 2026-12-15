Licence texts for crates whose crates.io release archive carries only a
pointer to its licence, not the text. `tools/collect_licenses.py
--regenerate-crate-notices` adds every file in `<crate>-<version>/` to that
crate's entry, marked as supplied, and refuses a crate it cannot find a full
text for. Each file is the crate's own, from its upstream repository:

- `siphasher-1.0.3/LICENSE-MIT`: github.com/jedisct1/rust-siphash at commit
  07a910ae2a, which added the full texts after 1.0.3 was published. The
  copyright lines it applies to are in the archive's own `COPYING`.

## Windows and macOS runtime

`runtime-cpython/` and `runtime-win32/` cover the python.org runtime files a
Windows or macOS bundle carries (`tools/host_licences.py`'s `WINDOWS_RUNTIME`
and `DARWIN_RUNTIME` say which files take which texts), beside the install's
own `LICENSE.txt`, which the build copies:

- `runtime-cpython/cpython-<X.Y.Z>-incorporated-software.txt`, both
  platforms: the "Licenses and Acknowledgements for Incorporated Software"
  section of CPython's `Doc/license.rst` at tag `v<X.Y.Z>`, for the exact
  interpreter version the build runs. It includes OpenSSL's licence, which
  covers the copy both installers ship. A build on another version stops
  until its file exists:

      .venv/bin/python3 tools/collect_licenses.py --regenerate-cpython-notices X.Y.Z

- `runtime-win32/MSVC-RUNTIME.txt`, Windows only: the statement covering the
  Microsoft Visual C++ runtime files, which ship as Microsoft Distributable
  Code. Any such file anywhere in the bundle, a wheel's copy included,
  requires it.

## Wheels

`wheels/<dist-info stem>/` holds notices for a wheel whose binaries carry
third-party code its own licence file does not mention. The directory is keyed
by the installed wheel's exact version, so an upgraded wheel stops the build
until a directory for the new version exists. The files
`tools/collect_licenses.py`'s `KNOWN_SUPPLEMENTED` names for the wheel ship
into the bundle's `third-party/` as `<wheel name>-<file name>`, and nothing
else does: `extra/` is generator input only.

- `pyqt5_qt5-<version>/`: `QT-THIRD-PARTY.txt` holds every entry of every
  `qt_attribution.json`, with the licence files each names, from the Qt
  repositories the bundled binaries come from, fetched from
  github.com/qt/<repository> at tag `v<version>` up to 5.15.2 and
  `v<version>-lts-lgpl` after it. `ICU-56.1-license.html` (Linux's wheel only;
  the Windows wheel ships no ICU) is ICU's `icu4c/license.html` from
  github.com/unicode-org/icu at tag `release-56-1`. An attribution entry that
  names no licence file and whose licence's full text appears nowhere else in
  the file needs that text under `extra/`, fetched from the licence's upstream.

Two versions are pinned at once: 5.15.2 on Windows, the last release with a
Windows wheel, and a newer one everywhere else. Regenerate after changing
either pin. Delete a version's directory, in the same commit, only once no
`constraints.txt` pin names that version:

    .venv/bin/python3 tools/qt_notices.py --regenerate

The Windows wheel's notices regenerate on Linux too, from the downloaded
wheel; `tools/qt_notices.py`'s docstring has the commands.

Review the diff against the previous version's directory before committing
(`git diff --no-index` across the two directories): an entry that appeared or
changed licence is the thing to look at.
