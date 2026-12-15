"""`tools/check_release_tag.py` and `tools/release_notes.py`: the two commands
the release workflow runs before it builds anything and before it writes the
draft release. Both take the changelog as text, so every case below builds
its own; only the last test reads the live tree."""

from __future__ import annotations

import pytest

import daubed
from tools import check_release_tag, release_notes
from tools.check_release_tag import check
from tools.release_notes import (
    BODY_LIMIT,
    headings,
    newest_released_version,
    render,
    section_for,
)

CHANGELOG = """\
# Changelog

Notable changes, newest first.

## [0.2.0]

### Added

- A second thing.

## [0.1.0]

- The first thing.
"""


def test_a_tag_naming_the_shipped_version_is_consistent():
    assert check("v0.2.0", "0.2.0", CHANGELOG) is None


def test_a_tag_without_the_v_prefix_is_refused():
    assert "does not start with 'v'" in check("0.2.0", "0.2.0", CHANGELOG)


def test_a_tag_that_differs_from_the_package_version_is_refused():
    error = check("v0.3.0", "0.2.0", CHANGELOG)
    assert "does not match daubed.__version__ '0.2.0'" in error


def test_a_development_version_is_refused_even_when_everything_agrees():
    changelog = CHANGELOG.replace("[0.2.0]", "[0.2.0-dev]")
    error = check("v0.2.0-dev", "0.2.0-dev", changelog)
    assert error is not None and "development version" in error


def test_a_version_the_changelog_never_mentions_is_refused():
    error = check("v0.3.0", "0.3.0", CHANGELOG)
    assert error == "CHANGELOG.md has no section for version '0.3.0'"


def test_a_tag_for_an_older_changelog_section_is_refused():
    error = check("v0.1.0", "0.1.0", CHANGELOG)
    assert "does not match CHANGELOG.md's newest heading '0.2.0'" in error


def test_an_unreleased_heading_is_not_the_newest_version():
    changelog = CHANGELOG.replace("## [0.2.0]", "## [Unreleased]\n\n- Soon.\n\n## [0.2.0]")
    assert newest_released_version(changelog) == "0.2.0"
    assert check("v0.2.0", "0.2.0", changelog) is None


def test_a_heading_with_nothing_under_it_is_refused():
    changelog = "# Changelog\n\n## [0.2.0]\n\n## [0.1.0]\n\n- The first thing.\n"
    assert check("v0.2.0", "0.2.0", changelog) == (
        "CHANGELOG.md's section for version '0.2.0' is empty"
    )


def test_a_section_too_long_for_a_release_body_is_refused_at_the_tag_check():
    """The release job would refuse it too, but only after the whole build."""
    changelog = "## [0.2.0]\n\n" + "x" * BODY_LIMIT + "\n"
    error = check("v0.2.0", "0.2.0", changelog)
    assert error is not None and f"over GitHub's limit of {BODY_LIMIT}" in error


def test_a_section_is_the_text_between_its_heading_and_the_next():
    assert headings(CHANGELOG) == ["0.2.0", "0.1.0"]
    assert section_for("0.2.0", CHANGELOG) == "### Added\n\n- A second thing."
    assert section_for("0.1.0", CHANGELOG) == "- The first thing."


def test_an_unknown_version_has_no_section():
    with pytest.raises(ValueError, match="no section for version '9.9.9'"):
        section_for("9.9.9", CHANGELOG)
    with pytest.raises(ValueError, match="no section for version '9.9.9'"):
        render("9.9.9", CHANGELOG)


def test_the_release_body_is_the_section_then_the_source_footer():
    body = render("0.2.0", CHANGELOG)
    assert body.startswith("### Added\n\n- A second thing.\n\n---\n")
    assert "The first thing" not in body
    assert "Corresponding source" in body and "constraints.txt" in body
    assert "Linux" in body and "Windows" in body and "python.org" in body
    assert body.endswith("\n") and not body.endswith("\n\n")


def test_an_empty_section_makes_no_release_body():
    changelog = "## [0.2.0]\n\n## [0.1.0]\n\n- The first thing.\n"
    with pytest.raises(ValueError, match="is empty"):
        render("0.2.0", changelog)


def test_a_body_over_the_hosting_limit_is_refused_rather_than_cut():
    footer = len(render("0.2.0", "## [0.2.0]\n\nx\n")) - 1
    fits = "## [0.2.0]\n\n" + "x" * (BODY_LIMIT - footer) + "\n"
    assert len(render("0.2.0", fits)) == BODY_LIMIT
    over = "## [0.2.0]\n\n" + "x" * (BODY_LIMIT - footer + 1) + "\n"
    with pytest.raises(ValueError, match=f"over GitHub's limit of {BODY_LIMIT}"):
        render("0.2.0", over)


def test_the_tag_check_fits_the_longest_footer_so_a_macos_release_cannot_overflow():
    short = len(render("0.2.0", "## [0.2.0]\n\nx\n", macos=False)) - 1
    fits_without_macos = "## [0.2.0]\n\n" + "x" * (BODY_LIMIT - short) + "\n"
    assert len(render("0.2.0", fits_without_macos, macos=False)) == BODY_LIMIT
    error = check("v0.2.0", "0.2.0", fits_without_macos)
    assert error is not None and f"over GitHub's limit of {BODY_LIMIT}" in error


def test_the_footer_describes_the_macos_app_only_when_its_zip_was_built(
    tmp_path, monkeypatch, capsys
):
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(CHANGELOG, encoding="utf-8")
    monkeypatch.setattr(release_notes, "CHANGELOG", changelog)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "daubED-0.2.0-linux-x86_64.tar.gz").write_bytes(b"")
    assert release_notes.main(["v0.2.0", "--artifacts", str(artifacts)]) == 0
    assert "macOS app" not in capsys.readouterr().out
    (artifacts / "daubED-0.2.0-macos-arm64.zip").write_bytes(b"")
    assert release_notes.main(["v0.2.0", "--artifacts", str(artifacts)]) == 0
    assert "macOS app's Python runtime" in capsys.readouterr().out
    assert release_notes.main(["v0.2.0", "--artefacts", str(artifacts)]) == 2


def test_the_commands_report_through_their_exit_status(tmp_path, monkeypatch, capsys):
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(CHANGELOG, encoding="utf-8")
    monkeypatch.setattr(release_notes, "CHANGELOG", changelog)
    monkeypatch.setattr(check_release_tag, "CHANGELOG", changelog)
    monkeypatch.setattr(daubed, "__version__", "0.2.0")

    assert check_release_tag.main(["v0.2.0"]) == 0
    assert release_notes.main(["v0.2.0"]) == 0
    assert capsys.readouterr().out.count("- A second thing.") == 1

    assert check_release_tag.main(["v0.3.0"]) == 1
    assert release_notes.main(["v0.3.0"]) == 1
    errors = capsys.readouterr().err
    assert "check_release_tag: tag 'v0.3.0'" in errors
    assert "release_notes: CHANGELOG.md has no section" in errors

    assert check_release_tag.main([]) == 2
    assert release_notes.main([]) == 2


def test_the_live_tree_is_releasable_or_still_a_development_version():
    """The only read of the real `CHANGELOG.md` here: a tree whose version and
    changelog disagree would fail its release tag on the hosted runner, after
    the tag is already pushed."""
    changelog = release_notes.CHANGELOG.read_text(encoding="utf-8")
    error = check(f"v{daubed.__version__}", daubed.__version__, changelog)
    if daubed.__version__.endswith(check_release_tag.DEV_SUFFIX):
        assert error is not None and "development version" in error
        # The refusal above comes before the changelog is read, so the heading
        # is checked here, or it could drift unseen until release day.
        assert newest_released_version(changelog) == daubed.__version__
    else:
        assert error is None
