"""The tree passes `ruff check`, so the hosted Lint step and the local gate agree."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Defined only where ruff is installed rather than skipped, so the skip count stays fixed.
# DAUBED_NO_LINT_TEST: the hosted bundle build, where a style finding must not block a bundle.
if importlib.util.find_spec("ruff") is not None and not os.environ.get("DAUBED_NO_LINT_TEST"):

    def test_ruff_check_is_clean():
        # --no-cache: a peer session's run in the same checkout shares .ruff_cache.
        result = subprocess.run(
            [sys.executable, "-m", "ruff", "check", "--no-cache", str(REPO_ROOT)],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
