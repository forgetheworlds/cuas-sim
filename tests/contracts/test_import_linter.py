"""Contract: import-linter truth-isolation contract passes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_lint_imports_passes():
    r = subprocess.run(
        [sys.executable, "-m", "importlinter.cli"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    # import-linter entry point may be lint-imports
    if r.returncode != 0 and "No module" in (r.stderr + r.stdout):
        r = subprocess.run(
            [str(ROOT / ".venv/bin/lint-imports")],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
    assert r.returncode == 0, r.stdout + r.stderr
