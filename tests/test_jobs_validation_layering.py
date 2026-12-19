"""Job validation reads the task catalog port, never the queue task graph."""

from __future__ import annotations

import subprocess
import sys


def test_jobs_validation_import_does_not_load_queue() -> None:
    snippet = (
        "import sys, app.services.jobs_validation; "
        "bad = sorted(m for m in sys.modules "
        "if m == 'app.queue' or m.startswith('app.queue.')); "
        "print(bad); raise SystemExit(bool(bad))"
    )
    result = subprocess.run(
        [sys.executable, "-c", snippet], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "[]"
