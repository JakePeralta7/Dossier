"""Read-only default and write registration, checked in fresh subprocesses.

Tool registration is global and irreversible, so read-only-mode assertions run
in a subprocess instead of depending on pytest file order.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from dossier_client.registry import SAFE_METHODS

from dossier_mcp import operations

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_READ_SCRIPT = """
import asyncio, json
from dossier_mcp import runtime
import dossier_mcp.server  # registers read tools
tools = asyncio.run(runtime.mcp.list_tools())
print(json.dumps(sorted(t.name for t in tools)))
"""

_WRITE_SCRIPT = """
import asyncio, json
from dossier_mcp import runtime
from dossier_mcp.server import register_helpers
register_helpers(False)
tools = asyncio.run(runtime.mcp.list_tools())
print(json.dumps(sorted(t.name for t in tools)))
"""


def _run(script: str, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("DOSSIER_")}
    env["DOSSIER_URL"] = "http://127.0.0.1:9"
    env.update(extra_env or {})
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    return {"stdout": completed.stdout, "stderr": completed.stderr}


def _names(script: str, extra_env: dict[str, str] | None = None) -> set[str]:
    output = _run(script, extra_env)["stdout"]
    return set(json.loads(output.strip().splitlines()[-1]))


def test_read_only_is_the_default_and_registers_no_write_tool() -> None:
    names = _names(_READ_SCRIPT)
    reads = {op.id for op in operations.MCP_OPERATIONS if op.method in SAFE_METHODS}
    writes = {op.id for op in operations.MCP_OPERATIONS if op.method not in SAFE_METHODS}
    assert names == reads
    assert not names & writes


def test_write_tools_register_only_when_writes_are_enabled() -> None:
    names = _names(_WRITE_SCRIPT, {"DOSSIER_API_TOKEN": "dos_fixture_token"})
    assert names == {op.id for op in operations.MCP_OPERATIONS}


def test_missing_url_fails_without_touching_stdout() -> None:
    env = {key: value for key, value in os.environ.items() if not key.startswith("DOSSIER_")}
    completed = subprocess.run(
        [sys.executable, "-m", "dossier_mcp"],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 1
    assert "DOSSIER_URL" in completed.stderr
    assert completed.stdout == ""
