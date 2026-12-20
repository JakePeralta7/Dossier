"""Golden parity: the MCP tool surface and the error-code mapping never drift.

``tests/golden/tools.json`` pins every registered tool's input/output schema,
annotations and description; ``tests/golden/error_codes.json`` pins the coded
error produced for each HTTP status (plus transport, read-only, confirmation,
configuration and unexpected failures). The files are deterministic (sorted
keys, no timestamps).

Regenerate after an intentional surface change with::

    python tests/test_golden_parity.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from dossier_client.errors import (
    ConfigurationError,
    PermissionDeniedError,
    TransportError,
)

from dossier_mcp import operations, runtime

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
TOOLS_GOLDEN = GOLDEN_DIR / "tools.json"
ERRORS_GOLDEN = GOLDEN_DIR / "error_codes.json"

STATUSES = (400, 401, 403, 404, 409, 413, 415, 416, 418, 422, 428, 429, 500, 502, 503, 504)


def _clean(value: Any) -> Any:
    """Drop nulls recursively so a golden file only records real surface."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    return value


def tool_snapshot() -> dict[str, Any]:
    """Deterministic snapshot of every registered MCP tool."""
    from dossier_mcp import helpers

    helpers.register_writes()
    snapshot: dict[str, Any] = {}
    for tool in asyncio.run(runtime.mcp.list_tools()):
        dumped = tool.model_dump(mode="json")
        snapshot[tool.name] = _clean(
            {
                "description": dumped.get("description"),
                "input_schema": dumped.get("input_schema"),
                "output_schema": dumped.get("output_schema"),
                "annotations": dumped.get("annotations"),
            }
        )
    return snapshot


def _internal_error_code() -> str:
    @runtime.dossier_errors
    def tool() -> None:
        raise RuntimeError("unexpected")

    with pytest.raises(runtime.DossierMcpError) as caught:
        tool()
    return caught.value.code


def error_snapshot() -> dict[str, str]:
    """The stable code for every status and every non-HTTP failure class."""
    snapshot = {str(status): runtime.status_code_for(status) for status in STATUSES}
    snapshot["transport"] = runtime.error_from_client(TransportError("boom")).code
    snapshot["read_only"] = runtime.error_from_client(
        PermissionDeniedError("blocked", code="read_only_violation")
    ).code
    snapshot["config"] = runtime.error_from_client(ConfigurationError("bad")).code
    try:
        runtime.require_confirm(False, "demo")
    except runtime.DossierMcpError as exc:
        snapshot["confirmation"] = exc.code
    snapshot["internal"] = _internal_error_code()
    return snapshot


def test_tool_schemas_match_the_golden_snapshot() -> None:
    golden = json.loads(TOOLS_GOLDEN.read_text(encoding="utf-8"))
    assert tool_snapshot() == golden


def test_tool_names_are_exactly_the_exposed_operation_ids() -> None:
    names = set(tool_snapshot())
    assert names == {operation.id for operation in operations.MCP_OPERATIONS}


@pytest.mark.parametrize("status", STATUSES)
def test_error_code_for_status_matches_golden(status: int) -> None:
    assert (
        runtime.status_code_for(status)
        == json.loads(ERRORS_GOLDEN.read_text(encoding="utf-8"))[str(status)]
    )


def test_error_codes_match_the_golden_snapshot() -> None:
    assert error_snapshot() == json.loads(ERRORS_GOLDEN.read_text(encoding="utf-8"))


if __name__ == "__main__":
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    TOOLS_GOLDEN.write_text(
        json.dumps(tool_snapshot(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    ERRORS_GOLDEN.write_text(
        json.dumps(error_snapshot(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {TOOLS_GOLDEN} and {ERRORS_GOLDEN}")
